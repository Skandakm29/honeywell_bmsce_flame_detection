"""Approved reference views: captured from a still scene, approved by a named person, versioned, stored on disk.

Rules (review of the W5 plan, points 1 and 7):
- A reference is only ever created by an explicit approval (scripts/approve_reference.py). The tamper monitor reads
  references and never writes, updates or re-learns them, also not after a restart or power cut: it loads the
  latest approved version from disk. Learning a new view at start-up would make anything blocking the view at that
  moment "normal" (the Week 4 ghost problem).
- Each approval writes a new version next to the old ones (never overwritten): <camera_id>/<profile>_vNNN.png (full
  resolution, lossless) and .json (who, when, settings ID, image SHA256, noise baseline, camera settings), via a
  temporary file and an atomic rename, and appends one line to approvals.log.
- On load the PNG's SHA256 must match the JSON; a mismatch is refused (reported, never used).
- Profiles: 'day' by default. A separately approved 'night' (dark) profile is allowed, so a normally dark scene can
  be judged instead of being a permanent fault; the monitor uses the profile whose brightness is closest to now.
"""
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .measures import analysis_size, grey_small, measure

NAME = re.compile(r'^[A-Za-z0-9_-]+$')
MIN_FEATURES = 15          # ORB matches the movement check needs (obstruction.motion.CameraMotion default)


class Reference:
    """An approved (or, for clip evaluation only, an in-memory) reference with its analysis statistics."""
    def __init__(self, image, meta, config):
        self.image, self.meta = image, meta
        self.version = meta['version_id']
        self.profile = meta.get('profile', 'day')
        self.noise_baseline = meta.get('noise_baseline')
        cols, rows = config.grid
        self.grey = grey_small(image, config.analysis_width)
        self.stats = measure(self.grey, cols, rows)
        self.size = analysis_size(image.shape, config.analysis_width)
        self.aspect = image.shape[1] / image.shape[0]
        self.motion_grey = cv2.GaussianBlur(self.grey, (5, 5), 0).astype(np.uint8)


def _write_atomic(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def build_candidate(frames, config, profile='day', allow_dark=False):
    """Candidate reference from a short run of frames of the still, clear scene.

    Returns dict(image, noise_baseline, checks=[dict(name, ok, required, message)], ok). The median image removes
    sensor noise; the mean frame-to-frame difference is the noise baseline the frozen check compares against."""
    if len(frames) < 3:
        raise ValueError('a reference needs at least 3 frames')
    frames = list(frames)
    step = max(1, len(frames) // 15)            # at most ~15 frames in the median (memory at 1080p)
    image = np.median(np.stack(frames[::step]), axis=0).astype(np.uint8)
    greys = [grey_small(f, config.analysis_width) for f in frames]
    diffs = [float(np.abs(a - b).mean()) for a, b in zip(greys, greys[1:])]
    stats = measure(grey_small(image, config.analysis_width), *config.grid)
    orb = cv2.ORB_create(nfeatures=600, fastThreshold=10, edgeThreshold=15, patchSize=15)
    features = len(orb.detect(cv2.GaussianBlur(greys[-1], (5, 5), 0).astype(np.uint8), None))
    judgeable = float((stats['cell_edge'] >= config['cover']['min_reference_cell_edge']).mean())
    dark = config['brightness']['dark_mean']
    checks = [
        dict(name='still', ok=max(diffs) < 6., required=True,
             message=f'largest frame-to-frame change {max(diffs):.2f} grey levels (must be < 6: nothing moving)'),
        dict(name='brightness', ok=stats['mean'] >= dark or (allow_dark and profile != 'day'), required=True,
             message=f'mean grey {stats["mean"]:.0f} (>= {dark:.0f} required; a dark view needs its own profile, '
                     'e.g. night, and --allow-dark)'),
        dict(name='not_saturated', ok=stats['saturated_share'] < config['brightness']['bright_saturated_share'],
             required=True, message=f'{100 * stats["saturated_share"]:.0f}% saturated pixels'),
        dict(name='features', ok=features >= MIN_FEATURES, required=False,
             message=f'{features} ORB features (movement can only be checked with >= {MIN_FEATURES})'),
        dict(name='detail', ok=judgeable >= .25, required=False,
             message=f'{100 * judgeable:.0f}% of cells have enough detail for the lens-cover check (want >= 25%)'),
    ]
    return dict(image=image, noise_baseline=float(np.mean(diffs)), checks=checks, profile=profile,
                ok=all(c['ok'] for c in checks if c['required']), mean=stats['mean'], features=features)


def in_memory_reference(candidate, config, label='evaluation'):
    """A Reference that is NOT approved or stored: only for scoring recorded clips (scripts/tamper_monitor.py
    --reference-from-video). Its version says so in every log."""
    meta = dict(version_id=f'{label}-unapproved', profile=candidate['profile'],
                noise_baseline=candidate['noise_baseline'], operator=None)
    return Reference(candidate['image'], meta, config)


class ReferenceStore:
    def __init__(self, root, camera_id):
        if not NAME.match(camera_id):
            raise ValueError('camera_id may only contain letters, digits, - and _')
        self.root, self.camera_id = Path(root), camera_id
        self.folder = self.root / camera_id

    def versions(self, profile):
        pattern = re.compile(rf'^{re.escape(profile)}_v(\d{{3,}})\.json$')
        found = [(int(m.group(1)), p) for p in self.folder.glob(f'{profile}_v*.json') if (m := pattern.match(p.name))]
        return sorted(found)

    def approve(self, candidate, operator, settings_id, camera_settings=None, note=''):
        """Store a new approved version. Returns its version ID. Refuses a candidate that failed a required check."""
        profile = candidate['profile']
        if not NAME.match(profile):
            raise ValueError('profile may only contain letters, digits, - and _')
        if not operator or not operator.strip():
            raise ValueError('approval needs the name of the person approving')
        if not candidate['ok']:
            failed = [c['message'] for c in candidate['checks'] if c['required'] and not c['ok']]
            raise ValueError(f'reference not approved: {failed}')
        self.folder.mkdir(parents=True, exist_ok=True)
        number = (self.versions(profile)[-1][0] + 1) if self.versions(profile) else 1
        stem = f'{profile}_v{number:03d}'
        ok, png = cv2.imencode('.png', candidate['image'])
        if not ok:
            raise RuntimeError('could not encode the reference image')
        png = png.tobytes()
        version_id = f'{self.camera_id}-{stem}'
        meta = dict(version_id=version_id, camera_id=self.camera_id, profile=profile, operator=operator.strip(),
                    approved_local=datetime.now().isoformat(timespec='seconds'), settings_id=settings_id,
                    image_file=f'{stem}.png', image_sha256=hashlib.sha256(png).hexdigest(),
                    image_size=[int(candidate['image'].shape[1]), int(candidate['image'].shape[0])],
                    noise_baseline=candidate['noise_baseline'], mean_grey=candidate['mean'],
                    features=candidate['features'], checks=candidate['checks'], camera_settings=camera_settings,
                    note=note)
        _write_atomic(self.folder / f'{stem}.png', png)
        _write_atomic(self.folder / f'{stem}.json', json.dumps(meta, indent=1).encode())
        with open(self.folder / 'approvals.log', 'a', encoding='utf-8') as log:
            log.write(json.dumps(dict(time=meta['approved_local'], version_id=version_id, operator=meta['operator'],
                                      settings_id=settings_id, image_sha256=meta['image_sha256'])) + '\n')
            log.flush()
            os.fsync(log.fileno())
        return version_id

    def load(self, config):
        """Latest valid approved version of every profile -> ({profile: Reference}, [problems])."""
        references, problems = {}, []
        profiles = sorted({p.name.rsplit('_v', 1)[0] for p in self.folder.glob('*_v*.json')})
        for profile in profiles:
            # Only the LATEST version counts. If it is damaged the profile is refused (reported), never silently
            # replaced by an older approval.
            path = self.versions(profile)[-1][1] if self.versions(profile) else None
            if path is None:
                continue
            try:
                meta = json.loads(path.read_text(encoding='utf-8'))
                png = (self.folder / meta['image_file']).read_bytes()
                if hashlib.sha256(png).hexdigest() != meta['image_sha256']:
                    raise ValueError('image SHA256 does not match its approval record')
                image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError('image cannot be decoded')
                references[profile] = Reference(image, meta, config)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                problems.append(f'{path.name}: {error} (refused; approve the view again)')
        return references, problems
