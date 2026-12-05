"""Approve the clear reference view of a camera (Week 5 tamper checks). A person must approve it; it is never automatic.

Live camera: the camera's automatic exposure / focus / white balance are locked first (what the driver accepted is
recorded with the reference). Point the camera at its final view, keep the scene still and clear, then:
  SPACE  capture a candidate (3 s of frames; median image, noise baseline, checks shown)
  Y      approve the shown candidate (saved as a NEW version; older versions are kept)
  N      discard it and try again          Q / Esc  quit without approving
Video file (for recorded test setups): --at-s START captures from that time without a window, and --yes approves it.

Stored in <reference-dir>/<camera-id>/<profile>_vNNN.png + .json, plus approvals.log (append-only). A dark view
(night) needs its own profile and --allow-dark, e.g. --profile night --allow-dark.

  python scripts/approve_reference.py --source 0 --camera-id cam1 --operator "A. Kumar"
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tamper import DEFAULT_CONFIG, ReferenceStore, RobustCamera, build_candidate, load_config  # noqa: E402

DEFAULT_DIR = ROOT / 'references'


def show_candidate(candidate):
    view = candidate['image'].copy()
    y = 24
    for c in candidate['checks']:
        colour = (0, 200, 0) if c['ok'] else (0, 0, 255) if c['required'] else (0, 200, 255)
        text = ('OK   ' if c['ok'] else 'FAIL ' if c['required'] else 'WARN ') + c['message']
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .5, colour, 1, cv2.LINE_AA)
        y += 22
    prompt = 'Y = approve this view | N = try again' if candidate['ok'] else 'cannot be approved: N = try again'
    cv2.putText(view, prompt, (10, view.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    return view


def print_checks(candidate):
    for c in candidate['checks']:
        print(('  OK   ' if c['ok'] else '  FAIL ' if c['required'] else '  WARN ') + c['message'])


def video_frames(path, start_s, seconds):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f'cannot open {path}')
    capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    frames = []
    for _ in range(max(3, round(seconds * fps))):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def log_approval(args, cfg, version):
    """REFERENCE_APPROVED row in the camera's Week 6 event log (who approved which version)."""
    from reporting import EventLog, software_version
    folder = args.event_dir or ROOT / 'results/events' / args.camera_id
    log = EventLog(folder / 'events.csv', args.camera_id,
                   dict(software_version=software_version(), settings_id=cfg.settings_id), close_interrupted=False)
    log.instant('REFERENCE_APPROVED', 0., f'{args.profile} reference approved' + (f': {args.note}' if args.note else ''),
                operator=args.operator, versions=dict(reference_version=version))
    log.file.close()
    print(f'Logged in {folder / "events.csv"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default='0', help='camera index / stream URL, or a video file')
    parser.add_argument('--camera-id', required=True, help='letters, digits, - and _ (e.g. cam1)')
    parser.add_argument('--operator', required=True, help='name of the person approving the view')
    parser.add_argument('--profile', default='day', help="'day' (default), or e.g. 'night' for a dark view")
    parser.add_argument('--allow-dark', action='store_true', help='allow a dark view (not for the day profile)')
    parser.add_argument('--reference-dir', type=Path, default=DEFAULT_DIR)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--seconds', type=float, default=3., help='seconds of frames per candidate')
    parser.add_argument('--note', default='', help='free text stored with the approval (e.g. "after lens clean")')
    parser.add_argument('--at-s', type=float, help='video file only: capture from this time, no window')
    parser.add_argument('--yes', action='store_true', help='with --at-s: approve if all required checks pass')
    parser.add_argument('--backend', choices=['auto', 'dshow', 'msmf'], default='auto')
    parser.add_argument('--event-dir', type=Path,
                        help='Week 6 event log folder to record the approval in (default results/events/<camera-id>)')
    args = parser.parse_args()
    cfg = load_config(args.config)
    store = ReferenceStore(args.reference_dir, args.camera_id)
    source = int(args.source) if args.source.isdecimal() else args.source
    is_video = isinstance(source, str) and Path(source).is_file()

    if is_video:
        if args.at_s is None:
            parser.error('a video file needs --at-s (when the clear view starts)')
        candidate = build_candidate(video_frames(source, args.at_s, args.seconds), cfg, args.profile, args.allow_dark)
        print_checks(candidate)
        if not args.yes:
            print('Not approved (add --yes to approve).')
            return
        version = store.approve(candidate, args.operator, cfg.settings_id,
                                camera_settings=dict(source=str(source), at_s=args.at_s), note=args.note)
        print(f'Approved {version} in {store.folder}')
        log_approval(args, cfg, version)
        return

    backend = {'auto': cv2.CAP_ANY, 'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF}[args.backend]
    camera = RobustCamera(source, backend, lock=cfg['camera_lock'])
    window = 'Approve reference view - SPACE capture | Y approve | N retry | Q quit'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    sequence, candidate = 0, None
    try:
        while True:
            if candidate is None:
                sequence, frame = camera.next(sequence, wait_s=1.)
                if frame is None:
                    print('waiting for the camera ...', camera.status())
                    continue
                view = frame.copy()
                cv2.putText(view, f'{args.camera_id} / {args.profile}: keep the view clear and still, SPACE to capture',
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 2)
                cv2.imshow(window, view)
            key = cv2.waitKey(1 if candidate is None else 50) & 0xff
            if key in (ord('q'), 27):
                print('Quit; nothing approved.')
                return
            if candidate is None and key == ord(' '):
                frames, end = [], time.monotonic() + args.seconds
                while time.monotonic() < end:
                    sequence, frame = camera.next(sequence, wait_s=1.)
                    if frame is not None:
                        frames.append(frame)
                if len(frames) < 3:
                    print('too few frames; check the camera')
                    continue
                candidate = build_candidate(frames, cfg, args.profile, args.allow_dark)
                print_checks(candidate)
                cv2.imshow(window, show_candidate(candidate))
            elif candidate is not None and key == ord('n'):
                candidate = None
            elif candidate is not None and key == ord('y') and candidate['ok']:
                version = store.approve(candidate, args.operator, cfg.settings_id,
                                        camera_settings=dict(source=str(source), lock=camera.lock_report),
                                        note=args.note)
                print(f'Approved {version} in {store.folder}')
                print('camera settings recorded:', json.dumps(camera.lock_report))
                log_approval(args, cfg, version)
                return
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
