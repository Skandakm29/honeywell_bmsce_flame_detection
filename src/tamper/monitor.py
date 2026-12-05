"""Week 5 camera tamper / health monitor: rules on simple image measurements against an APPROVED reference view.

It only reads frames (and, for the fire rule, whether the flame detector is active). It never changes, delays or
suppresses flame detection, and it never writes or re-learns the reference (see reference.py).

States, highest priority first (when several faults are true at once, the first one is the state; all are listed):
  STREAM_LOST   no frame for stream.lost_after_s
  FROZEN        for frozen.identical_s: identical frames, or new frames whose source timestamp does not advance
                (only once that timestamp has been seen to advance: many webcams report 0); or for frozen.noise_s:
                frame-to-frame noise below noise_ratio x the reference's noise baseline (a stuck stream that is
                re-encoded is not bit-identical). The noise check is off when the reference's baseline is below
                min_baseline_noise (compressed video without sensor noise: a still scene would look frozen).
  LENS_COVERED  >= cover.share of the cells that had detail in the reference have none now (no edges, almost no grey
                variation), in a region touching the frame border, for cover.on_s
  VIEW_CHANGED  camera shifted / rotated / zoomed against the reference beyond moved.* (degrees), for moved.on_s
  DEFOCUSED     edge strength below focus.sharpness_ratio x the reference's, for focus.on_s
  TOO_BRIGHT    >= bright_saturated_share of the pixels saturated, or mean grey >= bright_mean, for bright_on_s
  TOO_DARK      only with brightness.dark_policy = 'fault' (default 'uncertain', see below)
  UNCERTAIN     nothing confirmed, but the view cannot be trusted right now: a check has failed for at least
                states.pending_s but is not confirmed yet, no approved
                reference, too dark to judge, camera position unknown. Never shown as NORMAL.
  RECOVERING    every fault has cleared; all checks must pass for states.recover_s (and, if configured, the
                operator must acknowledge) before NORMAL.
  NORMAL

Ownership with Week 4 (one event gives one fault): W5 LENS_COVERED needs a cover with NO detail touching the border
(at the lens); an object in the scene that still has texture is a W4 obstruction. While W5 is in STREAM_LOST, FROZEN,
LENS_COVERED or VIEW_CHANGED it owns the view (owns_view=True) and the caller pauses the W4 zone alarms.

Fire rule: smoke lowers contrast and a flame changes brightness, so while the flame detector is active (and for
states.fire_hold_s after) LENS_COVERED and DEFOCUSED are not RAISED from contrast loss; the frame gets the note
'visibility reduced during fire' instead. A cover / focus fault that was already active before the fire stays.

Darkness (dark_policy 'uncertain', the default until the mentor decides): a frame darker than brightness.dark_mean,
when the active reference is not itself dark, is UNCERTAIN ('lights off or lens covered by something dark: cannot be
told apart'). Like every UNCERTAIN it drives the fault output after states.uncertain_fault_after_s (300 s, the
ISO 7240-29 reporting limit). A site that is normally dark approves a separate night reference; then dark is normal.

Start-up (including after a power cut): UNCERTAIN until the first frame arrives, then RECOVERING: the stored,
approved view must pass every check for states.recover_s before NORMAL. Nothing is learned at start-up.

Every state other than NORMAL is degraded: fire detection on this camera cannot be fully trusted.
"""
import math

import cv2
import numpy as np

from obstruction.motion import CameraMotion

from .measures import (border_component_share, covered_cells, frame_hash, grey_small, measure, sharpness_ratio)

PRIORITY = ('STREAM_LOST', 'FROZEN', 'LENS_COVERED', 'VIEW_CHANGED', 'DEFOCUSED', 'TOO_BRIGHT', 'TOO_DARK')
OWNS_VIEW = {'STREAM_LOST', 'FROZEN', 'LENS_COVERED', 'VIEW_CHANGED'}
TEXT = {
    'STREAM_LOST': 'no frames from the camera',
    'FROZEN': 'the picture is not changing (stuck stream)',
    'LENS_COVERED': 'the lens is covered',
    'VIEW_CHANGED': 'the camera has moved from its approved view',
    'DEFOCUSED': 'the picture is out of focus or smeared',
    'TOO_BRIGHT': 'the picture is too bright (glare / light into the lens)',
    'TOO_DARK': 'the picture is too dark',
}
DARK_TEXT = 'too dark to judge: lights off or lens covered by something dark (cannot be told apart)'


class Debounce:
    """Raw condition -> active after it has held on_s; inactive after it has been false off_s."""
    def __init__(self, on_s, off_s):
        self.on_s, self.off_s = on_s, off_s
        self.active, self.raw = False, False
        self._raw_since = self._clear_since = None

    def update(self, raw, t):
        self.raw = bool(raw)
        if raw:
            self._clear_since = None
            self._raw_since = t if self._raw_since is None else self._raw_since
            if not self.active and t - self._raw_since >= self.on_s - 1e-9:
                self.active = True
        else:
            self._raw_since = None
            if self.active:
                self._clear_since = t if self._clear_since is None else self._clear_since
                if t - self._clear_since >= self.off_s - 1e-9:
                    self.active, self._clear_since = False, None
        return self.active

    def pending_for(self, t):
        """Seconds the raw condition has held without being confirmed yet (0 if not pending)."""
        return t - self._raw_since if self.raw and not self.active and self._raw_since is not None else 0.


class TamperMonitor:
    def __init__(self, config, references=None, problems=(), confirm_at_start=True):
        """references: {profile: Reference} (ReferenceStore.load). problems: messages from loading them.
        confirm_at_start: start in RECOVERING (the default; False only for tests that time a single fault)."""
        self.cfg = config
        self.references = dict(references or {})
        self.problems = list(problems)
        c, off = config, config['states']['off_s']
        b = c['brightness']
        dark_on = b['dark_fault_after_s'] if b['dark_fault_after_s'] is not None else c['states']['uncertain_fault_after_s']
        self.conditions = dict(
            STREAM_LOST=Debounce(c['stream']['lost_after_s'], 0.),   # frames back -> RECOVERING checks the view
            FROZEN_IDENTICAL=Debounce(c['frozen']['identical_s'], off),
            FROZEN_TIMESTAMP=Debounce(c['frozen']['identical_s'], off),
            FROZEN_NOISE=Debounce(c['frozen']['noise_s'], off),
            LENS_COVERED=Debounce(c['cover']['on_s'], off),
            VIEW_CHANGED=Debounce(c['moved']['on_s'], off),
            DEFOCUSED=Debounce(c['focus']['on_s'], off),
            TOO_BRIGHT=Debounce(b['bright_on_s'], off),
            TOO_DARK=Debounce(dark_on, off),
            MOTION_UNKNOWN=Debounce(c['moved']['unknown_s'], off))
        self.motion, self._motion_for = None, None
        self.shift_px = config.degrees_to_pixels(c['moved']['shift_deg'])
        self._last_hash = self._previous = None
        self._last_source_time, self._source_clock = None, False   # the source timestamp has advanced at least once
        self._last_flame = None
        self._had_fault, self._recover_since, self._acknowledged = confirm_at_start, None, False
        self._starting, self._seen_frame = confirm_at_start, False
        self._uncertain_since = None
        self.state, self._spell = 'NORMAL', None

    # --- reference -------------------------------------------------------------------------------------------
    def _select(self, live_mean, frame_shape):
        """Approved reference whose brightness is closest to now (day / night profiles)."""
        if not self.references:
            return None, ('NO APPROVED REFERENCE: approve the clear view first (scripts/approve_reference.py)'
                          + ('; ' + '; '.join(self.problems) if self.problems else ''))
        aspect = frame_shape[1] / frame_shape[0]
        usable = [r for r in self.references.values() if abs(aspect / r.aspect - 1) <= .01]
        if not usable:
            return None, 'frame shape does not match the approved reference (other camera mode?): approve again'
        best = min(usable, key=lambda r: abs(math.log1p(live_mean) - math.log1p(r.stats['mean'])))
        return best, None

    def _motion_check(self, reference, grey, t):
        if self._motion_for is not reference.version:
            m = self.cfg['moved']
            self.motion = CameraMotion(shift_px=self.shift_px, angle_deg=m['angle_deg'],
                                       scale_change=m['scale_change'], check_s=m['check_s'])
            self.motion.set_reference(reference.motion_grey)
            self._motion_for = reference.version
        return self.motion.update(cv2.GaussianBlur(grey, (5, 5), 0).astype(np.uint8), t)

    # --- per frame -------------------------------------------------------------------------------------------
    def update(self, frame, t, flame_active=False, source_time=None):
        """frame: BGR image, or None when the stream gave no new frame. t: seconds (video time or monotonic).
        flame_active: the flame detector has a candidate or alarm now (Week 2 WARNING or ALARM).
        source_time: the camera's own timestamp of this frame (RobustCamera.source_ms), or None."""
        cfg = self.cfg
        if flame_active:
            self._last_flame = t
        fire = self._last_flame is not None and t - self._last_flame <= cfg['states']['fire_hold_s'] + 1e-9
        uncertain, notes = [], []
        m = dict(reference_version=None)
        cond = self.conditions
        if frame is None:
            cond['STREAM_LOST'].update(True, t)     # the other checks keep their state: nothing to measure
            if not self._seen_frame:
                uncertain.append('starting up: no frame received yet')
        else:
            self._seen_frame = True
            cond['STREAM_LOST'].update(False, t)
            digest = frame_hash(frame)
            identical = digest == self._last_hash
            self._last_hash = digest
            grey = grey_small(frame, cfg.analysis_width)
            live = measure(grey, *cfg.grid)
            diff = (float(np.abs(grey - self._previous).mean())
                    if self._previous is not None and self._previous.shape == grey.shape else None)
            self._previous = grey
            reference, problem = self._select(live['mean'], frame.shape)
            if problem:
                uncertain.append(problem)
            m.update(mean_grey=round(live['mean'], 2), saturated_share=round(live['saturated_share'], 4),
                     frame_diff=None if diff is None else round(diff, 3), identical=identical)
            cond['FROZEN_IDENTICAL'].update(identical, t)
            stuck_clock = False
            if source_time is not None and source_time > 0:
                if self._last_source_time is not None:
                    if source_time != self._last_source_time:
                        self._source_clock = True
                    else:
                        stuck_clock = self._source_clock
                self._last_source_time = source_time
            cond['FROZEN_TIMESTAMP'].update(stuck_clock, t)
            m['source_clock_checked'] = self._source_clock
            baseline = reference.noise_baseline if reference else None
            noise_ok = baseline is not None and baseline >= cfg['frozen']['min_baseline_noise'] and diff is not None
            cond['FROZEN_NOISE'].update(noise_ok and diff < cfg['frozen']['noise_ratio'] * baseline, t)
            m['noise_check'] = baseline is not None and baseline >= cfg['frozen']['min_baseline_noise']
            b = cfg['brightness']
            dark = live['mean'] < b['dark_mean'] and not (reference and reference.stats['mean'] < b['dark_mean'])
            bright = live['saturated_share'] >= b['bright_saturated_share'] or live['mean'] >= b['bright_mean']
            cond['TOO_BRIGHT'].update(bright, t)
            cond['TOO_DARK'].update(dark and b['dark_policy'] == 'fault', t)
            if dark and b['dark_policy'] == 'uncertain':
                uncertain.append(DARK_TEXT)
            cover = defocus = moved = unknown = False
            if reference is not None:
                m['reference_version'] = reference.version
                if not dark and not bright:      # contrast checks are meaningless in the dark or in glare
                    c = cfg['cover']
                    covered, judgeable = covered_cells(live, reference.stats, c)
                    share = border_component_share(covered, judgeable, c['must_touch_border'])
                    enough = judgeable.sum() >= 4
                    cover = enough and share >= c['share']
                    ratio = sharpness_ratio(live, reference.stats, c['min_reference_cell_edge'])
                    defocus = ratio is not None and ratio < cfg['focus']['sharpness_ratio'] and not cover
                    m.update(covered_share=round(share, 3), judgeable_share=round(float(judgeable.mean()), 3),
                             sharpness_ratio=None if ratio is None else round(ratio, 3))
                    # Fire rule: do not RAISE a cover / focus fault from contrast loss during a fire. One that was
                    # already active before the fire (a hand on the lens, then a flame in the clear part) stays.
                    held_cover = fire and cover and not cond['LENS_COVERED'].active
                    held_defocus = fire and defocus and not cond['DEFOCUSED'].active
                    if held_cover or held_defocus:
                        notes.append('visibility reduced during fire (no lens-cover / focus fault raised from '
                                     'contrast loss while the flame detector is active)')
                        cover, defocus = cover and not held_cover, defocus and not held_defocus
                if not dark:
                    out = self._motion_check(reference, grey, t)
                    moved, unknown = bool(out['moved']), not out['known']
                    if out['known']:
                        f = (cfg.analysis_width / 2) / math.tan(math.radians(cfg['hfov_deg']) / 2)
                        m.update(shift_deg=round(math.degrees(math.atan(out['shift_px'] / f)), 3),
                                 angle_deg=round(out['angle_deg'], 3), scale=round(out['scale'], 4))
            cond['LENS_COVERED'].update(cover, t)
            cond['DEFOCUSED'].update(defocus, t)
            cond['VIEW_CHANGED'].update(moved, t)
            cond['MOTION_UNKNOWN'].update(unknown and not cover and not bright, t)
        return self._decide(t, uncertain, notes, m)

    def _active(self, name):
        if name == 'FROZEN':
            return any(self.conditions[k].active for k in ('FROZEN_IDENTICAL', 'FROZEN_TIMESTAMP', 'FROZEN_NOISE'))
        return self.conditions[name].active

    def _pending(self, name, t):
        """A check that has looked wrong for at least states.pending_s but is not confirmed yet. Shorter blips (a
        duplicated frame, a hand passing) do not change the state and do not restart RECOVERING."""
        grace = self.cfg['states']['pending_s'] - 1e-9
        if name == 'FROZEN':
            return not self._active('FROZEN') and max(self.conditions[k].pending_for(t) for k in (
                'FROZEN_IDENTICAL', 'FROZEN_TIMESTAMP', 'FROZEN_NOISE')) >= grace
        return self.conditions[name].pending_for(t) >= grace

    def _decide(self, t, uncertain, notes, measures):
        cfg = self.cfg
        faults = [n for n in PRIORITY if self._active(n)]
        pending = [n for n in PRIORITY if self._pending(n, t)]
        if self.conditions['MOTION_UNKNOWN'].active and not faults:
            uncertain.append('camera position cannot be checked (too few matching features with the reference)')
        if faults:
            state = faults[0]
            reason = TEXT[state] + (f' (also: {", ".join(faults[1:])})' if faults[1:] else '')
            self._had_fault, self._recover_since, self._acknowledged = True, None, False
            self._starting = False
        elif pending or uncertain:
            state = 'UNCERTAIN'
            reason = '; '.join(uncertain + [f'checking: {TEXT[p]}' for p in pending])
            self._recover_since = None
        elif self._had_fault:
            self._recover_since = t if self._recover_since is None else self._recover_since
            waited = t - self._recover_since
            operator_ok = self._acknowledged or not cfg['states']['recover_needs_operator']
            if waited >= cfg['states']['recover_s'] - 1e-9 and operator_ok:
                state, reason = 'NORMAL', 'approved view confirmed'
                self._had_fault, self._recover_since, self._acknowledged = False, None, False
                self._starting = False
            else:
                state = 'RECOVERING'
                reason = (f'all checks pass; confirming for {cfg["states"]["recover_s"]:.0f} s ({waited:.0f} s so far)'
                          if waited < cfg['states']['recover_s'] else 'all checks pass; waiting for the operator (K)')
                if self._starting:
                    reason = 'start-up: ' + reason
        else:
            state, reason = 'NORMAL', 'approved view confirmed'
        if state == 'UNCERTAIN':
            self._uncertain_since = t if self._uncertain_since is None else self._uncertain_since
        else:
            self._uncertain_since = None
        uncertain_too_long = (state == 'UNCERTAIN' and
                              t - self._uncertain_since >= cfg['states']['uncertain_fault_after_s'] - 1e-9)
        fault = state in PRIORITY or uncertain_too_long
        if uncertain_too_long:
            reason += f' (uncertain for >= {cfg["states"]["uncertain_fault_after_s"]:.0f} s: reported as a fault)'
        finished, started = self._spells(state, reason, faults, t, measures.get('reference_version'))
        return dict(state=state, reason=reason, degraded=state != 'NORMAL', fault=fault, faults=faults,
                    pending=pending, uncertain=uncertain, notes=notes, owns_view=state in OWNS_VIEW,
                    measures=measures, events=finished, started=started, settings_id=cfg.settings_id)

    def _spells(self, state, reason, faults, t, reference_version):
        """One event per spell of a non-NORMAL state: (finished events, started event or None)."""
        finished, started = [], None
        if state != self.state:
            if self._spell is not None:
                finished.append(self._close(t))
            if state != 'NORMAL':
                self._spell = dict(state=state, reason=reason, start_s=t, end_s=None, faults=set(faults),
                                   reference_version=reference_version)
                started = dict(self._spell, faults=sorted(self._spell['faults']))
            self.state = state
        if self._spell is not None:
            self._spell['faults'] |= set(faults)
        return finished, started

    def _close(self, t):
        spell, self._spell = self._spell, None
        return dict(spell, end_s=t, duration_s=round(t - spell['start_s'], 3), faults=sorted(spell['faults']))

    def close(self, t):
        """Finish the open spell at the end of the stream."""
        return [self._close(t)] if self._spell is not None else []

    def acknowledge(self):
        """Operator OK after a fault (only needed with states.recover_needs_operator)."""
        self._acknowledged = True
