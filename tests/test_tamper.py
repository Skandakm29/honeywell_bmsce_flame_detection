"""Week 5 tamper / camera health (src/tamper). Synthetic scenes only: these check the logic, not real-camera accuracy."""
import copy
import hashlib
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
import cv2
import numpy as np
from obstruction import ReferenceDetector, SceneMonitor
from tamper import (OWNS_VIEW, PRIORITY, ReferenceStore, RobustCamera, TamperConfig, TamperMonitor, build_candidate,
                    in_memory_reference, load_config, lock_auto)
from test_obstruction_zones import config as zone_config

RNG = np.random.default_rng(0)
CFG = load_config()


def scene(seed=0, w=640, h=480):
    """Textured scene of random rectangles (corners for the movement check, detail in every cell)."""
    r = np.random.default_rng(seed)
    image = np.full((h, w), 110, np.uint8)
    for _ in range(150):
        x, y = r.integers(0, w - 20), r.integers(0, h - 20)
        cv2.rectangle(image, (int(x), int(y)), (int(x + r.integers(10, 80)), int(y + r.integers(10, 80))),
                      int(r.integers(30, 230)), -1)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


NOISE = {}


def noisy(image, sigma=2.):
    """Sensor noise: one of 40 precomputed noise images per (shape, sigma), drawn at random (fast; two consecutive
    frames are rarely identical, and never for long)."""
    key = (image.shape, sigma)
    if key not in NOISE:
        NOISE[key] = [np.round(RNG.normal(0, sigma, image.shape)).astype(np.int16) for _ in range(40)]
    return np.clip(image + NOISE[key][RNG.integers(40)], 0, 255).astype(np.uint8)


def shifted(image, dx=0., dy=0., angle=0.):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    matrix[:, 2] += [dx, dy]
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)


def covered(image, width=400, grey=120):
    """A hand / cloth at the lens: uniform, out of focus, coming in from the left edge."""
    out = image.copy()
    out[:, :width] = grey
    return cv2.GaussianBlur(out, (31, 31), 0)


BG = scene()


def reference(cfg=CFG, image=BG, profile='day', allow_dark=False):
    return in_memory_reference(build_candidate([noisy(image) for _ in range(20)], cfg, profile, allow_dark), cfg)


def config(**changes):
    """tamper_v1 with some values changed ({'states.recover_s': 5})."""
    data = copy.deepcopy(CFG.data)
    for key, value in changes.items():
        section, name = key.split('.')
        data[section][name] = value
    return TamperConfig(data)


def run(frames, cfg=CFG, refs=None, fps=10., flame=None):
    """frames: list of BGR images or None (no frame). Returns (monitor, outputs). The start-up confirmation is off
    here so fault timings start from a NORMAL state; StartupTests check it."""
    monitor = TamperMonitor(cfg, {'day': reference(cfg)} if refs is None else refs, confirm_at_start=False)
    outs = [monitor.update(f, i / fps, bool(flame and flame(i / fps))) for i, f in enumerate(frames)]
    return monitor, outs


def first(outs, state, fps=10.):
    return next((i / fps for i, o in enumerate(outs) if o['state'] == state), None)


def normal(seconds, fps=10.):
    return [noisy(BG) for _ in range(int(seconds * fps))]


class ConfigTests(unittest.TestCase):
    def test_settings_id_is_stable_and_follows_the_values(self):
        self.assertEqual(load_config().settings_id, CFG.settings_id)
        self.assertTrue(CFG.settings_id.startswith('tamper_v1-'))
        self.assertNotEqual(config(**{'states.recover_s': 11.}).settings_id, CFG.settings_id)

    def test_degrees_do_not_depend_on_resolution(self):
        # 1 degree at hfov 62: f = 160 / tan(31 deg) = 266.3 px at 320 wide -> 4.65 px; twice that at 640.
        self.assertAlmostEqual(CFG.degrees_to_pixels(1.), 4.648, places=2)
        self.assertAlmostEqual(CFG.degrees_to_pixels(1., 640), 2 * CFG.degrees_to_pixels(1.), places=6)

    def test_bad_values_are_refused(self):
        with self.assertRaises(ValueError):
            config(**{'brightness.dark_policy': 'ignore'})
        data = copy.deepcopy(CFG.data)
        del data['cover']['share']
        with self.assertRaises(ValueError):
            TamperConfig(data)


class StateTests(unittest.TestCase):
    def test_clear_view_stays_normal(self):
        _, outs = run(normal(60))
        self.assertTrue(all(o['state'] == 'NORMAL' and not o['degraded'] and not o['fault'] for o in outs))
        self.assertFalse(any(o['events'] or o['started'] for o in outs))

    def test_lens_covered_then_recovering_then_normal(self):
        monitor, outs = run(normal(2) + [noisy(covered(BG)) for _ in range(80)] + normal(30))
        self.assertEqual(outs[25]['state'], 'NORMAL')                    # 0.5 s: a blip, inside states.pending_s
        self.assertEqual(outs[35]['state'], 'UNCERTAIN')                 # 1.5 s: pending, never NORMAL
        self.assertAlmostEqual(first(outs, 'LENS_COVERED'), 2 + CFG['cover']['on_s'], delta=.15)
        self.assertTrue(outs[60]['fault'] and outs[60]['owns_view'])
        self.assertEqual(outs[100]['state'], 'LENS_COVERED')              # clears after states.off_s
        self.assertEqual(outs[125]['state'], 'RECOVERING')
        back = first(outs[100:], 'NORMAL') + 10
        self.assertAlmostEqual(back, 10 + CFG['states']['off_s'] + CFG['states']['recover_s'], delta=.3)
        spells = [e for o in outs for e in o['events']]
        self.assertEqual([e['state'] for e in spells], ['UNCERTAIN', 'LENS_COVERED', 'RECOVERING'])

    def test_textured_object_in_front_is_not_lens_covered(self):
        """W4 owns an object that still has texture (review point 8)."""
        board = BG.copy()
        board[:, :300] = scene(5)[:, :300]
        _, outs = run(normal(2) + [noisy(board) for _ in range(150)])
        self.assertNotIn('LENS_COVERED', {o['state'] for o in outs})
        self.assertFalse(any(o['fault'] for o in outs))

    def test_small_cover_below_the_share_is_not_a_fault(self):
        _, outs = run(normal(2) + [noisy(covered(BG, width=120)) for _ in range(100)])
        self.assertFalse(any(o['fault'] for o in outs))

    def test_cover_not_touching_the_border_is_not_lens_covered(self):
        patch = BG.copy()
        patch[120:360, 160:480] = 120
        _, outs = run(normal(2) + [noisy(patch) for _ in range(100)])
        self.assertNotIn('LENS_COVERED', {o['state'] for o in outs})

    def test_defocus(self):
        _, outs = run(normal(2) + [noisy(cv2.GaussianBlur(BG, (31, 31), 0)) for _ in range(150)])
        self.assertAlmostEqual(first(outs, 'DEFOCUSED'), 2 + CFG['focus']['on_s'], delta=.15)
        self.assertNotIn('LENS_COVERED', {o['state'] for o in outs})

    def test_moved_then_put_back(self):
        moved = shifted(BG, dx=20)       # 10 px at 320 = 2.1 deg > 1 deg
        _, outs = run(normal(2) + [noisy(moved) for _ in range(60)] + normal(30))
        self.assertAlmostEqual(first(outs, 'VIEW_CHANGED'), 2 + CFG['moved']['on_s'], delta=.3)
        self.assertGreater(outs[50]['measures']['shift_deg'], 1.5)
        states = [o['state'] for o in outs[80:]]
        self.assertIn('RECOVERING', states)
        self.assertEqual(states[-1], 'NORMAL')

    def test_rotation(self):
        _, outs = run(normal(2) + [noisy(shifted(BG, angle=2.)) for _ in range(60)])
        self.assertEqual(outs[-1]['state'], 'VIEW_CHANGED')

    def test_vibration_is_not_a_fault(self):
        """Mount tapped / fan on the table: +-0.4 deg shaking around the approved view."""
        frames = [noisy(shifted(BG, dx=4 * (-1) ** i)) for i in range(300)]
        _, outs = run(frames)
        self.assertFalse(any(o['fault'] for o in outs))

    def test_slow_drift_is_caught_once_past_the_limit(self):
        """Tape loosening: 1 px (at 640) more every 2 s. The reference never adapts, so the drift adds up."""
        frames = [noisy(shifted(BG, dx=i / 20)) for i in range(600)]
        _, outs = run(frames)
        hit = first(outs, 'VIEW_CHANGED')
        self.assertIsNotNone(hit)
        limit_px_640 = CFG.degrees_to_pixels(CFG['moved']['shift_deg'], 640)
        shift_at_hit = hit * 10 / 20                                       # px at 640 when it was reported
        self.assertGreater(shift_at_hit, limit_px_640)                     # not before the limit
        self.assertLess(hit, limit_px_640 * 2 + CFG['moved']['on_s'] + 2)  # and soon after it

    def test_frozen_identical_frames(self):
        _, outs = run(normal(2) + [BG] * 60)
        self.assertAlmostEqual(first(outs, 'FROZEN'), 2 + CFG['frozen']['identical_s'], delta=.15)

    def test_frozen_re_encoded_stream(self):
        """A stuck stream that is not bit-identical (one pixel flips): caught by the noise check."""
        frozen = noisy(BG)
        frames = []
        for i in range(150):
            f = frozen.copy()
            f[0, 0] = i % 2 * 255
            frames.append(f)
        _, outs = run(normal(2) + frames)
        self.assertAlmostEqual(first(outs, 'FROZEN'), 2 + CFG['frozen']['noise_s'], delta=.2)

    def test_frozen_by_source_timestamp(self):
        """Frames keep arriving (not identical: a re-encoded stuck stream) but the camera clock stopped."""
        monitor = TamperMonitor(CFG, {'day': reference()}, confirm_at_start=False)
        outs = [monitor.update(noisy(BG), i / 10, source_time=1000 + 100 * i) for i in range(20)]
        outs += [monitor.update(noisy(BG), 2 + i / 10, source_time=3000.) for i in range(40)]
        self.assertAlmostEqual(first(outs, 'FROZEN'), 2 + CFG['frozen']['identical_s'], delta=.25)

    def test_camera_without_a_timestamp_is_not_frozen(self):
        monitor = TamperMonitor(CFG, {'day': reference()}, confirm_at_start=False)
        outs = [monitor.update(noisy(BG), i / 10, source_time=0.) for i in range(100)]
        self.assertTrue(all(o['state'] == 'NORMAL' for o in outs))
        self.assertFalse(outs[-1]['measures']['source_clock_checked'])

    def test_noise_check_is_off_without_sensor_noise(self):
        """Compressed video of a still scene changes by ~0.03 grey levels a frame: must not be called frozen."""
        clean = [BG.copy() for _ in range(20)]
        for i, f in enumerate(clean):
            f[0, i] = 1                                     # not bit-identical, but no noise at all
        ref = in_memory_reference(build_candidate(clean, CFG), CFG)
        frames = []
        for i in range(200):
            f = BG.copy()
            f[1, i % 600] = 255
            frames.append(f)
        _, outs = run(frames, refs={'day': ref})
        self.assertFalse(outs[-1]['measures']['noise_check'])
        self.assertNotIn('FROZEN', {o['state'] for o in outs})

    def test_stream_lost_then_back(self):
        _, outs = run(normal(2) + [None] * 50 + normal(20))
        self.assertAlmostEqual(first(outs, 'STREAM_LOST'), 2 + CFG['stream']['lost_after_s'], delta=.15)
        self.assertEqual(outs[71]['state'], 'RECOVERING')
        self.assertEqual(outs[-1]['state'], 'NORMAL')

    def test_camera_moved_during_an_outage_is_not_normal_after_reconnect(self):
        _, outs = run(normal(2) + [None] * 50 + [noisy(shifted(BG, dx=30)) for _ in range(100)])
        after = [o['state'] for o in outs[70:]]
        self.assertNotIn('NORMAL', after)
        self.assertEqual(after[-1], 'VIEW_CHANGED')

    def test_too_bright_then_clears(self):
        glare = np.full_like(BG, 255)
        glare[:100] = BG[:100]
        _, outs = run(normal(2) + [noisy(glare) for _ in range(150)] + normal(30))
        self.assertEqual(outs[30]['state'], 'UNCERTAIN')
        self.assertAlmostEqual(first(outs, 'TOO_BRIGHT'), 2 + CFG['brightness']['bright_on_s'], delta=.15)
        self.assertEqual(outs[-1]['state'], 'NORMAL')

    def test_dark_with_day_reference_is_uncertain_not_a_fault_at_first(self):
        cfg = config(**{'states.uncertain_fault_after_s': 20.})
        dark = (BG * .08).astype(np.uint8)
        _, outs = run(normal(2) + [noisy(dark, 1) for _ in range(300)], cfg)
        self.assertTrue(all(o['state'] == 'UNCERTAIN' for o in outs[25:]))
        self.assertIn('cannot be told apart', outs[100]['reason'])
        self.assertFalse(outs[100]['fault'])                    # not a fault yet
        self.assertTrue(outs[-1]['fault'])                      # uncertain too long -> fault output

    def test_dark_policy_fault(self):
        cfg = config(**{'brightness.dark_policy': 'fault', 'brightness.dark_fault_after_s': 5.})
        dark = (BG * .08).astype(np.uint8)
        _, outs = run(normal(2) + [noisy(dark, 1) for _ in range(100)], cfg)
        self.assertEqual(outs[-1]['state'], 'TOO_DARK')

    def test_night_reference_makes_a_dark_scene_normal(self):
        dark = (BG * .08).astype(np.uint8)
        refs = {'day': reference(), 'night': reference(image=dark, profile='night', allow_dark=True)}
        _, outs = run(normal(2) + [noisy(dark, 1) for _ in range(100)] + normal(5), refs=refs)
        self.assertTrue(all(o['state'] == 'NORMAL' for o in outs))
        self.assertEqual(outs[50]['measures']['reference_version'], refs['night'].version)

    def test_fire_rule_contrast_loss_during_fire_is_not_a_fault(self):
        """Smoke / flame: no DEFOCUSED or LENS_COVERED from contrast loss while the flame detector is active."""
        hazy = [noisy(cv2.GaussianBlur(BG, (31, 31), 0)) for _ in range(400)]
        _, outs = run(normal(2) + hazy, flame=lambda t: t < 20)
        during = outs[20:200]
        self.assertFalse(any(o['state'] in ('DEFOCUSED', 'LENS_COVERED') for o in during))
        self.assertTrue(any('visibility reduced during fire' in n for o in during for n in o['notes']))
        # after the fire (plus fire_hold_s) the contrast loss counts again
        self.assertEqual(outs[-1]['state'], 'DEFOCUSED')

    def test_fire_rule_keeps_a_cover_that_was_there_before_the_fire(self):
        """Hand on the lens first, then a flame in the clear part: still LENS_COVERED (and degraded)."""
        frames = normal(2) + [noisy(covered(BG)) for _ in range(150)]
        _, outs = run(frames, flame=lambda t: t >= 8)
        self.assertEqual(first(outs, 'LENS_COVERED'), 2 + CFG['cover']['on_s'])
        self.assertTrue(all(o['state'] == 'LENS_COVERED' and o['degraded'] for o in outs[60:]))

    def test_priority_when_several_faults_are_true(self):
        _, outs = run(normal(2) + [shifted(BG, dx=30)] * 80)     # moved AND frozen
        self.assertEqual(outs[-1]['state'], 'FROZEN')
        self.assertEqual(outs[-1]['faults'][:2], ['FROZEN', 'VIEW_CHANGED'])

    def test_every_non_normal_state_is_degraded(self):
        _, outs = run(normal(2) + [noisy(covered(BG)) for _ in range(80)] + [None] * 40 + normal(20))
        for o in outs:
            self.assertEqual(o['degraded'], o['state'] != 'NORMAL')
            self.assertEqual(o['owns_view'], o['state'] in OWNS_VIEW)
            if o['state'] in PRIORITY:
                self.assertTrue(o['fault'])

    def test_frame_rate_independent(self):
        times = []
        for fps in (5., 10.):
            frames = ([noisy(BG) for _ in range(int(2 * fps))] + [noisy(covered(BG)) for _ in range(int(10 * fps))])
            _, outs = run(frames, fps=fps)
            times.append(first(outs, 'LENS_COVERED', fps))
        self.assertAlmostEqual(times[0], times[1], delta=.25)

    def test_no_reference_is_never_normal(self):
        _, outs = run(normal(10), refs={})
        self.assertTrue(all(o['state'] == 'UNCERTAIN' for o in outs))
        self.assertIn('NO APPROVED REFERENCE', outs[0]['reason'])

    def test_other_camera_mode_is_uncertain(self):
        _, outs = run([noisy(cv2.resize(BG, (640, 360))) for _ in range(10)])
        self.assertIn('frame shape does not match', outs[-1]['reason'])

    def test_operator_acknowledgement(self):
        cfg = config(**{'states.recover_needs_operator': True})
        monitor = TamperMonitor(cfg, {'day': reference(cfg)}, confirm_at_start=False)
        frames = normal(2) + [noisy(covered(BG)) for _ in range(60)] + normal(30)
        outs = [monitor.update(f, i / 10) for i, f in enumerate(frames)]
        self.assertEqual(outs[-1]['state'], 'RECOVERING')
        monitor.acknowledge()
        self.assertEqual(monitor.update(noisy(BG), len(frames) / 10)['state'], 'NORMAL')

    def test_close_finishes_the_open_spell(self):
        monitor, outs = run(normal(1) + [BG] * 40)
        events = monitor.close(5.)
        self.assertEqual(events[0]['state'], 'FROZEN')
        self.assertEqual(events[0]['end_s'], 5.)


class ReferenceStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = ReferenceStore(self.tmp.name, 'cam1')

    def tearDown(self):
        self.tmp.cleanup()

    def candidate(self, image=BG, **kw):
        return build_candidate([noisy(image) for _ in range(10)], CFG, **kw)

    def test_approve_and_load_versions(self):
        v1 = self.store.approve(self.candidate(), 'Asha', CFG.settings_id)
        v2 = self.store.approve(self.candidate(), 'Ravi', CFG.settings_id)
        self.assertEqual((v1, v2), ('cam1-day_v001', 'cam1-day_v002'))
        refs, problems = self.store.load(CFG)
        self.assertEqual(problems, [])
        self.assertEqual(refs['day'].version, v2)
        self.assertEqual(refs['day'].meta['operator'], 'Ravi')
        self.assertEqual(len((self.store.folder / 'approvals.log').read_text().splitlines()), 2)

    def test_damaged_latest_version_is_refused_not_replaced_by_an_older_one(self):
        self.store.approve(self.candidate(), 'Asha', CFG.settings_id)
        self.store.approve(self.candidate(), 'Asha', CFG.settings_id)
        png = self.store.folder / 'day_v002.png'
        png.write_bytes(png.read_bytes()[:-10] + b'0123456789')
        refs, problems = self.store.load(CFG)
        self.assertNotIn('day', refs)
        self.assertIn('SHA256', problems[0])
        out = TamperMonitor(CFG, refs, problems).update(noisy(BG), 0.)
        self.assertEqual(out['state'], 'UNCERTAIN')
        self.assertIn('refused', out['reason'])

    def test_checks_refuse_bad_candidates(self):
        with self.assertRaises(ValueError):
            self.store.approve(self.candidate(), '  ', CFG.settings_id)
        dark = (BG * .08).astype(np.uint8)
        with self.assertRaises(ValueError):
            self.store.approve(self.candidate(dark), 'Asha', CFG.settings_id)
        self.store.approve(self.candidate(dark, profile='night', allow_dark=True), 'Asha', CFG.settings_id)
        moving = build_candidate([noisy(shifted(BG, dx=8 * i)) for i in range(10)], CFG)
        self.assertFalse(moving['ok'])

    def test_monitor_never_writes_the_reference(self):
        """Survives power loss: loaded from disk, never re-learned or adapted, whatever the camera shows."""
        self.store.approve(self.candidate(), 'Asha', CFG.settings_id)
        digest = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.store.folder.iterdir()}
        before = digest()
        for cycle in range(3):                                   # three "power cycles"
            refs, _ = ReferenceStore(self.tmp.name, 'cam1').load(CFG)
            monitor = TamperMonitor(CFG, refs)
            for i in range(50):
                monitor.update(noisy(covered(BG)) if cycle == 1 else noisy(BG), i / 10)
        self.assertEqual(digest(), before)

    def test_restart_with_something_blocking_the_view_is_a_fault_not_normal(self):
        """The W4 ghost problem must not come back: start-up with a cover compares against the stored view."""
        self.store.approve(self.candidate(), 'Asha', CFG.settings_id)
        refs, _ = self.store.load(CFG)
        monitor = TamperMonitor(CFG, refs)
        outs = [monitor.update(noisy(covered(BG)), i / 10) for i in range(60)]
        self.assertEqual(outs[-1]['state'], 'LENS_COVERED')
        self.assertNotIn('NORMAL', {o['state'] for o in outs})


class StartupTests(unittest.TestCase):
    def test_start_up_confirms_the_stored_view_before_normal(self):
        monitor = TamperMonitor(CFG, {'day': reference()})
        outs = [monitor.update(None, i / 10) for i in range(5)]                  # no frame yet
        outs += [monitor.update(noisy(BG), .5 + i / 10) for i in range(150)]
        self.assertTrue(all(o['state'] == 'UNCERTAIN' for o in outs[:5]))
        self.assertIn('starting up', outs[0]['reason'])
        self.assertEqual(outs[5]['state'], 'RECOVERING')
        self.assertIn('start-up', outs[5]['reason'])
        self.assertAlmostEqual(first(outs, 'NORMAL') - .5, CFG['states']['recover_s'], delta=.15)

    def test_no_frame_at_all_becomes_stream_lost(self):
        monitor = TamperMonitor(CFG, {'day': reference()})
        outs = [monitor.update(None, i / 10) for i in range(40)]
        self.assertNotIn('NORMAL', {o['state'] for o in outs})
        self.assertEqual(outs[-1]['state'], 'STREAM_LOST')


class FakeCapture:
    def __init__(self, fail_after=None, hang_at=None, hang_s=3.):
        self.reads, self.fail_after, self.hang_at, self.hang_s = 0, fail_after, hang_at, hang_s
        self.released = False
        self.props = {}

    def isOpened(self):
        return True

    def read(self):
        self.reads += 1
        if self.hang_at is not None and self.reads == self.hang_at:
            time.sleep(self.hang_s)
        if self.fail_after is not None and self.reads > self.fail_after:
            return False, None
        time.sleep(.01)
        return True, np.full((48, 64, 3), self.reads % 255, np.uint8)

    def release(self):
        self.released = True

    def set(self, prop, value):
        self.props[prop] = value
        return prop != cv2.CAP_PROP_AUTOFOCUS          # this fake camera has no focus control

    def get(self, prop):
        return self.props.get(prop, -1)


def collect(camera, seconds):
    frames, previous, end = 0, 0, time.monotonic() + seconds
    while time.monotonic() < end:
        previous, frame = camera.next(previous, wait_s=.05)
        frames += frame is not None
    return frames


class StreamTests(unittest.TestCase):
    def test_reconnects_with_growing_waits(self):
        opened = []

        def opener():
            opened.append(time.monotonic())
            return FakeCapture(fail_after=5) if len(opened) < 3 else FakeCapture()
        camera = RobustCamera(0, opener=opener, retry_first_s=.1, retry_max_s=1.)
        try:
            self.assertGreater(collect(camera, 1.5), 10)
            self.assertGreaterEqual(camera.status()['reconnects'], 2)
        finally:
            camera.close()

    def test_failed_open_keeps_retrying(self):
        calls = []

        class Closed(FakeCapture):
            def isOpened(self):
                return False
        camera = RobustCamera(0, opener=lambda: calls.append(time.monotonic()) or
                              (Closed() if len(calls) < 5 else FakeCapture()), retry_first_s=.05, retry_max_s=.2)
        try:
            self.assertGreater(collect(camera, 1.5), 5)
            self.assertGreaterEqual(camera.status()['failures'], 4)
            gaps = np.diff(calls[:5])                       # consecutive failures: 0.05, 0.1, 0.2, 0.2 (capped)
            self.assertTrue(np.allclose(gaps, [.05, .1, .2, .2], atol=.04), gaps)
        finally:
            camera.close()

    def test_hung_read_is_abandoned_by_the_watchdog(self):
        captures = []

        def opener():
            captures.append(FakeCapture(hang_at=5 if not captures else None, hang_s=3.))
            return captures[-1]
        camera = RobustCamera(0, opener=opener, retry_first_s=.05, hung_read_s=.3)
        try:
            frames = collect(camera, 1.5)
            self.assertEqual(camera.status()['hung_reads'], 1)
            self.assertGreater(frames, 10)                         # frames continue from a fresh reader
            self.assertGreaterEqual(len(captures), 2)
        finally:
            camera.close()

    def test_next_returns_none_while_no_frames(self):
        class Closed(FakeCapture):
            def isOpened(self):
                return False
        camera = RobustCamera(0, opener=Closed, retry_first_s=.05)
        try:
            self.assertEqual(camera.next(0, wait_s=.1), (0, None))
        finally:
            camera.close()

    def test_lock_report_is_honest(self):
        report = lock_auto(FakeCapture(), dict(auto_exposure=True, auto_focus=True, auto_white_balance=False))
        self.assertTrue(report['auto_exposure']['accepted'])
        self.assertFalse(report['auto_focus']['accepted'])
        self.assertEqual(report['auto_white_balance'], dict(requested=False))


class ZoneHoldTests(unittest.TestCase):
    def test_zone_alarms_pause_while_week5_owns_the_view(self):
        cfg = zone_config()
        monitor = SceneMonitor(cfg, ReferenceDetector(learn_s=1.), motion=False)
        bg = cv2.resize(BG, (320, 240))
        box = bg.copy()
        box[100:230, 10:150] = 40
        outs = [monitor.update(bg, i / 10) for i in range(20)]
        outs += [monitor.update(box, 2 + i / 10) for i in range(150)]
        name = cfg.zones[0].name
        self.assertTrue(any(o['zones'][name]['active'] for o in outs))
        held = monitor.update(box, 20., hold='LENS_COVERED')
        self.assertEqual(held['state'], 'tamper_hold')
        self.assertFalse(held['zones'][name]['active'])
        self.assertTrue(held['events'])                            # the open zone alarm was closed, once


if __name__ == '__main__':
    unittest.main()
