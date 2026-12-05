"""Week 6 reporting: event log, evidence clips, heartbeat, outputs, HUD (src/reporting). Synthetic inputs only."""
import csv
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
from reporting import (COLUMNS, EventLog, EvidenceRecorder, Heartbeat, MemoryPort, Outputs, Reporting,
                       add_status_bar, check_heartbeat, hud_lines, read_clip, read_events, visibility_score)

VERSIONS = dict(software_version='abc123', model_version='flame-0123456789ab', settings_id='tamper_v1-xyz',
                reference_version='cam1-day_v001')


def frame(i, w=320, h=240):
    image = np.zeros((h, w, 3), np.uint8)
    image[:, :] = (i * 7) % 255
    image[10:30, 10 + i % 200:30 + i % 200] = 255
    return image


class Clock:
    def __init__(self):
        self.t = 0.

    def __call__(self):
        return self.t


class TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class EventLogTests(TempDir):
    def test_start_end_rows_with_versions_and_duration(self):
        log = EventLog(self.dir / 'events.csv', 'cam1', VERSIONS, session_id='s1')
        event = log.start('FIRE', 5., 'Week 2 flame alarm', '[1, 2, 3, 4]', 'NORMAL')
        log.end(event, 12.5)
        log.close(13.)
        rows, damaged, header = read_events(self.dir / 'events.csv')
        self.assertEqual(header, COLUMNS)
        self.assertEqual(damaged, 0)
        self.assertEqual([r['phase'] for r in rows], ['start', 'end'])
        end = rows[1]
        self.assertEqual((end['event_type'], end['duration_s'], end['box_or_zone'], end['fault_state_at_event']),
                         ('FIRE', '7.5', '[1, 2, 3, 4]', 'NORMAL'))
        self.assertEqual((end['software_version'], end['model_version'], end['settings_id'],
                          end['reference_version']), tuple(VERSIONS.values()))
        self.assertTrue(end['start_local'] and end['end_local'])

    def test_append_only_across_runs_with_unique_ids(self):
        for session in ('s1', 's2'):
            log = EventLog(self.dir / 'events.csv', 'cam1', VERSIONS, session_id=session)
            log.end(log.start('FAULT', 1., 'LENS_COVERED'), 2.)
            log.close(3.)
        rows, _, _ = read_events(self.dir / 'events.csv')
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({r['event_id'] for r in rows}), 2)
        self.assertEqual((self.dir / 'events.csv').read_text().count('event_id,phase'), 1)   # one header

    def test_power_cut_open_event_and_torn_row(self):
        log = EventLog(self.dir / 'events.csv', 'cam1', VERSIONS, session_id='s1')
        open_id = log.start('FIRE', 5., 'Week 2 flame alarm')
        log.end(log.start('FAULT', 1., 'FROZEN'), 3.)
        log.file.close()                                     # "power cut": no end row, then a half-written row
        with open(self.dir / 'events.csv', 'a', encoding='utf-8') as f:
            f.write('cam1-s1-00009,start,2026-12-05T10:')
        log2 = EventLog(self.dir / 'events.csv', 'cam1', VERSIONS, session_id='s2')
        self.assertEqual(log2.interrupted, [open_id])
        log2.end(log2.start('FIRE', 1., 'Week 2 flame alarm'), 2.)
        log2.close(3.)
        rows, damaged, _ = read_events(self.dir / 'events.csv')
        self.assertEqual(damaged, 1)                         # the torn row, never merged with the next one
        interrupted = [r for r in rows if r['phase'] == 'interrupted']
        self.assertEqual([r['event_id'] for r in interrupted], [open_id])
        self.assertEqual(rows[-1]['phase'], 'end')

    def test_close_ends_open_events(self):
        log = EventLog(self.dir / 'events.csv', 'cam1', VERSIONS)
        log.start('FAULT', 1., 'LENS_COVERED')
        log.close(9.)
        rows, _, _ = read_events(self.dir / 'events.csv')
        self.assertEqual(rows[-1]['phase'], 'end')
        self.assertIn('end of run', rows[-1]['reason'])

    def test_every_row_is_on_disk_immediately(self):
        log = EventLog(self.dir / 'events.csv', 'cam1', VERSIONS)
        log.start('FIRE', 1.)
        rows, _, _ = read_events(self.dir / 'events.csv')   # read while the log is still open
        self.assertEqual(len(rows), 1)
        log.close(2.)


class EvidenceTests(TempDir):
    def record(self, recorder, seconds, fps=10, triggers=()):
        names = []
        for i in range(int(seconds * fps)):
            t = i / fps
            recorder.add(frame(i), t, dict(i=i))
            for when, event in triggers:
                if abs(t - when) < 1e-9:
                    names.append(recorder.trigger(event, t, 'FIRE'))
        return names

    def test_clip_covers_pre_and_post(self):
        rec = EvidenceRecorder(self.dir, pre_s=5., post_s=5., min_free_mb=0)
        (name, note), = self.record(rec, 30, triggers=[(15., 'e1')])
        rec.close()
        self.assertEqual(note, 'new clip')
        summary = json.loads((self.dir / f'{name}.json').read_text())
        self.assertAlmostEqual(summary['first_s'], 10., delta=.11)
        self.assertAlmostEqual(summary['last_s'], 20., delta=.11)
        frames = read_clip(self.dir, name)
        self.assertEqual(len(frames), summary['frames'])
        self.assertEqual(frames[0][1].shape, (240, 320, 3))
        self.assertEqual(frames[0][2]['i'], 100)             # per-frame data kept with the frame

    def test_overlapping_triggers_share_one_clip(self):
        rec = EvidenceRecorder(self.dir, pre_s=5., post_s=5., min_free_mb=0)
        out = self.record(rec, 30, triggers=[(15., 'e1'), (18., 'e2')])
        rec.close()
        self.assertEqual(out[1], (out[0][0], 'added to the clip being recorded'))
        summary = json.loads((self.dir / f'{out[0][0]}.json').read_text())
        self.assertEqual([e['event_id'] for e in summary['events']], ['e1', 'e2'])
        self.assertAlmostEqual(summary['last_s'], 23., delta=.11)

    def test_clip_length_is_capped(self):
        rec = EvidenceRecorder(self.dir, pre_s=5., post_s=5., max_clip_s=8., min_free_mb=0)
        out = self.record(rec, 30, triggers=[(15., 'e1'), (19., 'e2')])
        rec.close()
        self.assertNotEqual(out[0][0], out[1][0])            # 19 s is past the 8 s cap (10..18): a new clip
        self.assertEqual(len(rec.clips_written), 2)

    def test_power_cut_leaves_complete_frames_readable(self):
        rec = EvidenceRecorder(self.dir, pre_s=2., post_s=50., min_free_mb=0)
        (name, _), = self.record(rec, 6, triggers=[(3., 'e1')])
        time.sleep(.5)                                        # let the writer catch up, then "cut the power"
        video = self.dir / f'{name}.mjpg'
        data = video.read_bytes()
        video.write_bytes(data[:len(data) - 500])            # last frame half written
        with open(self.dir / f'{name}.jsonl', 'a') as f:
            f.write('{"t": 9.9, "off')                        # last index line half written
        frames = read_clip(self.dir, name)
        self.assertGreater(len(frames), 30)
        self.assertFalse((self.dir / f'{name}.json').exists())   # never completed
        rec.close()

    def test_no_clip_when_the_disk_is_full(self):
        rec = EvidenceRecorder(self.dir, pre_s=1., post_s=1., min_free_mb=10 ** 12)
        rec.add(frame(0), 0.)
        name, note = rec.trigger('e1', 0.)
        rec.close()
        self.assertIsNone(name)
        self.assertIn('MB free', note)

    def test_stopping_while_recording_marks_the_clip_cut_short(self):
        rec = EvidenceRecorder(self.dir, pre_s=1., post_s=60., min_free_mb=0)
        (name, _), = self.record(rec, 3, triggers=[(2., 'e1')])
        rec.close()
        self.assertTrue(json.loads((self.dir / f'{name}.json').read_text())['cut_short'])

    def test_buffer_keeps_only_pre_s(self):
        rec = EvidenceRecorder(self.dir, pre_s=2., post_s=1., min_free_mb=0)
        self.record(rec, 10)
        self.assertLessEqual(rec.stats()['buffer_frames'], 21)
        rec.close()


class HeartbeatTests(TempDir):
    def test_one_line_per_interval(self):
        clock = Clock()
        beat = Heartbeat(self.dir / 'hb.jsonl', 10., 'cam1', VERSIONS, clock=clock)
        for i in range(350):                                  # 35 s at 10 fps
            clock.t = i / 10
            beat.frame(5.)
            beat.update(dict(tamper_state='NORMAL', dropped_frames=i // 10))
        beat.close()
        lines = [json.loads(x) for x in (self.dir / 'hb.jsonl').read_text().splitlines()]
        self.assertEqual(len(lines), 3)
        self.assertAlmostEqual(lines[1]['fps'], 10., delta=.2)
        self.assertEqual(lines[1]['dropped_frames'], 10)
        for key in ('uptime_s', 'cpu_percent', 'memory_mb', 'temperature_c', 'tamper_state', 'software_version'):
            self.assertIn(key, lines[0])

    def test_listener_check(self):
        path = self.dir / 'hb.jsonl'
        self.assertFalse(check_heartbeat(path)[0])            # missing
        beat = Heartbeat(path, 10., 'cam1', VERSIONS)
        beat.beat(dict(tamper_state='NORMAL', fire_alarm=False))
        beat.close()
        self.assertTrue(check_heartbeat(path, 30.)[0])
        self.assertFalse(check_heartbeat(path, 30., now=time.time() + 60)[0])   # stale
        with open(path, 'a') as f:
            f.write('{"time_lo')
        self.assertFalse(check_heartbeat(path, 30.)[0])        # damaged

    def test_visibility_score(self):
        self.assertIsNone(visibility_score(None))
        self.assertEqual(visibility_score(dict(state='FROZEN', measures={})), 0.)
        self.assertAlmostEqual(visibility_score(dict(state='NORMAL', measures=dict(sharpness_ratio=1.2,
                                                                                    covered_share=.25))), .75)


class OutputTests(unittest.TestCase):
    def test_fault_output_is_normally_energised(self):
        port = MemoryPort()
        outputs = Outputs(port)
        self.assertEqual(outputs.update(0., False, False), dict(fire=False, fault=True))
        outputs.update(1., False, False)                      # no change, nothing written
        self.assertEqual(outputs.update(2., True, True, 'LENS_COVERED'), dict(fire=True, fault=False))
        outputs.close(3.)
        self.assertEqual(port.changes[:2], [('fire', False, 0., 'fire alarm off'), ('fault', True, 0., 'healthy')])
        self.assertEqual(len(port.changes), 5)                # fire on, fault dropped, fire off at stop
        self.assertEqual(outputs.state, dict(fire=False, fault=False))   # stopped system reads as a fault


def week2(alarm, warning=None, box=(100, 100, 140, 160)):
    tracks = [dict(id=0, box=box, score=.8, last_seen=0., confirmed=True, hit_ratio=.6)] if alarm or warning else []
    return dict(alarm=alarm, warning=bool(alarm or warning), flag=alarm, tracks=tracks, assigned=[])


def tamper(state, fault=None):
    return dict(state=state, reason=state.lower(), degraded=state != 'NORMAL',
                fault=state in ('LENS_COVERED', 'FROZEN') if fault is None else fault, faults=[],
                measures=dict(reference_version='cam1-day_v001', sharpness_ratio=1., covered_share=0.))


def zones(active=False, hidden=False):
    fires = [dict(id=0, state='compromised', box=(100, 100, 140, 160), cover=.6, last_seen=0.)] if hidden else []
    return dict(zones=dict(door=dict(active=active, blocked_pct=0., persistent_pct=0.)),
                visibility=dict(visibility_compromised=hidden, fires=fires))


class ReportingTests(TempDir):
    def scenario(self, reporting, clock=None):
        """10 fps: fire 5-15 s; lens covered 8-12 s (UNCERTAIN 7-8, RECOVERING 12-14); zone 20-25; hidden 22-24;
        camera gives no frame 26-27."""
        for i in range(300):
            t = i / 10
            if clock:
                clock.t = t
            state = ('UNCERTAIN' if 7 <= t < 8 else 'LENS_COVERED' if 8 <= t < 12 else
                     'RECOVERING' if 12 <= t < 14 else 'NORMAL')
            image = None if 26 <= t < 27 else frame(i)
            reporting.step(t, image, week2(5 <= t < 15), tamper(state), zones(20 <= t < 25, 22 <= t < 24),
                           detections=np.array([[100, 100, 140, 160, .8]]) if 5 <= t < 15 else np.zeros((0, 5)),
                           processing_ms=20.)
        reporting.close(30., tamper('NORMAL'))

    def test_events_evidence_outputs_and_heartbeat(self):
        port, clock = MemoryPort(), Clock()
        reporting = Reporting(self.dir, 'cam1', VERSIONS, pre_s=2., post_s=3., heartbeat_s=5., port=port,
                              min_free_mb=0, clock=clock)
        self.scenario(reporting, clock)
        rows, damaged, _ = read_events(self.dir / 'events.csv')
        self.assertEqual(damaged, 0)
        ends = {(r['event_type'], r['reason']): r for r in rows if r['phase'] == 'end'}
        fire = ends[('FIRE', 'Week 2 flame alarm')]
        self.assertEqual((fire['start_s'], fire['end_s'], fire['fault_state_at_event']), ('5.0', '15.0', 'NORMAL'))
        self.assertEqual(json.loads(fire['box_or_zone']), [100, 100, 140, 160])
        fault = ends[('FAULT', 'LENS_COVERED')]
        self.assertEqual((fault['start_s'], fault['end_s']), ('8.0', '12.0'))
        self.assertTrue(fire['evidence_clip'] and fault['evidence_clip'])
        self.assertEqual(fault['evidence_clip'], fire['evidence_clip'])    # the cover came during the fire's clip
        self.assertIn(('UNCERTAIN', 'uncertain'), ends)
        self.assertIn(('RECOVERING', 'recovering'), ends)
        self.assertEqual(ends[('ZONE_OBSTRUCTED', 'zone persistently blocked')]['box_or_zone'], 'door')
        self.assertIn('FIRE_HIDDEN', {r['event_type'] for r in rows})
        self.assertEqual([r['reason'] for r in rows if r['event_type'] == 'SYSTEM'], ['started', 'stopped'])
        clips = sorted(p.name for p in (self.dir / 'evidence').glob('*.json'))
        self.assertEqual(len(clips), 2)                                     # fire+fault, zone+hidden
        self.assertEqual([(c[0], c[1]) for c in port.changes[:4]],
                         [('fire', False), ('fault', True), ('fire', True), ('fault', False)])
        lines = (self.dir / 'heartbeat.jsonl').read_text().splitlines()
        self.assertGreaterEqual(len(lines), 6)
        self.assertTrue(json.loads(lines[-1])['stopping'])

    def test_restart_after_a_crash_is_logged(self):
        first = Reporting(self.dir, 'cam1', VERSIONS, heartbeat_s=5., port=MemoryPort(), evidence=False)
        first.step(1., frame(1), week2(True), tamper('NORMAL'))
        first.log.file.close()                                              # crash: no close(); the OS
        first.heartbeat.file.close()                                        # releases the files
        first.evidence = None
        second = Reporting(self.dir, 'cam1', VERSIONS, heartbeat_s=5., port=MemoryPort(), evidence=False)
        second.close(1.)
        rows, _, _ = read_events(self.dir / 'events.csv')
        self.assertIn('interrupted', [r['phase'] for r in rows])
        self.assertIn('previous run ended without closing 1 event', rows[[r['phase'] for r in rows].index(
            'interrupted') + 1]['reason'])

    def test_long_uncertain_is_a_fault_event(self):
        reporting = Reporting(self.dir, 'cam1', VERSIONS, port=MemoryPort(), evidence=False)
        for i in range(10):
            reporting.step(i, frame(i), week2(False), tamper('UNCERTAIN', fault=i >= 5))
        reporting.close(10.)
        rows, _, _ = read_events(self.dir / 'events.csv')
        self.assertTrue(any(r['event_type'] == 'FAULT' and r['reason'].startswith('UNCERTAIN too long')
                            for r in rows))


class HudTests(unittest.TestCase):
    def test_status_bar_is_added_below_the_picture(self):
        info = dict(t=75., fire_since=3., fire_since_local='10:00:03', tamper_state='LENS_COVERED',
                    tamper_reason='the lens is covered', degraded=True, fault=True,
                    outputs=dict(fire=True, fault=False), zones=['door'], recording='cam1-x-00001',
                    versions=VERSIONS)
        lines = hud_lines(info)
        self.assertTrue(lines[0][0].startswith('FIRE ALARM  01:12'))
        self.assertIn('FIRE DETECTION DEGRADED', lines[1][0])
        self.assertIn('FAULT DROPPED', lines[2][0])
        view = add_status_bar(frame(0), lines)
        rows = (view.shape[0] - 240 - 10) / 20
        self.assertTrue(rows == int(rows) and rows >= len(lines))          # one row per line, more when wrapped
        self.assertTrue((view[:240] == frame(0)).all())                    # the picture itself is untouched

    def test_long_lines_wrap_inside_the_width(self):
        import cv2
        from reporting.hud import wrap
        text = ' | '.join(f'field{i} value{i}' for i in range(20))
        pieces = wrap(text, 300, .48)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(cv2.getTextSize(p, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0] <= 300 for p in pieces))
        self.assertEqual(' | '.join(pieces), text)

    def test_fault_banner_never_covers_the_middle_of_the_picture(self):
        sys.path.insert(0, str(ROOT / 'src'))
        from tamper.overlay import draw_banner
        image = frame(3, 640, 480)
        out = dict(state='LENS_COVERED', fault=True)
        view = draw_banner(image, out)
        self.assertTrue((view[60:420, 10:630] == image[60:420, 10:630]).all())
        self.assertFalse((view[:40] == image[:40]).all())          # the banner is along the top edge
        self.assertTrue((draw_banner(image, dict(state='NORMAL', fault=False)) == image).all())


if __name__ == '__main__':
    unittest.main()
