"""Week 5 camera tamper / health monitor on its own: no flame model, no ONNX (src/tamper).

For real-camera tests, long no-tamper runs and scoring recorded clips. live_flame.py --tamper runs the same monitor
together with flame detection (needed for the fire rule and the 'flame during a fault' tests).

Live camera: the approved reference of --camera-id is loaded from --reference-dir (scripts/approve_reference.py).
Nothing is learned at start-up. Auto exposure / focus / white balance are locked as at approval. A lost camera never
ends the run: frames stop, STREAM_LOST is reported, the camera is reopened with growing waits.

Keys: Q/Esc quit | S screenshot | K operator OK after a fault (only with states.recover_needs_operator)
      1-9 write a test-case marker into frames.csv (see MARKERS)
Video file: --reference-from-video START END builds an UNAPPROVED in-memory reference from that part of the clip
(evaluation only; its version is logged as 'evaluation-unapproved'), or use an approved one with --camera-id.

Logs (new folder, never overwritten): frames.csv, tamper_events.csv (start/end rows, flushed), session.json.
"""
import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from obstruction.overlay import draw_lines  # noqa: E402
from tamper import (DEFAULT_CONFIG, ReferenceStore, RobustCamera, TamperMonitor, build_candidate,  # noqa: E402
                    in_memory_reference, load_config)
from tamper.logs import FRAME_COLUMNS, TamperEventLog, frame_row, session_info  # noqa: E402
from tamper.overlay import draw_banner, tamper_lines  # noqa: E402

MARKERS = {ord(str(i + 1)): name for i, name in enumerate([
    'clear', 'lens_covered', 'defocus_smear', 'torch_glare', 'lights_off', 'camera_moved', 'camera_back',
    'vibration', 'fire'])}


def video_reference(path, start, end, cfg):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok or capture.get(cv2.CAP_PROP_POS_MSEC) > end * 1000:
            break
        frames.append(frame)
    capture.release()
    candidate = build_candidate(frames, cfg)
    if not candidate['ok']:
        raise SystemExit(f'reference from {start}-{end} s refused: '
                         f'{[c["message"] for c in candidate["checks"] if c["required"] and not c["ok"]]}')
    return {'day': in_memory_reference(candidate, cfg)}, []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default='0', help='camera index / stream URL, or a video file')
    parser.add_argument('--camera-id', default='cam1')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'references')
    parser.add_argument('--reference-from-video', type=float, nargs=2, metavar=('START_S', 'END_S'),
                        help='video only: unapproved in-memory reference from this part of the clip (evaluation)')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--backend', choices=['auto', 'dshow', 'msmf'], default='auto')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--duration', type=float, help='stop after this many seconds (long runs)')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--events', action='store_true',
                        help='Week 6: event log, evidence clips, heartbeat, outputs and HUD in --event-dir')
    parser.add_argument('--event-dir', type=Path, help='Default results/events/<camera-id>')
    parser.add_argument('--heartbeat-s', type=float, default=10.)
    parser.add_argument('--no-evidence', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    source = int(args.source) if args.source.isdecimal() else args.source
    is_video = isinstance(source, str) and Path(source).is_file()
    if args.reference_from_video and not is_video:
        parser.error('--reference-from-video needs a video file')
    if args.headless and not is_video and not args.duration:
        parser.error('a headless live run needs --duration')
    if args.reference_from_video:
        references, problems = video_reference(source, *args.reference_from_video, cfg)
    else:
        references, problems = ReferenceStore(args.reference_dir, args.camera_id).load(cfg)
    monitor = TamperMonitor(cfg, references, problems)
    output = args.output or ROOT / 'results/tamper_live' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'frames.csv').exists():
        parser.error(f'{output} already has frames.csv; choose a new folder')
    session = dict(source=str(source), source_kind='video' if is_video else 'camera', camera_id=args.camera_id,
                   started_local=datetime.now().isoformat(timespec='seconds'), platform=platform.platform(),
                   opencv=cv2.__version__, status='running', **session_info(cfg, references, problems))
    write_session = lambda: (output / 'session.json').write_text(json.dumps(session, indent=1, default=str),
                                                                 encoding='utf-8')
    if is_video:
        capture = cv2.VideoCapture(str(source))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.
        session['source_fps'] = fps
        camera = None
    else:
        backend = {'auto': cv2.CAP_ANY, 'dshow': cv2.CAP_DSHOW, 'msmf': cv2.CAP_MSMF}[args.backend]
        camera = RobustCamera(source, backend, args.width, args.height, lock=cfg['camera_lock'],
                              retry_first_s=cfg['stream']['retry_first_s'], retry_max_s=cfg['stream']['retry_max_s'],
                              hung_read_s=cfg['stream']['hung_read_s'])
    write_session()
    events = TamperEventLog(output / 'tamper_events.csv', cfg.settings_id)
    reporting = None
    if args.events:
        from reporting import Reporting, add_status_bar, hud_lines, software_version
        versions = dict(software_version=software_version(), model_version='none (camera checks only)',
                        settings_id=cfg.settings_id, reference_version=None)
        reporting = Reporting(args.event_dir or ROOT / 'results/events' / args.camera_id, args.camera_id, versions,
                              heartbeat_s=args.heartbeat_s, evidence=not args.no_evidence)
        session['events'] = dict(folder=str(reporting.folder.resolve()), session_id=reporting.log.session_id,
                                 **reporting.settings)
    window = 'Week 5 camera tamper monitor - Q quits'
    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    clock, sequence, index, t, marker, last_view = time.monotonic(), 0, 0, 0., '', None
    print(f'settings {cfg.settings_id} | references {list(references) or "NONE"} | logs {output}')
    try:
        with (output / 'frames.csv').open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['time_local', 't_s', 'camera_sequence', 'marker'] + FRAME_COLUMNS)
            while True:
                if is_video:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    t, index = index / fps, index + 1
                    stream = None
                else:
                    sequence, frame = camera.next(sequence, wait_s=.5)
                    t = time.monotonic() - clock
                    stream = camera.status()
                    if session.get('camera_lock') is None and camera.lock_report:
                        session['camera_lock'] = camera.lock_report
                        write_session()
                if args.duration and t >= args.duration:
                    break
                started = time.perf_counter()
                out = monitor.update(frame, t, source_time=None if is_video else camera.source_ms)
                ms = (time.perf_counter() - started) * 1000
                events.write(out)
                if reporting:
                    reporting.step(t, frame, None, out, None, stream, processing_ms=ms)
                writer.writerow([datetime.now().isoformat(), round(t, 3), sequence if not is_video else index, marker]
                                + frame_row(out, ms, stream))
                file.flush()
                marker = ''
                if args.headless:
                    continue
                if frame is not None:
                    last_view = frame
                view = (last_view.copy() if last_view is not None      # no frame yet: black screen + status
                        else np.zeros((args.height, args.width, 3), np.uint8))
                view = draw_banner(view, out)
                if reporting:                        # details in the status bar below the picture
                    view = add_status_bar(view, hud_lines(reporting.hud_info(out)) + tamper_lines(out, stream, versions=False)[-1:])
                else:
                    view = draw_lines(view, tamper_lines(out, stream), 0)
                cv2.imshow(window, view)
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'), 27):
                    break
                if key == ord('k'):
                    monitor.acknowledge()
                    if reporting:
                        reporting.operator(t, 'camera fault acknowledged (K)')
                if key in MARKERS:
                    marker = MARKERS[key]
                    print(f'{t:.1f} s marker {marker}')
                if key == ord('s'):
                    cv2.imwrite(str(output / f'capture_{index or sequence}.jpg'), view)
        events.finish(monitor.close(t))
        session.update(status='finished', ended_local=datetime.now().isoformat(timespec='seconds'), duration_s=t)
    except Exception as error:
        session.update(status='error', error=repr(error))
        raise
    finally:
        events.close()
        if reporting:
            reporting.close(t, locals().get('out'))
        write_session()
        if camera:
            session['stream'] = camera.status()
            camera.close()
            write_session()
        cv2.destroyAllWindows()
    print(f'Session saved: {output}')


if __name__ == '__main__':
    main()
