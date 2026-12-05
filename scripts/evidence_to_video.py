"""Convert a Week 6 evidence clip (<clip>.mjpg + <clip>.jsonl) to an MP4 for review, optionally with the logged
boxes and states drawn on it. Also works on a clip that was cut off by a power cut (complete frames only).

  python scripts/evidence_to_video.py results/events/cam1/evidence/<clip>.mjpg [--draw] [--output out.mp4]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reporting import read_clip  # noqa: E402


def draw(frame, t, data, start):
    view = frame.copy()
    scale = view.shape[1] / data.get('frame_width', view.shape[1])
    for x1, y1, x2, y2, score in data.get('boxes', []):
        cv2.rectangle(view, (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale)), (0, 0, 255), 2)
        cv2.putText(view, f'flame {score:.2f}', (int(x1 * scale), max(18, int(y1 * scale) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
    text = (f't {t:.2f} s ({t - start:+.1f}) | fire alarm {data.get("fire_alarm")} | camera '
            f'{data.get("tamper_state")} | zones {data.get("zones_obstructed") or "-"}')
    cv2.putText(view, text, (8, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(view, text, (8, view.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('clip', type=Path, help='<clip>.mjpg (its .jsonl must be next to it)')
    parser.add_argument('--output', type=Path, help='default: <clip>.mp4 next to it')
    parser.add_argument('--draw', action='store_true', help='draw the logged boxes and states')
    args = parser.parse_args()
    frames = read_clip(args.clip.parent, args.clip.stem)
    if not frames:
        raise SystemExit('no readable frames')
    times = [t for t, _, _ in frames]
    fps = 1 / statistics.median([b - a for a, b in zip(times, times[1:])]) if len(times) > 1 else 10.
    summary = args.clip.with_suffix('.json')
    trigger = json.loads(summary.read_text())['events'][0]['t'] if summary.exists() else times[0]
    output = args.output or args.clip.with_suffix('.mp4')
    h, w = frames[0][1].shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for t, frame, data in frames:
        writer.write(draw(frame, t, data, trigger) if args.draw else frame)
    writer.release()
    print(f'{output}: {len(frames)} frames, {fps:.1f} fps, {times[0]:.2f}-{times[-1]:.2f} s '
          f'(event at {trigger:.2f} s){"" if summary.exists() else " - clip was not completed (cut off)"}')


if __name__ == '__main__':
    main()
