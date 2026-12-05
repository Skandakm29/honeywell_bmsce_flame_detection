"""Listener side of the Week 6 heartbeat: a missing or stale heartbeat is itself a fault.

Exit code 0 = ok, 1 = fault (no file, damaged last line, or the newest line older than --max-age-s).
Run it from a scheduler or another machine that can read the folder; --watch repeats every N seconds.

  python scripts/check_heartbeat.py results/events/cam1/heartbeat.jsonl --max-age-s 30
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reporting import check_heartbeat  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path)
    parser.add_argument('--max-age-s', type=float, default=30., help='default 3 x the 10 s heartbeat interval')
    parser.add_argument('--watch', type=float, help='check again every this many seconds (Ctrl+C stops)')
    args = parser.parse_args()
    while True:
        ok, message = check_heartbeat(args.path, args.max_age_s)
        print(time.strftime('%H:%M:%S'), message, flush=True)
        if not args.watch:
            sys.exit(0 if ok else 1)
        time.sleep(args.watch)


if __name__ == '__main__':
    main()
