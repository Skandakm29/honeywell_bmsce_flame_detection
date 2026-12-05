"""Score the Week 5 tamper monitor on recorded clips with noted tamper times (detection, delay, recovery, false faults).

Each clip runs ONCE headless:
  - settings.model given -> scripts/live_flame.py --tamper (flame detection on: needed for the fire rule / fire tests)
  - otherwise            -> scripts/tamper_monitor.py (camera checks only, no model)
Reference per clip: "reference_from": [start_s, end_s] builds an UNAPPROVED in-memory reference from that part of the
clip (tamper_monitor.py only; scoring convenience, logged as such), or settings.camera_id + settings.reference_dir
use an approved one (also needed with a model).

Manifest (example configs/tamper_eval_example.json; paths relative to the manifest):
  settings: config (default configs/tamper/tamper_v1.json), model, arch, camera_id, reference_dir, recover_limit_s
  clips[]: video, scenario, reference_from, tamper: [{"start": s, "end": s, "states": ["LENS_COVERED", ...]}]
tamper: [] = verified no tampering (anything raised is a false fault); null = not labelled (counts only).
"states" lists the acceptable fault states for that interval (omit: any fault state counts).

Per interval: detected (a fault in an accepted state between start and end), time to detect (first such frame -
start), right state, time to recover (first NORMAL after end - end; null if never within the clip).
Per clip: fault spells (consecutive frames with tamper_fault = 1), false fault spells = spells that do not overlap any
interval (end extended by recover_limit_s, default 30 s), monitored hours, degraded share outside the intervals.
Totals: detection rate, median/max delay and recovery, false faults per day = false spells / monitored hours x 24
(only meaningful for long runs; say how long). Thresholds must not be tuned and reported on the same clips.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def spells(times, flags):
    """[(start, end)] of consecutive True flags."""
    out, start = [], None
    for t, f in zip(times, flags):
        if f and start is None:
            start = t
        if not f and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, times[-1]))
    return out


def score(rows, time_column, intervals, recover_limit):
    times = [float(r[time_column]) for r in rows]
    fault = [r['tamper_fault'] == '1' for r in rows]
    states = [r['tamper_state'] for r in rows]
    runs = spells(times, fault)
    result = dict(frames=len(rows), monitored_s=round(times[-1] - times[0], 3), fault_spells=len(runs),
                  fault_spell_list=[[round(a, 2), round(b, 2)] for a, b in runs])
    if intervals is None:
        return result | dict(ground_truth='not labelled')
    covered = lambda a, b: any(a <= i['end'] + recover_limit and b >= i['start'] for i in intervals)
    result['false_fault_spells'] = sum(not covered(a, b) for a, b in runs)
    outside = [r['tamper_degraded'] == '1' for r, t in zip(rows, times)
               if not any(i['start'] <= t <= i['end'] + recover_limit for i in intervals)]
    result['degraded_share_outside'] = round(sum(outside) / len(outside), 4) if outside else None
    result['intervals'] = []
    for i in intervals:
        accepted = set(i.get('states') or [])
        hits = [(t, s) for t, f, s in zip(times, fault, states) if f and i['start'] <= t <= i['end']]
        right = [(t, s) for t, s in hits if not accepted or s in accepted]
        recovered = next((t for t, s in zip(times, states) if t >= i['end'] and s == 'NORMAL'), None)
        result['intervals'].append(dict(
            start=i['start'], end=i['end'], expected=sorted(accepted) or 'any fault', detected=bool(right),
            delay_s=round(right[0][0] - i['start'], 3) if right else None,
            states_seen=sorted({s for _, s in hits}),
            recover_s=None if recovered is None else round(recovered - i['end'], 3)))
    return result


def run_clip(video, clip, settings, base, output):
    config = settings.get('config') or str(ROOT / 'configs/tamper/tamper_v1.json')
    resolve = lambda p: Path(p).expanduser() if Path(p).expanduser().is_absolute() else base / p
    reference = []
    if clip.get('reference_from'):
        if settings.get('model'):
            raise SystemExit(f'{video}: reference_from works without a model only; approve a reference instead')
        reference = ['--reference-from-video', *map(str, clip['reference_from'])]
    elif settings.get('camera_id'):
        reference = ['--camera-id', settings['camera_id'], '--reference-dir',
                     str(resolve(settings.get('reference_dir', ROOT / 'references')))]
    if settings.get('model'):
        command = [sys.executable, str(ROOT / 'scripts/live_flame.py'), '--headless', '--source', str(video),
                   '--model', str(resolve(settings['model'])), '--arch', settings.get('arch', 'yolov9'),
                   '--tamper', str(resolve(config)), '--output', str(output), *reference]
        time_column = 'video_seconds'
    else:
        command = [sys.executable, str(ROOT / 'scripts/tamper_monitor.py'), '--headless', '--source', str(video),
                   '--config', str(resolve(config)), '--output', str(output), *reference]
        time_column = 't_s'
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    rows = list(csv.DictReader((output / 'frames.csv').open(encoding='utf-8')))
    rows = [r for r in rows if r.get(time_column) not in ('', None)]
    if not rows:
        raise SystemExit(f'{video}: no frames processed')
    return rows, time_column


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Default: results/tamper_eval/<timestamp>')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    base, settings = args.manifest.resolve().parent, manifest.get('settings', {})
    recover_limit = float(settings.get('recover_limit_s', 30.))
    output = args.output or ROOT / 'results/tamper_eval' / datetime.now().strftime('%Y%m%d_%H%M%S')
    if output.exists():
        parser.error(f'{output} exists; choose a new output folder')
    report = dict(manifest=str(args.manifest.resolve()), settings=settings,
                  definitions=__doc__.split('Per interval:')[1].strip(), clips=[])
    for index, clip in enumerate(manifest['clips']):
        video = Path(clip['video']).expanduser()
        video = video if video.is_absolute() else base / video
        print('running', video.name, flush=True)
        rows, time_column = run_clip(video, clip, settings, base, output / f'{index:02d}_{video.stem}')
        report['clips'].append(dict(video=str(video), scenario=clip.get('scenario', ''),
                                    result=score(rows, time_column, clip.get('tamper'), recover_limit)))
    labelled = [c['result'] for c in report['clips'] if 'false_fault_spells' in c['result']]
    intervals = [i for r in labelled for i in r['intervals']]
    hours = sum(r['monitored_s'] for r in labelled) / 3600
    false = sum(r['false_fault_spells'] for r in labelled)
    stat = lambda values: None if not values else dict(median=round(statistics.median(values), 3),
                                                       max=round(max(values), 3), n=len(values))
    report['totals'] = dict(
        labelled_clips=len(labelled), intervals=len(intervals),
        detected=sum(i['detected'] for i in intervals),
        detection_rate=round(sum(i['detected'] for i in intervals) / len(intervals), 4) if intervals else None,
        delay_s=stat([i['delay_s'] for i in intervals if i['delay_s'] is not None]),
        recover_s=stat([i['recover_s'] for i in intervals if i['recover_s'] is not None]),
        not_recovered_in_clip=sum(i['recover_s'] is None for i in intervals),
        monitored_hours=round(hours, 4), false_fault_spells=false,
        false_faults_per_day=round(false / hours * 24, 2) if hours else None,
        note='false faults per day is only meaningful from long no-tamper runs; report the hours with it')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    fmt = lambda v: 'n/a' if v is None else str(v)
    lines = ['# Week 5 tamper: clip results', '', f"Settings: {settings.get('config', 'configs/tamper/tamper_v1.json')}"
             f" | model: {settings.get('model', 'none (camera checks only)')}", '',
             'Counts on these clips only. Generated video is a pipeline check, not evidence.', '',
             '| Clip | Scenario | s | Fault spells | False | Intervals detected | Delay s | States | Recover s |',
             '|---|---|---:|---:|---:|---|---|---|---|']
    for c in report['clips']:
        r = c['result']
        iv = r.get('intervals', [])
        lines.append(f"| {Path(c['video']).name} | {c['scenario']} | {r['monitored_s']} | {r['fault_spells']} | "
                     f"{fmt(r.get('false_fault_spells'))} | {sum(i['detected'] for i in iv)}/{len(iv)} | "
                     f"{[i['delay_s'] for i in iv]} | {[i['states_seen'] for i in iv]} | {[i['recover_s'] for i in iv]} |")
    t = report['totals']
    lines += ['', f"**Totals:** detected {t['detected']}/{t['intervals']} | delay {t['delay_s']} | recovery "
              f"{t['recover_s']} | false fault spells {t['false_fault_spells']} in {t['monitored_hours']} h "
              f"({fmt(t['false_faults_per_day'])} per day; {t['note']})"]
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(output / 'report.md')


if __name__ == '__main__':
    main()
