"""Tamper columns for frames.csv and the tamper_events.csv rows, shared by scripts/tamper_monitor.py and live_flame.py.

tamper_events.csv has one row when a non-NORMAL spell STARTS (end empty) and one when it ENDS, each flushed at once,
so a crash or power cut never loses the start of a fault.
"""
import csv
import json
import os

FRAME_COLUMNS = ['tamper_state', 'tamper_reason', 'tamper_degraded', 'tamper_fault', 'tamper_faults',
                 'tamper_pending', 'tamper_notes', 'tamper_ms', 'tamper_reference', 'tamper_mean_grey',
                 'tamper_saturated_share', 'tamper_frame_diff', 'tamper_identical', 'tamper_noise_check',
                 'tamper_source_clock_checked', 'tamper_covered_share',
                 'tamper_judgeable_share', 'tamper_sharpness_ratio', 'tamper_shift_deg', 'tamper_angle_deg',
                 'tamper_scale', 'stream_connected', 'stream_last_frame_age_s', 'stream_reconnects', 'stream_hung_reads',
                 'stream_dropped_frames']
EVENT_COLUMNS = ['phase', 'state', 'start_s', 'end_s', 'duration_s', 'faults', 'reason', 'reference_version',
                 'settings_id']


def frame_row(out, milliseconds, stream=None):
    m, s = out['measures'], stream or {}
    value = lambda v: '' if v is None else v
    return [out['state'], out['reason'], int(out['degraded']), int(out['fault']), '|'.join(out['faults']),
            '|'.join(out['pending']), ' | '.join(out['notes']), round(milliseconds, 3),
            value(m.get('reference_version')), *[value(m.get(k)) for k in (
                'mean_grey', 'saturated_share', 'frame_diff')],
            *['' if k not in m else int(m[k]) for k in ('identical', 'noise_check', 'source_clock_checked')],
            *[value(m.get(k)) for k in ('covered_share', 'judgeable_share', 'sharpness_ratio', 'shift_deg',
                                         'angle_deg', 'scale')],
            '' if 'connected' not in s else int(s['connected']),
            '' if s.get('last_frame_age_s') is None else round(s['last_frame_age_s'], 3),
            value(s.get('reconnects')), value(s.get('hung_reads')), value(s.get('dropped_frames'))]


class TamperEventLog:
    def __init__(self, path, settings_id):
        self.settings_id = settings_id
        new = not path.exists()
        self.file = path.open('a', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        if new:
            self._write(EVENT_COLUMNS)

    def _write(self, row):
        self.writer.writerow(row)
        self.file.flush()
        os.fsync(self.file.fileno())

    def write(self, out):
        """Log the spells that ended and started in this monitor output."""
        self.finish(out['events'])
        if out['started']:
            e = out['started']
            self._write(['start', e['state'], round(e['start_s'], 3), '', '', '|'.join(e['faults']), e['reason'],
                         e['reference_version'] or '', self.settings_id])

    def finish(self, events):
        for e in events:
            self._write(['end', e['state'], round(e['start_s'], 3), round(e['end_s'], 3), e['duration_s'],
                         '|'.join(e['faults']), e['reason'], e['reference_version'] or '', self.settings_id])

    def close(self):
        self.file.close()


def session_info(config, references, problems):
    return dict(settings=config.summary(),
                references={p: dict(version=r.version, operator=r.meta.get('operator'),
                                    approved=r.meta.get('approved_local'), noise_baseline=r.noise_baseline,
                                    image_sha256=r.meta.get('image_sha256'))
                            for p, r in references.items()},
                reference_problems=list(problems))


def dumps(value):
    return json.dumps(value, default=str)
