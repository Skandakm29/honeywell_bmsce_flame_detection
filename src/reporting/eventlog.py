"""Append-only event log (Week 6): one CSV per camera, kept across sessions and power cuts.

Rules:
- Rows are only ever appended. Each row is flushed and fsynced before the call returns, so a power cut loses at
  most the row being written.
- An event writes a 'start' row when it begins and an 'end' row when it ends (with duration), so an event that is
  still open when the power goes is not lost.
- On opening, a last line cut off by a power cut is closed with a newline (the damaged row stays, marked by
  readers as damaged; the next row is never merged into it), and every event that has a start but no end gets an
  'interrupted' row: the previous run stopped without ending it (power loss or crash).
- One instant row for things that have no duration: SYSTEM start/stop, REFERENCE_APPROVED, OPERATOR_ACK.

Event types: FIRE (Week 2 alarm), FAULT (reason = the camera fault state, e.g. LENS_COVERED), UNCERTAIN, RECOVERING,
ZONE_OBSTRUCTED (box_or_zone = zone name), FIRE_HIDDEN (previously detected fire, area now covered), SYSTEM,
REFERENCE_APPROVED, OPERATOR_ACK.
"""
import csv
import io
import os
from datetime import datetime
from pathlib import Path

COLUMNS = ['event_id', 'phase', 'time_local', 'camera_id', 'event_type', 'reason', 'start_local', 'end_local',
           'start_s', 'end_s', 'duration_s', 'box_or_zone', 'fault_state_at_event', 'software_version',
           'model_version', 'settings_id', 'reference_version', 'operator', 'evidence_clip', 'session_id']


def now_local():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def read_events(path):
    """All complete rows of an event log (a row cut off by a power cut is skipped and counted)."""
    rows, damaged = [], 0
    text = Path(path).read_text(encoding='utf-8') if Path(path).exists() else ''
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    for row in reader:
        if len(row) != len(COLUMNS):
            damaged += 1
            continue
        rows.append(dict(zip(COLUMNS, row)))
    return rows, damaged, header


class EventLog:
    def __init__(self, path, camera_id, versions, session_id=None, close_interrupted=True):
        """versions: dict(software_version, model_version, settings_id, reference_version) written with every row.
        close_interrupted: False for a writer that runs next to a live monitor (scripts/approve_reference.py), so it
        never marks the monitor's open events as interrupted."""
        self.path, self.camera_id = Path(path), camera_id
        self.versions = dict(versions)
        self.session_id = session_id or datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._count, self.open = 0, {}
        existing = self.path.exists() and self.path.stat().st_size > 0
        if existing:
            with open(self.path, 'rb+') as f:            # close a line cut off by a power cut
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b'\n':
                    f.write(b'\n')
                    f.flush()
                    os.fsync(f.fileno())
        self.file = open(self.path, 'a', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        if not existing:
            self._write(COLUMNS)
        self.interrupted = self._close_interrupted() if existing and close_interrupted else []

    def _write(self, row):
        self.writer.writerow(row)
        self.file.flush()
        os.fsync(self.file.fileno())

    def _close_interrupted(self):
        rows, _, _ = read_events(self.path)
        started = {}
        for r in rows:
            if r['phase'] == 'start':
                started[r['event_id']] = r
            elif r['phase'] in ('end', 'interrupted'):
                started.pop(r['event_id'], None)
        for r in started.values():
            self._write([r['event_id'], 'interrupted', now_local(), r['camera_id'], r['event_type'],
                         'previous run stopped without ending this event (power loss or crash)', r['start_local'],
                         '', r['start_s'], '', '', r['box_or_zone'], r['fault_state_at_event'],
                         r['software_version'], r['model_version'], r['settings_id'], r['reference_version'],
                         r['operator'], r['evidence_clip'], r['session_id']])
        return list(started)

    def _row(self, event_id, phase, event_type, reason, start_local, end_local, start_s, end_s, box_or_zone,
             fault_state, operator, clip, versions):
        v = dict(self.versions, **(versions or {}))
        r = lambda x: '' if x is None else round(x, 3) if isinstance(x, float) else x
        duration = '' if start_s is None or end_s is None else round(end_s - start_s, 3)
        self._write([event_id, phase, now_local(), self.camera_id, event_type, reason or '', start_local or '',
                     end_local or '', r(start_s), r(end_s), duration, box_or_zone or '', fault_state or '',
                     v.get('software_version') or '', v.get('model_version') or '', v.get('settings_id') or '',
                     v.get('reference_version') or '', operator or '', clip or '', self.session_id])

    def new_id(self):
        self._count += 1
        return f'{self.camera_id}-{self.session_id}-{self._count:05d}'

    def start(self, event_type, t, reason='', box_or_zone='', fault_state='', operator='', clip='', versions=None):
        """Begin an event at session time t (s). Returns its event_id."""
        event_id = self.new_id()
        start_local = now_local()
        self.open[event_id] = dict(event_type=event_type, reason=reason, start_s=t, start_local=start_local,
                                   box_or_zone=box_or_zone, fault_state=fault_state, operator=operator, clip=clip,
                                   versions=versions)
        self._row(event_id, 'start', event_type, reason, start_local, None, t, None, box_or_zone, fault_state,
                  operator, clip, versions)
        return event_id

    def end(self, event_id, t, reason=None):
        e = self.open.pop(event_id)
        self._row(event_id, 'end', e['event_type'], reason or e['reason'], e['start_local'], now_local(),
                  e['start_s'], t, e['box_or_zone'], e['fault_state'], e['operator'], e['clip'], e['versions'])

    def set_clip(self, event_id, clip):
        """Evidence clip name for an open event (written in its end row)."""
        if event_id in self.open:
            self.open[event_id]['clip'] = clip

    def instant(self, event_type, t, reason='', operator='', box_or_zone='', fault_state='', versions=None):
        event_id = self.new_id()
        stamp = now_local()
        self._row(event_id, 'instant', event_type, reason, stamp, stamp, t, t, box_or_zone, fault_state, operator,
                  '', versions)
        return event_id

    def close(self, t, reason='end of run'):
        for event_id in list(self.open):
            self.end(event_id, t, reason=f'{self.open[event_id]["reason"]} ({reason})'.strip())
        self.file.close()
