"""Week 6 reporting layer: turns per-frame results into events, evidence clips, outputs and heartbeats.

It only reads the results of the flame detector (Week 2 alarm), the camera checks (Week 5) and the zone monitor
(Week 4); it never changes them. Used by scripts/live_flame.py --events and scripts/tamper_monitor.py --events.

Files in <folder> (per camera, kept across runs):
  events.csv        append-only event log (eventlog.py)
  evidence/         clips before and after every FIRE, FAULT, ZONE_OBSTRUCTED and FIRE_HIDDEN start (evidence.py)
  heartbeat.jsonl   health line every heartbeat_s (heartbeat.py)
  outputs.csv       every change of the FIRE and FAULT outputs (outputs.py)
"""
import json
from datetime import datetime
from pathlib import Path

from .eventlog import EventLog
from .evidence import EvidenceRecorder
from .heartbeat import Heartbeat, visibility_score
from .outputs import LogPort, Outputs

FAULT_STATES = ('STREAM_LOST', 'FROZEN', 'LENS_COVERED', 'VIEW_CHANGED', 'DEFOCUSED', 'TOO_BRIGHT', 'TOO_DARK')
EVIDENCE_FOR = ('FIRE', 'FAULT', 'ZONE_OBSTRUCTED', 'FIRE_HIDDEN')


def fire_box(week2):
    """Box of the strongest confirmed Week 2 track (the fire that raised the alarm), as a JSON string."""
    tracks = [k for k in (week2 or {}).get('tracks', []) if k['confirmed']] or (week2 or {}).get('tracks', [])
    if not tracks:
        return ''
    best = max(tracks, key=lambda k: (k['hit_ratio'], k['score']))
    return json.dumps([round(float(v), 1) for v in best['box']])


class Reporting:
    def __init__(self, folder, camera_id, versions, pre_s=10., post_s=20., max_clip_s=120., heartbeat_s=10.,
                 evidence=True, port=None, min_free_mb=500., evidence_max_width=1280, evidence_quality=80,
                 clock=None):
        """clock: wall-clock function for the heartbeat (default time.monotonic; tests pass a fake one)."""
        self.folder = Path(folder)
        self.camera_id, self.versions = camera_id, dict(versions)
        self.log = EventLog(self.folder / 'events.csv', camera_id, self.versions)
        self.evidence = (EvidenceRecorder(self.folder / 'evidence', pre_s, post_s, max_clip_s, evidence_quality,
                                          evidence_max_width, min_free_mb) if evidence else None)
        self.heartbeat = Heartbeat(self.folder / 'heartbeat.jsonl', heartbeat_s, camera_id, self.versions,
                                   **(dict(clock=clock) if clock else {}))
        self.outputs = Outputs(port or LogPort(self.folder / 'outputs.csv'))
        self.settings = dict(pre_s=pre_s, post_s=post_s, max_clip_s=max_clip_s, heartbeat_s=heartbeat_s,
                             evidence=evidence, evidence_for=EVIDENCE_FOR, min_free_mb=min_free_mb,
                             evidence_max_width=evidence_max_width, evidence_quality=evidence_quality)
        self.active = {}                   # key -> (event_id, detail)
        self.fire_since = self.fire_since_local = None
        self.out_state, self.last, self.t = dict(fire=False, fault=True), {}, 0.
        note = (f'; previous run ended without closing {len(self.log.interrupted)} event(s)'
                if self.log.interrupted else '')
        self.log.instant('SYSTEM', 0., 'started' + note)

    # --- events ------------------------------------------------------------------------------------------------
    def _start(self, key, event_type, t, reason='', box_or_zone='', fault_state='', detail=None):
        versions = dict(reference_version=self.last.get('reference_version'))
        event_id = self.log.start(event_type, t, reason, box_or_zone, fault_state, versions=versions)
        clip = None
        if self.evidence is not None and event_type in EVIDENCE_FOR:
            clip, note = self.evidence.trigger(event_id, t, event_type)
            if clip:
                self.log.set_clip(event_id, clip)
            else:
                self.log.instant('SYSTEM', t, f'evidence not recorded for {event_id}: {note}')
        self.active[key] = (event_id, detail)
        return event_id, clip

    def _end(self, key, t, reason=None):
        event_id, _ = self.active.pop(key)
        self.log.end(event_id, t, reason)

    def _edge(self, key, on, t, start_args):
        """Start the event when `on` becomes true, end it when it becomes false."""
        if on and key not in self.active:
            return self._start(key, t=t, **start_args)
        if not on and key in self.active:
            self._end(key, t)
        return None

    def step(self, t, frame=None, week2=None, tamper=None, zones=None, stream=None, detections=None,
             processing_ms=None):
        """One processed frame (frame=None while the camera gives none). Returns dict(started=[...], outputs)."""
        self.t = t
        started = []
        tamper_state = tamper['state'] if tamper else None
        self.last = dict(reference_version=(tamper or {}).get('measures', {}).get('reference_version'))
        alarm = bool(week2 and week2['alarm'])
        if frame is not None and self.evidence is not None:
            data = dict(boxes=[[round(float(v), 1) for v in d[:5]] for d in (detections if detections is not None
                                                                             else [])],
                        frame_width=int(frame.shape[1]),
                        fire_alarm=int(alarm), warning=int(bool(week2 and week2['warning'])),
                        tamper_state=tamper_state, degraded=int(bool(tamper and tamper['degraded'])),
                        zones_obstructed=self._zones_on(zones))
            self.evidence.add(frame, t, data)
        # FIRE: the Week 2 alarm
        r = self._edge('fire', alarm, t, dict(event_type='FIRE', reason='Week 2 flame alarm',
                                              box_or_zone=fire_box(week2), fault_state=tamper_state or ''))
        if r:
            started.append(('FIRE', *r))
            self.fire_since, self.fire_since_local = t, datetime.now().strftime('%H:%M:%S')
        if not alarm:
            self.fire_since = self.fire_since_local = None
        # Camera state spells (Week 5): one event per non-NORMAL state
        if tamper is not None:
            current = self.active.get('camera')
            if current and current[1] != tamper_state:
                self._end('camera', t)
            if tamper_state != 'NORMAL' and 'camera' not in self.active:
                kind = 'FAULT' if tamper_state in FAULT_STATES else tamper_state
                reason = tamper_state if kind == 'FAULT' else tamper['reason']
                r = self._start('camera', kind, t, reason, fault_state=tamper_state, detail=tamper_state)
                started.append((kind, *r))
            # a long UNCERTAIN becomes a reported fault (fault output) without changing the state
            r = self._edge('uncertain_fault', tamper_state == 'UNCERTAIN' and tamper['fault'], t,
                           dict(event_type='FAULT', reason=f'UNCERTAIN too long: {tamper["reason"]}',
                                fault_state=tamper_state))
            if r:
                started.append(('FAULT', *r))
        # Zones (Week 4) and a previously detected fire that is now hidden
        if zones is not None:
            for name, z in zones.get('zones', {}).items():
                r = self._edge(('zone', name), z['active'], t, dict(event_type='ZONE_OBSTRUCTED',
                                                                    reason='zone persistently blocked',
                                                                    box_or_zone=name, fault_state=tamper_state or ''))
                if r:
                    started.append(('ZONE_OBSTRUCTED', *r))
            visibility = zones.get('visibility') or {}
            hidden = [f for f in visibility.get('fires', []) if f['state'] == 'compromised']
            r = self._edge('hidden', bool(visibility.get('visibility_compromised')), t, dict(
                event_type='FIRE_HIDDEN', reason='previously detected fire: its area is now covered',
                box_or_zone=json.dumps([round(float(v), 1) for v in hidden[0]['box']]) if hidden else '',
                fault_state=tamper_state or ''))
            if r:
                started.append(('FIRE_HIDDEN', *r))
        fault = bool(tamper and tamper['fault'])
        self.out_state = self.outputs.update(t, alarm, fault, (tamper or {}).get('reason', ''))
        if frame is not None:
            self.heartbeat.frame(processing_ms)
        self.heartbeat.update(self.status(tamper, week2, zones, stream))
        return dict(started=started, outputs=self.out_state)

    @staticmethod
    def _zones_on(zones):
        return [n for n, z in ((zones or {}).get('zones') or {}).items() if z['active']]

    def status(self, tamper=None, week2=None, zones=None, stream=None):
        s = stream or {}
        return dict(tamper_state=(tamper or {}).get('state'), degraded=(tamper or {}).get('degraded'),
                    fault=(tamper or {}).get('fault'), faults=(tamper or {}).get('faults'),
                    fire_alarm=bool(week2 and week2['alarm']), flame_warning=bool(week2 and week2['warning']),
                    zones_obstructed=self._zones_on(zones), visibility_score=visibility_score(tamper),
                    outputs=self.out_state, stream_connected=s.get('connected'),
                    stream_reconnects=s.get('reconnects'), dropped_frames=s.get('dropped_frames'),
                    evidence=self.evidence.stats() if self.evidence else None, open_events=len(self.active),
                    reference_version=self.last.get('reference_version'))

    def hud_info(self, tamper=None, week2=None, zones=None):
        return dict(t=self.t, fire_since=self.fire_since, fire_since_local=self.fire_since_local,
                    warning=bool(week2 and week2['warning']), tamper_state=(tamper or {}).get('state'),
                    tamper_reason=(tamper or {}).get('reason', ''), degraded=(tamper or {}).get('degraded'),
                    fault=(tamper or {}).get('fault'), outputs=self.out_state, zones=self._zones_on(zones),
                    recording=self.evidence.clip['name'] if self.evidence and self.evidence.clip else None,
                    versions=dict(self.versions, reference_version=self.last.get('reference_version')))

    def operator(self, t, action, name=''):
        """Log an operator action (acknowledge after a fault, re-learn zones ...)."""
        return self.log.instant('OPERATOR_ACK', t, action, operator=name)

    def close(self, t, tamper=None, week2=None, zones=None, stream=None):
        self.log.instant('SYSTEM', t, 'stopped')
        self.log.close(t)
        if self.evidence is not None:
            self.evidence.close()
        self.heartbeat.close(self.status(tamper, week2, zones, stream))
        self.outputs.close(t)
