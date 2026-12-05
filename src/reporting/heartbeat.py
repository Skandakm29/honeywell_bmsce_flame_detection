"""Health heartbeat (Week 6): one JSON line every interval_s seconds, flushed and fsynced.

Fields: time, uptime, frames processed and frames per second in the interval, frames dropped by the camera reader,
processing time, CPU and memory use, temperature (where the platform reports one), camera fault state, fire alarm,
zone alarms, a visibility score, stream reconnects, evidence buffer, and the versions.

A missing heartbeat is itself a fault for whoever is listening: check_heartbeat() (scripts/check_heartbeat.py)
reports one when the newest line is older than a limit (default 3 x the interval), when the file is missing, or when
the last line is cut off.
"""
import json
import os
import time
from datetime import datetime
from pathlib import Path

try:
    import psutil
except ImportError:                    # optional: CPU / memory / temperature are then None
    psutil = None


def temperature_c():
    """Highest reported temperature in deg C, or None (Linux boards: thermal zones; elsewhere usually None)."""
    if psutil is not None and hasattr(psutil, 'sensors_temperatures'):
        try:
            readings = [r.current for rs in psutil.sensors_temperatures().values() for r in rs if r.current]
            if readings:
                return round(max(readings), 1)
        except (OSError, AttributeError):
            pass
    zones = sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp')) if os.name != 'nt' else []
    values = []
    for zone in zones:
        try:
            values.append(int(zone.read_text().strip()) / 1000)
        except (OSError, ValueError):
            pass
    return round(max(values), 1) if values else None


def visibility_score(tamper):
    """0..1 how much of the approved view the camera still shows (sharpness ratio x uncovered share), or None.
    A field for the heartbeat only, not a separate feature (review W6 point 7)."""
    if not tamper:
        return None
    m = tamper.get('measures') or {}
    if tamper.get('state') in ('STREAM_LOST', 'FROZEN'):
        return 0.
    if m.get('sharpness_ratio') is None or m.get('covered_share') is None:
        return None
    return round(max(0., min(1., m['sharpness_ratio'])) * (1 - m['covered_share']), 3)


class Heartbeat:
    def __init__(self, path, interval_s=10., camera_id='', versions=None, clock=time.monotonic):
        if interval_s <= 0:
            raise ValueError('interval_s must be > 0')
        self.path, self.interval_s, self.camera_id = Path(path), interval_s, camera_id
        self.versions, self.clock = dict(versions or {}), clock
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, 'a', encoding='utf-8')
        self.started = clock()
        self._last, self._frames, self._ms, self._dropped_at_last = None, 0, [], 0
        if psutil is not None:
            self.process = psutil.Process()
            self.process.cpu_percent(None)          # first call primes the measurement
        else:
            self.process = None

    def frame(self, processing_ms=None):
        """Count one processed frame (call once per frame)."""
        self._frames += 1
        if processing_ms is not None:
            self._ms.append(processing_ms)

    def update(self, status, force=False):
        """status: dict of the current state (see beat()). Writes a line when interval_s has passed. Returns it."""
        now = self.clock()
        if self._last is None:
            self._last = now
        if not force and now - self._last < self.interval_s:
            return None
        return self.beat(status, now)

    def beat(self, status, now=None):
        now = self.clock() if now is None else now
        elapsed = max(1e-9, now - (self._last if self._last is not None else self.started))
        status = dict(status)
        dropped = status.pop('dropped_frames', None) or 0     # a running total from the camera reader
        ms = sorted(self._ms)
        line = dict(
            time_local=datetime.now().astimezone().isoformat(timespec='seconds'), camera_id=self.camera_id,
            uptime_s=round(now - self.started, 1), interval_s=round(elapsed, 2), frames=self._frames,
            fps=round(self._frames / elapsed, 2), dropped_frames=dropped - self._dropped_at_last,
            processing_ms_median=round(ms[len(ms) // 2], 1) if ms else None,
            cpu_percent=round(self.process.cpu_percent(None), 1) if self.process else None,
            memory_mb=round(self.process.memory_info().rss / 2 ** 20, 1) if self.process else None,
            temperature_c=temperature_c())
        line.update(self.versions)
        line.update({k: v for k, v in status.items() if v is not None or k not in line})   # live values win
        line['dropped_frames_total'] = dropped
        self.file.write(json.dumps(line, default=str) + '\n')
        self.file.flush()
        os.fsync(self.file.fileno())
        self._last, self._frames, self._ms, self._dropped_at_last = now, 0, [], dropped
        return line

    def close(self, status=None):
        if status is not None:
            self.beat(dict(status, stopping=True))
        self.file.close()


def check_heartbeat(path, max_age_s=30., now=None):
    """What a listener does: (ok, message). ok is False when the newest heartbeat is older than max_age_s, the file is
    missing or empty, or its last line is damaged. Uses the file's modification time (the device's clock)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return False, f'FAULT: no heartbeat file {path}'
    age = (time.time() if now is None else now) - path.stat().st_mtime
    lines = path.read_text(encoding='utf-8').splitlines()
    try:
        last = json.loads(lines[-1])
    except (json.JSONDecodeError, IndexError):
        return False, 'FAULT: last heartbeat line is damaged'
    if age > max_age_s:
        return False, f'FAULT: last heartbeat {age:.0f} s ago (limit {max_age_s:.0f} s)'
    return True, (f'ok: heartbeat {age:.0f} s ago | camera {last.get("tamper_state")} | fire alarm '
                  f'{last.get("fire_alarm")} | {last.get("fps")} fps')
