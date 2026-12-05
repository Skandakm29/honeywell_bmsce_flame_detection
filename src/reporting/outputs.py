"""Alarm outputs (Week 6): a FIRE output and a separate FAULT output, defined now; the hardware comes later.

- FIRE output: energised while the fire alarm is on.
- FAULT output: NORMALLY ENERGISED. It is energised only while the system is healthy and drops on any fault, so a
  power loss, a crash or a hung process also shows as a fault (usual practice for detector fault / trouble relays;
  Bosch uses a separate trouble relay).
- Healthy = no camera fault output (Week 5 `fault`; persistent UNCERTAIN counts after its limit) and the program is
  running. On close (normal stop) both outputs are de-energised, so a stopped system shows a fault.
- Port: anything with set(name, energised, t, reason). LogPort writes every change to outputs.csv (flushed and
  fsynced); a relay or Ethernet port replaces it once the hardware and protocol are chosen. The message fields for a
  network port are the event log fields (src/reporting/eventlog.py COLUMNS).
"""
import csv
import os
from datetime import datetime
from pathlib import Path


class LogPort:
    def __init__(self, path):
        path = Path(path)
        new = not path.exists()
        self.file = open(path, 'a', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        if new:
            self._write(['time_local', 't_s', 'output', 'energised', 'reason'])

    def _write(self, row):
        self.writer.writerow(row)
        self.file.flush()
        os.fsync(self.file.fileno())

    def set(self, name, energised, t, reason):
        self._write([datetime.now().astimezone().isoformat(timespec='milliseconds'),
                     '' if t is None else round(t, 3), name, int(energised), reason])

    def close(self):
        self.file.close()


class MemoryPort:
    """For tests: keeps the changes in a list."""
    def __init__(self):
        self.changes = []

    def set(self, name, energised, t, reason):
        self.changes.append((name, energised, t, reason))

    def close(self):
        pass


class Outputs:
    def __init__(self, port):
        self.port = port
        self.state = dict(fire=None, fault=None)     # energised, unknown until the first update

    def _set(self, name, energised, t, reason):
        if self.state[name] != energised:
            self.state[name] = energised
            self.port.set(name, energised, t, reason)

    def update(self, t, fire_alarm, fault, reason=''):
        """fire_alarm: bool; fault: bool (any fault that must be reported). Returns dict(fire, fault) energised."""
        self._set('fire', bool(fire_alarm), t, 'fire alarm on' if fire_alarm else 'fire alarm off')
        self._set('fault', not fault, t, 'healthy' if not fault else f'fault: {reason}')
        return dict(self.state)

    def close(self, t=None, reason='system stopped'):
        self._set('fire', False, t, reason)
        self._set('fault', False, t, reason)          # de-energised: a stopped system reads as a fault
        self.port.close()
