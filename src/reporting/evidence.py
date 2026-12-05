"""Evidence clips (Week 6): video from pre_s seconds before to post_s seconds after each alarm or fault.

- Ring buffer in memory: every processed frame, JPEG-encoded (quality, max width), with its per-frame data (time,
  flame boxes and scores, alarm and camera states). Only the last pre_s seconds are kept.
- trigger(event_id, t): a clip starts with the buffered frames and continues until t + post_s. A trigger while a
  clip is still recording extends it (capped at max_clip_s) and adds its event, so one fire that also causes a
  fault gives one clip. Real fires and false alarms are stored the same way.
- Storage that survives a power cut: <clip>.mjpg is the JPEG frames one after another (Motion JPEG; every complete
  frame stays readable, no index is needed) and <clip>.jsonl holds one line per frame (time, byte offset, data),
  both appended by a writer thread and flushed. <clip>.json is written when the clip is complete. Convert for viewing
  with scripts/evidence_to_video.py (MP4). No re-encoding is needed on the device.
- The frames are stored as captured (undrawn); the boxes and states are in the .jsonl, so a clip can be redrawn.
- A clip is not started when the disk has less than min_free_mb free (the reason is returned and logged).
"""
import json
import os
import queue
import shutil
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


class EvidenceRecorder:
    def __init__(self, folder, pre_s=10., post_s=20., max_clip_s=120., quality=80, max_width=1280, min_free_mb=500.):
        if pre_s < 0 or post_s < 0 or max_clip_s <= 0:
            raise ValueError('pre_s and post_s must be >= 0 and max_clip_s > 0')
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pre_s, self.post_s, self.max_clip_s = pre_s, post_s, max_clip_s
        self.quality, self.max_width, self.min_free_mb = quality, max_width, min_free_mb
        self.buffer = deque()                      # (t, jpeg bytes, data)
        self.buffer_bytes = 0
        self.clip = None                           # the clip being recorded
        self.encode_ms = deque(maxlen=200)
        self.clips_written, self.errors = [], []
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    # --- per frame -------------------------------------------------------------------------------------------
    def add(self, frame, t, data=None):
        """frame: BGR image as captured; t: seconds; data: JSON-serialisable per-frame information."""
        started = time.perf_counter()
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, round(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        self.encode_ms.append((time.perf_counter() - started) * 1000)
        if not ok:
            return
        item = (t, jpeg.tobytes(), data or {})
        self.buffer.append(item)
        self.buffer_bytes += len(item[1])
        while self.buffer and self.buffer[0][0] < t - self.pre_s - 1e-9:
            self.buffer_bytes -= len(self.buffer.popleft()[1])
        if self.clip is not None:
            if t <= self.clip['end_s'] + 1e-9:
                self._queue.put(('frame', self.clip['name'], item))
            else:
                self._finish()

    def trigger(self, event_id, t, kind=''):
        """Start a clip for this event (or extend the one being recorded). Returns (clip name or None, note)."""
        if self.clip is not None and t <= self.clip['end_s'] + 1e-9:
            self.clip['end_s'] = min(max(self.clip['end_s'], t + self.post_s), self.clip['start_s'] + self.max_clip_s)
            self.clip['events'].append(dict(event_id=event_id, t=t, kind=kind))
            if t <= self.clip['end_s']:
                return self.clip['name'], 'added to the clip being recorded'
            self._finish()                          # cap reached: this event starts a new clip
        free_mb = shutil.disk_usage(self.folder).free / 2 ** 20
        if free_mb < self.min_free_mb:
            note = f'no clip: only {free_mb:.0f} MB free (< {self.min_free_mb:.0f} MB)'
            self.errors.append(note)
            return None, note
        start = self.buffer[0][0] if self.buffer else t
        name = f'{event_id}'
        self.clip = dict(name=name, start_s=start, end_s=t + self.post_s, events=[dict(event_id=event_id, t=t,
                                                                                         kind=kind)])
        self._queue.put(('open', name, None))
        for item in list(self.buffer):
            self._queue.put(('frame', name, item))
        return name, 'new clip'

    def _finish(self):
        clip, self.clip = self.clip, None
        self._queue.put(('close', clip['name'], dict(clip)))

    def stats(self):
        encode = sorted(self.encode_ms)
        return dict(buffer_mb=round(self.buffer_bytes / 2 ** 20, 2), buffer_frames=len(self.buffer),
                    encode_ms_median=round(encode[len(encode) // 2], 2) if encode else None,
                    recording=self.clip['name'] if self.clip else None, clips=len(self.clips_written),
                    queued=self._queue.qsize(), errors=len(self.errors))

    def close(self, timeout=30.):
        """Finish a clip still recording (its end is marked as cut short) and wait for the writer."""
        if self.clip is not None:
            self.clip['cut_short'] = True
            self._finish()
        self._queue.put(('stop', None, None))
        self._thread.join(timeout)

    # --- writer thread -----------------------------------------------------------------------------------------
    def _writer(self):
        files = {}
        while True:
            op, name, item = self._queue.get()
            try:
                if op == 'stop':
                    return
                if op == 'open':
                    files[name] = dict(video=open(self.folder / f'{name}.mjpg', 'ab'),
                                       index=open(self.folder / f'{name}.jsonl', 'a', encoding='utf-8'),
                                       frames=0, first=None, last=None, last_sync=time.monotonic())
                elif op == 'frame' and name in files:
                    f = files[name]
                    t, jpeg, data = item
                    offset = f['video'].tell()
                    f['video'].write(jpeg)
                    f['index'].write(json.dumps(dict(t=round(t, 3), offset=offset, size=len(jpeg), **data),
                                                default=str) + '\n')
                    f['video'].flush()
                    f['index'].flush()
                    f['frames'] += 1
                    f['first'] = t if f['first'] is None else f['first']
                    f['last'] = t
                    if time.monotonic() - f['last_sync'] >= 1.:          # fsync about once a second
                        os.fsync(f['video'].fileno())
                        os.fsync(f['index'].fileno())
                        f['last_sync'] = time.monotonic()
                elif op == 'close' and name in files:
                    f = files.pop(name)
                    for handle in (f['video'], f['index']):
                        handle.flush()
                        os.fsync(handle.fileno())
                        handle.close()
                    summary = dict(clip=name, video=f'{name}.mjpg', index=f'{name}.jsonl', format='Motion JPEG '
                                   '(concatenated JPEG frames); per-frame time, offset and data in the .jsonl',
                                   frames=f['frames'], first_s=f['first'], last_s=f['last'], pre_s=self.pre_s,
                                   post_s=self.post_s, events=item['events'], cut_short=item.get('cut_short', False))
                    tmp = self.folder / f'{name}.json.tmp'
                    tmp.write_text(json.dumps(summary, indent=1), encoding='utf-8')
                    os.replace(tmp, self.folder / f'{name}.json')
                    self.clips_written.append(summary)
            except OSError as error:                                   # a full disk must not stop detection
                self.errors.append(f'{op} {name}: {error}')


def read_clip(folder, name):
    """[(t, BGR frame, data)] of a stored clip (only complete frames; a frame cut off at the end is skipped)."""
    folder = Path(folder)
    video = (folder / f'{name}.mjpg').read_bytes()
    out = []
    for line in (folder / f'{name}.jsonl').read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue                                                   # last line cut off by a power cut
        jpeg = video[row['offset']:row['offset'] + row['size']]
        if len(jpeg) != row['size']:
            continue
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            out.append((row['t'], frame, row))
    return out
