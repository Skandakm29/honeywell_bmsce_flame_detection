"""Camera reading that survives a lost or hung stream, and locking of the camera's automatic settings.

RobustCamera keeps only the latest frame (like scripts/live_flame.py's Camera) but never ends the run when the
camera goes away:
- a failed open or read releases the device and retries after 1, 2, 4 ... s up to retry_max_s;
- a watchdog: a read that has not returned for hung_read_s is abandoned (the device is released from another thread
  and a fresh reader starts), because a hung driver call cannot be interrupted in Python;
- next() returns (sequence, None) when no new frame arrived within wait_s, so the caller keeps running (tamper
  state, logs, screen) while the camera is lost. The tamper monitor turns that into STREAM_LOST, and after the
  reconnect its RECOVERING state checks the view against the approved reference before NORMAL.
- source_ms: the camera's own timestamp of the frame next() returned (CAP_PROP_POS_MSEC; None or 0 when the driver
  does not give one), for the tamper monitor's frozen-timestamp check;
- status(): connected, last-frame age, reconnects, failures, hung reads, frames dropped by keep-latest.

Automatic exposure, focus and white balance change brightness, sharpness and noise on their own and would cause
false DEFOCUSED / FROZEN / VIEW_CHANGED faults. lock_auto() asks the camera to switch them off and reports what the
driver read back. OpenCV's property values differ by backend and many webcams ignore them, so the report says
'requested' and the read-back value; it never claims the camera is locked when it cannot tell.
"""
import threading
import time

import cv2

# CAP_PROP_AUTO_EXPOSURE "manual" differs by backend: V4L2 1, DirectShow/MSMF legacy 0.25. Both are tried.
_LOCKS = dict(auto_exposure=(cv2.CAP_PROP_AUTO_EXPOSURE, (0.25, 1.0)),
              auto_focus=(cv2.CAP_PROP_AUTOFOCUS, (0.0,)),
              auto_white_balance=(cv2.CAP_PROP_AUTO_WB, (0.0,)))
_RECORD = dict(exposure=cv2.CAP_PROP_EXPOSURE, gain=cv2.CAP_PROP_GAIN, focus=cv2.CAP_PROP_FOCUS,
               wb_temperature=cv2.CAP_PROP_WB_TEMPERATURE, width=cv2.CAP_PROP_FRAME_WIDTH,
               height=cv2.CAP_PROP_FRAME_HEIGHT)


def lock_auto(capture, wanted):
    """wanted: {auto_exposure: bool, auto_focus: bool, auto_white_balance: bool} (True = lock it).
    Returns {name: dict(requested, accepted, read_back)} plus the current manual values under 'values'."""
    report = {}
    for name, (prop, values) in _LOCKS.items():
        if not wanted.get(name):
            report[name] = dict(requested=False)
            continue
        accepted = False
        for value in values:
            accepted = bool(capture.set(prop, value)) or accepted
            if accepted:
                break
        report[name] = dict(requested=True, accepted=accepted, read_back=_get(capture, prop))
    report['values'] = {name: _get(capture, prop) for name, prop in _RECORD.items()}
    return report


def _get(capture, prop):
    try:
        value = capture.get(prop)
    except cv2.error:
        return None
    return None if value is None or value == -1 else float(value)


class RobustCamera:
    def __init__(self, source, backend=cv2.CAP_ANY, width=640, height=480, lock=None, retry_first_s=1.,
                 retry_max_s=30., hung_read_s=5., opener=None, clock=time.monotonic):
        """opener(): returns an opened capture-like object (read/release/isOpened/set/get); default cv2.VideoCapture.
        lock: {auto_exposure, auto_focus, auto_white_balance} to request after every (re)open."""
        self.source, self.backend, self.width, self.height = source, backend, width, height
        self.lock, self.retry_first_s, self.retry_max_s, self.hung_read_s = lock, retry_first_s, retry_max_s, hung_read_s
        self.opener, self.clock = opener or self._open_cv, clock
        self.condition = threading.Condition()
        self.stopping = threading.Event()
        self.latest, self.sequence = None, 0
        self.latest_source_ms = self.source_ms = None    # camera timestamp of the latest / last returned frame
        self.capture, self.connected = None, False
        self.last_frame_t = None
        self.reconnects = self.failures = self.hung_reads = self.dropped = 0
        self.retry_in_s, self.lock_report, self.last_error = None, None, None
        self._generation, self._read_started = 0, None
        self._start_reader()

    def _open_cv(self):
        capture = cv2.VideoCapture(self.source, self.backend)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return capture

    def _start_reader(self):
        self._generation += 1
        threading.Thread(target=self._run, args=(self._generation,), daemon=True).start()

    def _sleep(self, seconds, generation):
        end = self.clock() + seconds
        while not self.stopping.is_set() and generation == self._generation and self.clock() < end:
            time.sleep(min(.05, max(0., end - self.clock())))

    def _run(self, generation):
        delay = self.retry_first_s
        first = True
        while not self.stopping.is_set() and generation == self._generation:
            if self.capture is None:
                try:
                    capture = self.opener()
                    opened = capture is not None and capture.isOpened()
                except Exception as error:              # a driver error must not end the reader
                    capture, opened, self.last_error = None, False, repr(error)
                if not opened:
                    self.failures += 1
                    self.retry_in_s = delay
                    self._sleep(delay, generation)
                    delay = min(self.retry_max_s, delay * 2)
                    continue
                if generation != self._generation:
                    capture.release()
                    return
                self.capture, self.retry_in_s = capture, None
                if not first:
                    self.reconnects += 1
                first = False
                if self.lock:
                    self.lock_report = lock_auto(capture, self.lock)
            capture = self.capture
            self._read_started = self.clock()
            try:
                ok, frame = capture.read()
            except Exception as error:
                ok, frame, self.last_error = False, None, repr(error)
            self._read_started = None
            if generation != self._generation:          # abandoned by the watchdog while hung
                return
            with self.condition:
                if ok and frame is not None:
                    self.latest, self.sequence = frame, self.sequence + 1
                    self.latest_source_ms = _get(capture, cv2.CAP_PROP_POS_MSEC)
                    self.last_frame_t, self.connected = self.clock(), True
                    delay = self.retry_first_s
                else:
                    self.connected = False
                    self.failures += 1
                    self.capture = None
                self.condition.notify_all()
            if not ok:
                _release(capture)
                self.retry_in_s = delay
                self._sleep(delay, generation)
                delay = min(self.retry_max_s, delay * 2)

    def _watchdog(self):
        started = self._read_started
        if started is not None and self.clock() - started >= self.hung_read_s:
            self.hung_reads += 1
            hung, self.capture, self.connected, self._read_started = self.capture, None, False, None
            threading.Thread(target=_release, args=(hung,), daemon=True).start()   # release may hang as well
            self._start_reader()

    def next(self, previous, wait_s=.5):
        """(sequence, frame copy) for a frame newer than `previous`, or (previous, None) after wait_s."""
        self._watchdog()
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != previous, timeout=wait_s)
            if self.sequence == previous or self.latest is None:
                return previous, None
            if previous and self.sequence > previous + 1:
                self.dropped += self.sequence - previous - 1
            self.source_ms = self.latest_source_ms
            return self.sequence, self.latest.copy()

    def status(self):
        age = None if self.last_frame_t is None else self.clock() - self.last_frame_t
        return dict(connected=self.connected, last_frame_age_s=age, reconnects=self.reconnects,
                    failures=self.failures, hung_reads=self.hung_reads, dropped_frames=self.dropped,
                    retry_in_s=self.retry_in_s, last_error=self.last_error)

    def close(self):
        self.stopping.set()
        self._generation += 1
        if self.capture is not None:
            _release(self.capture)


def _release(capture):
    try:
        capture.release()
    except Exception:
        pass
