"""Keep live capture fresh and serialize recording work away from the GUI."""
from collections import deque
from datetime import datetime
from threading import Condition, Thread
import time


class LiveReader:
    """One pending frame for live sources. Video files use sequential reads instead."""

    def __init__(self, camera):
        self.camera = camera
        self.ready = Condition()
        self.latest = None
        self.stopped = False
        self.error = None
        self.worker = Thread(target=self._read, name="live-camera", daemon=True)
        self.worker.start()

    def _read(self):
        try:
            while not self.stopped:
                frame, stamp = self.camera.read_frame()
                with self.ready:
                    self.latest = frame, stamp, time.monotonic()
                    self.ready.notify()
                if frame is None:
                    time.sleep(0.05)
        except Exception as exc:
            self.error = exc
        finally:
            # OpenCV release must not race an in-progress native read.
            self.camera.release()
            with self.ready:
                self.stopped = True
                self.ready.notify_all()

    def take(self):
        with self.ready:
            self.ready.wait_for(lambda: self.latest is not None or self.stopped, timeout=0.25)
            if self.error is not None:
                raise self.error
            item, self.latest = self.latest, None
            return item if item is not None else (None, None, time.monotonic())

    def close(self):
        with self.ready:
            self.stopped = True
            self.ready.notify_all()
        self.worker.join(timeout=0.5)


class RecordingQueue:
    """Bounded FIFO for immutable annotated frames. Preserve every submitted event."""

    def __init__(self, recorder, on_error, capacity=12):
        self.recorder = recorder
        self.on_error = on_error
        self.capacity = capacity
        self.pending = deque()
        self.ready = Condition()
        self.stop_time = None
        self.worker = Thread(target=self._encode, name="event-encoder", daemon=False)
        self.worker.start()

    def process_frame(self, *args):
        with self.ready:
            self.ready.wait_for(lambda: self.stop_time or len(self.pending) < self.capacity)
            if self.stop_time is None:
                self.pending.append(args)
                self.ready.notify()

    def close(self, wait=False):
        with self.ready:
            if self.stop_time is None:
                self.stop_time = time.monotonic(), datetime.now()
            self.ready.notify_all()
        if wait:
            self.worker.join()

    def _encode(self):
        try:
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.stop_time or self.pending)
                    if not self.pending:
                        break
                    item = self.pending.popleft()
                    self.ready.notify()
                self.recorder.process_frame(*item)
        except Exception as exc:
            self.close()
            self.pending.clear()
            self.on_error({"type": "error", "message": str(exc)})
        finally:
            now, wall = self.stop_time
            self.recorder.close(wait=True, monotonic_now=now, wall_time=wall)
