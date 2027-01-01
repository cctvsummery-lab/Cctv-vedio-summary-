import unittest
from threading import Event
from unittest.mock import Mock

from backend.camera.pipeline import LiveReader, RecordingQueue


class PipelineTests(unittest.TestCase):
    def test_latest_live_frame_replaces_backlog(self):
        camera = Mock()
        ready = Event()
        release = Event()
        frames = iter(range(20))

        def read():
            number = next(frames, None)
            if number is None:
                ready.set()
                release.wait(2)
            return number, number

        camera.read_frame.side_effect = read
        reader = LiveReader(camera)
        try:
            self.assertTrue(ready.wait(2))
            self.assertEqual(reader.take()[:2], (19, 19))
        finally:
            release.set()
            reader.close()
        camera.release.assert_called_once()

    def test_recording_drains_in_order_before_close(self):
        entered = Event()
        release = Event()
        received = []

        def process(frame):
            entered.set()
            release.wait(2)
            received.append(frame)

        recorder = Mock()
        recorder.process_frame.side_effect = process
        errors = []
        worker = RecordingQueue(recorder, errors.append, capacity=2)
        try:
            worker.process_frame(1)
            self.assertTrue(entered.wait(2))
            worker.process_frame(2)
            worker.process_frame(3)
            worker.close()
            recorder.close.assert_not_called()
        finally:
            release.set()
            worker.close(wait=True)
        self.assertEqual(received, [1, 2, 3])
        self.assertFalse(errors)
        recorder.close.assert_called_once()

    def test_recording_error_stops_queue(self):
        recorder = Mock()
        recorder.process_frame.side_effect = OSError("disk full")
        errors = []
        worker = RecordingQueue(recorder, errors.append)
        worker.process_frame(1)
        worker.close(wait=True)
        worker.process_frame(2)
        self.assertEqual(errors, [{"type": "error", "message": "disk full"}])
        self.assertEqual(recorder.process_frame.call_count, 1)
        recorder.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
