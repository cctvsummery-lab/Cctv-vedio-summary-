import tempfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from queue import SimpleQueue
from pypdf import PdfReader
from urllib.parse import urlsplit
from backend.summarization.playback import HOST, read_cues, resolve_link, start_listener
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import cv2

from backend.summarization.segment_generator import SegmentGenerator


def pdf_text(path):
    return " ".join(" ".join(page.extract_text() for page in PdfReader(path).pages).split())


class SegmentGeneratorTests(unittest.TestCase):
    def test_important_event_clip_and_report_are_written_when_session_closes(self):
        with tempfile.TemporaryDirectory() as output_directory:
            results = []
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                on_result=results.append,
                video_fps=5,
            )
            start = datetime.now()
            generator.start(monotonic_now=100, wall_time=start)
            now = datetime.now()
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            generator.process_frame(
                frame,
                True,
                now,
                ["ACCIDENT (MAJOR): Vehicle-to-Vehicle Collision"],
                monotonic_now=101,
            )
            generator.process_frame(
                frame,
                True,
                now,
                [],
                monotonic_now=102,
            )
            generator.close(
                wait=True,
                monotonic_now=103,
                wall_time=start + timedelta(seconds=3),
            )

            reports = list(Path(output_directory).rglob("session_summary_*.pdf"))
            videos = list(Path(output_directory).rglob("session_summary_*.mp4"))
            self.assertEqual(len(reports), 1)
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(list(Path(output_directory).rglob("summary_*"))), 0)
            self.assertIn("ACCIDENT", pdf_text(reports[0]))
            self.assertTrue(videos[0].stat().st_size > 0)
            self.assertEqual(results[0]["type"], "interval")
            self.assertEqual(results[-1]["type"], "session")

    def test_quiet_session_uses_status_card_without_idle_footage(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                video_fps=5,
            )
            generator.start()
            now = datetime.now()
            frame = np.zeros((48, 64, 3), dtype=np.uint8)

            generator.process_frame(frame, True, now, ["Motion detected"])
            generator.process_frame(frame, False, now, ["Scene clear"])
            generator.close(wait=True)

            folder = Path(output_directory)
            self.assertEqual(len(list(folder.rglob("summary_*"))), 0)
            report = pdf_text(next(folder.rglob("session_summary_*.pdf")))
            self.assertIn("Events recorded: 0", report)
            self.assertNotIn("Motion detected", report)
            cap = cv2.VideoCapture(str(next(folder.rglob("session_summary_*.mp4"))))
            self.assertEqual(cap.read()[1].shape[:2], (360, 640))
            cap.release()

    def test_all_required_event_types_trigger_a_clip(self):
        event_descriptions = (
            "ACCIDENT (MAJOR): Vehicle-to-Vehicle Collision",
            "Unauthorized person entered Restricted Zone 1",
            "Illegal parking: car in No Parking Zone 1 for 15s",
            "Group forming: 3 people for 5.0s",
        )

        for event_description in event_descriptions:
            with self.subTest(event_description=event_description):
                with tempfile.TemporaryDirectory() as output_directory:
                    generator = SegmentGenerator(
                        output_directory,
                        interval_hours=1,
                        video_fps=5,
                    )
                    start = datetime.now()
                    generator.start(monotonic_now=100, wall_time=start)
                    frame = np.zeros((48, 64, 3), dtype=np.uint8)
                    generator.process_frame(
                        frame,
                        False,
                        start,
                        [event_description],
                        monotonic_now=101,
                    )
                    generator.close(
                        wait=True,
                        monotonic_now=102,
                        wall_time=start + timedelta(seconds=2),
                    )

                    self.assertEqual(
                        len(list(Path(output_directory).rglob("session_summary_*.mp4"))),
                        1,
                    )
                    self.assertEqual(
                        len(list(Path(output_directory).rglob("summary_*"))),
                        0,
                    )

    def test_clip_contains_pre_event_and_post_event_frames(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(
                output_directory,
                interval_hours=1,
                video_fps=5,
                pre_event_seconds=2,
                post_event_seconds=2,
            )
            start = datetime.now()
            generator.start(monotonic_now=100, wall_time=start)

            for frame_index in range(10):
                frame = np.full(
                    (48, 64, 3),
                    frame_index,
                    dtype=np.uint8,
                )
                event = (
                    ["ACCIDENT (MAJOR): Vehicle-to-Vehicle Collision"]
                    if frame_index == 5
                    else []
                )
                generator.process_frame(
                    frame,
                    False,
                    start + timedelta(seconds=frame_index / 5),
                    event,
                    monotonic_now=100 + frame_index / 5,
                )

            generator.close(
                wait=True,
                monotonic_now=102,
                wall_time=start + timedelta(seconds=2),
            )

            self.assertEqual(len(list(Path(output_directory).rglob("summary_*"))), 0)
            videos = list(Path(output_directory).rglob("session_summary_*.mp4"))
            self.assertEqual(len(videos), 1)
            capture = cv2.VideoCapture(str(videos[0]))
            frame_count = 0
            while capture.read()[0]:
                frame_count += 1
            capture.release()
            self.assertGreaterEqual(frame_count, 10)

    def test_interval_summary_is_generated_at_configured_hour_boundary(self):
        with tempfile.TemporaryDirectory() as output_directory:
            results = []
            generator = SegmentGenerator(
                output_directory, interval_hours=1, on_result=results.append
            )
            start = datetime(2026, 1, 1, 8, 0, 0)
            generator.start(monotonic_now=100, wall_time=start)
            generator.process_frame(
                np.zeros((16, 16, 3), dtype=np.uint8),
                False,
                start + timedelta(hours=1),
                monotonic_now=3700,
            )
            generator.close(
                wait=True,
                monotonic_now=3701,
                wall_time=start + timedelta(hours=1, seconds=1),
            )

            self.assertEqual(
                len([r for r in results if r["type"] == "interval"]), 2
            )
            self.assertEqual(len(list(Path(output_directory).rglob("summary_*"))), 0)
            session_reports = list(Path(output_directory).rglob("session_summary_*.pdf"))
            self.assertEqual(len(session_reports), 1)

    def test_daily_merge_is_created_at_midnight(self):
        with tempfile.TemporaryDirectory() as output_directory:
            generator = SegmentGenerator(output_directory, interval_hours=1)
            start = datetime(2026, 1, 1, 8, 0, 0)
            generator.start(monotonic_now=100, wall_time=start)
            generator.process_frame(
                np.zeros((16, 16, 3), dtype=np.uint8),
                False,
                start + timedelta(hours=24),
                monotonic_now=100 + 24 * 3600,
            )
            generator.close(
                wait=True,
                monotonic_now=101 + 24 * 3600,
                wall_time=start + timedelta(hours=24, seconds=1),
            )

            daily_reports = list(Path(output_directory).rglob("daily_summary_*.pdf"))
            interval_reports = list(Path(output_directory).rglob("summary_*"))
            self.assertEqual(len(daily_reports), 1)
            self.assertEqual(len(interval_reports), 0)
            self.assertEqual(
                pdf_text(daily_reports[0]).count("CCTV interval summary"),
                16,
            )


    def test_midnight_separates_dates_and_exact_hour_stop_has_no_extra_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            start = datetime(2026, 1, 1, 23, 30)
            results = []
            recorder = SegmentGenerator(directory, on_result=results.append)
            recorder.start(0, start)
            for t, name in [(1799, "Accident A"), (1800, "Accident B")]:
                recorder.process_frame(np.zeros((48, 64, 3), np.uint8), False,
                                       start + timedelta(seconds=t), [name], t)
            recorder.close(True, monotonic_now=5400, wall_time=start+timedelta(seconds=5400))
            self.assertEqual([r["type"] for r in results],
                             ["interval", "daily", "interval", "session"])
            for item, day in zip(results, ["2026-01-01"] * 2 + ["2026-01-02"] * 2):
                for key in ("video_path", "report_path"):
                    self.assertEqual(Path(item[key]).parent, Path(directory) / day)
            self.assertFalse(list(Path(directory).glob("*.mp4")))
            self.assertFalse(list(Path(directory).glob("*.pdf")))
            daily = pdf_text(Path(results[1]["report_path"]))
            session = pdf_text(Path(results[3]["report_path"]))
            self.assertIn("2026-01-01 23:59:59 CRITICAL ACCIDENT Accident A", daily)
            self.assertNotIn("Accident B", daily)
            self.assertIn("2026-01-02 00:00:00 CRITICAL ACCIDENT Accident B", session)
            self.assertNotIn("Accident A", session)

    def test_overlap_boundary_and_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            start = datetime(2026, 1, 1, 8)
            results = []
            recorder = SegmentGenerator(directory, on_result=results.append)
            for _ in range(2):
                recorder.start(0, start)
                for t, alert in [(3597, ""), (3598, "Accident A"), (3599, "Accident B"),
                                 (3600, ""), (3601, "Unauthorized entry")]:
                    recorder.process_frame(np.full((48, 64, 3), (t-3596)*40, np.uint8),
                                           False, start + timedelta(seconds=t), [alert]*2, t)
                recorder.close(True, monotonic_now=3602, wall_time=start+timedelta(seconds=3602))
                self.assertEqual([r["type"] for r in results[-3:]], ["interval", "interval", "session"])
                report = pdf_text(Path(results[-1]["report_path"]))
                self.assertEqual(report.count("Accident A"), 1)
                self.assertLess(report.index("Accident B"), report.index("09:00:01 ZONE INTRUSION Unauthorized"))
                cap = cv2.VideoCapture(results[-1]["video_path"])
                values = []
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    values.append(round(frame.mean()/40))
                cap.release()
                self.assertEqual(values, [1, 2, 3, 4, 5])
            self.assertEqual(len(list(Path(directory).rglob("session_summary_*.pdf"))), 2)

    def test_pdf_links_seek_to_kept_frames_across_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            start = datetime(2026, 1, 1, 8)
            results = []
            recorder = SegmentGenerator(directory, on_result=results.append, video_fps=2)
            recorder.start(0, start)
            for t in [1, 2, 3] + [3594 + i / 2 for i in range(15)]:
                alerts = ["Accident A"] if t == 2 else ["Unauthorized entry"] if t == 3601 else []
                recorder.process_frame(np.full((48, 64, 3), 180 if alerts else 30, np.uint8),
                                       False, start+timedelta(seconds=t), alerts, t)
            recorder.close(True, monotonic_now=3602, wall_time=start+timedelta(seconds=3602))
            video = Path(results[-1]["video_path"])
            cues = read_cues(video)
            self.assertEqual([(c["frame"], c["seek"]) for c in cues], [(1, 0), (17, 7)])
            pdf = PdfReader(video.with_suffix(".pdf"))
            urls = [a.get_object()["/A"]["/URI"] for page in pdf.pages for a in page["/Annots"]]
            for index, url in enumerate(dict.fromkeys(urls)):
                route = urlsplit(url).path
                self.assertEqual(resolve_link(directory, route), (video, index))
                self.assertEqual(resolve_link(directory, route.replace("session_", "")), (video, index))
            self.assertEqual(len(set(urls)), 2)
            requests = SimpleQueue()
            server = start_listener(lambda: directory, requests, port=0)
            client = HTTPConnection(HOST, server.server_port, timeout=5)
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    client.request("GET", urlsplit(urls[0]).path)
                    response = pool.submit(client.getresponse)
                    path, cue, ready = requests.get(timeout=4)
                    self.assertEqual((path, cue), (video, 0))
                    self.assertFalse(response.done())
                    ready.set_result(True)
                    result = response.result()
                    self.assertEqual(result.status, 204)
                    self.assertEqual(result.read(), b"")
            finally:
                client.close()
                server.shutdown()
                server.server_close()
            self.assertIsNone(resolve_link(directory, "/play/../other/0"))
            cap = cv2.VideoCapture(str(video))
            try:
                for cue in cues:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, cue["frame"])
                    self.assertGreater(cap.read()[1].mean(), 150)
            finally:
                cap.release()

    def test_running_report_replaces_older_versions(self):
        with tempfile.TemporaryDirectory() as directory:
            start = datetime(2026, 1, 1, 8)
            folder = Path(directory)
            recorder = SegmentGenerator(directory, interval_minutes=10)
            recorder.start(0, start)
            frame = np.zeros((48, 64, 3), np.uint8)
            try:
                for t, name in [(1, "Accident A"), (600, "Accident B"), (1200, "")]:
                    frame.fill(40 if t == 1 else 200)
                    recorder.process_frame(frame, False, start + timedelta(seconds=t), [name], t)
                    recorder._jobs.join()
                    if t >= 600:
                        videos = list(folder.rglob("summary_*.mp4"))
                        self.assertEqual(len(videos), 1)
                        self.assertEqual(recorder._frame_count(videos[0]), t // 600)
                reports = list(folder.rglob("summary_*.pdf"))
                self.assertEqual(len(reports), 1)
                text = pdf_text(reports[0])
                self.assertEqual(text.count("Accident A"), 1)
                self.assertEqual(text.count("Accident B"), 1)
                self.assertFalse(list(folder.rglob("*.txt")))
                cap = cv2.VideoCapture(str(videos[0]))
                try:
                    self.assertLess(cap.read()[1].mean(), 70)
                    self.assertGreater(cap.read()[1].mean(), 170)
                finally:
                    cap.release()
                # Simulate an encoder returning only half the required frames.
                merger = Mock()
                merger.merge_videos.side_effect = lambda sources, dest: dest.write_bytes(sources[0].read_bytes())
                original = videos[0].read_bytes()
                with self.assertRaises(OSError):
                    recorder._write_video(videos * 2, videos[0], merger, start, start)
                self.assertEqual(videos[0].read_bytes(), original)
            finally:
                recorder.close(True, monotonic_now=1201, wall_time=start+timedelta(seconds=1201))
            self.assertFalse(list(folder.rglob("summary_*")))
            self.assertFalse(list(folder.rglob("*.txt")))
            self.assertEqual(recorder._frame_count(next(folder.rglob("session_summary_*.mp4"))), 2)
            final = pdf_text(next(folder.rglob("session_summary_*.pdf")))
            self.assertEqual(final.count("Accident A"), 1)
            self.assertEqual(final.count("Accident B"), 1)

    def test_ten_minute_interval_triggers_at_600_seconds(self):
        with tempfile.TemporaryDirectory() as directory:
            start = datetime(2026, 1, 1, 8, 0, 0)
            results = []
            recorder = SegmentGenerator(
                directory,
                interval_minutes=10,
                on_result=results.append,
                video_fps=5,
            )
            self.assertEqual(recorder.interval_seconds, 600.0)
            recorder.start(0, start)
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            recorder.process_frame(
                frame, True, start + timedelta(seconds=100), ["Accident A"], monotonic_now=100
            )
            recorder.process_frame(
                frame, False, start + timedelta(seconds=601), [], monotonic_now=601
            )
            recorder.close(True, monotonic_now=605, wall_time=start + timedelta(seconds=605))
            self.assertEqual([r["type"] for r in results], ["interval", "interval", "session"])
            self.assertEqual(len(list(Path(directory).rglob("summary_*"))), 0)
            self.assertEqual(len(list(Path(directory).rglob("session_summary_*.pdf"))), 1)


if __name__ == "__main__":
    unittest.main()
