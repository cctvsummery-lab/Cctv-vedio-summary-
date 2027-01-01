import queue
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from backend.summarization.pdf_generator import generate_pdf_report
from backend.summarization.video_merger import VideoMerger


class SegmentGenerator:
    IMPORTANT_EVENT_PREFIXES = (
        "accident",
        "unauthorized",
        "illegal parking:",
        "group forming:",
    )

    def __init__(
        self,
        output_directory,
        interval_hours=1,
        daily_merge_enabled=True,
        on_result=None,
        video_fps=10.0,
        pre_event_seconds=10.0,
        post_event_seconds=10.0,
        interval_minutes=None,
    ):
        if interval_minutes is not None:
            if (
                not isinstance(interval_minutes, (int, float))
                or isinstance(interval_minutes, bool)
                or not 1 <= interval_minutes <= 24 * 60
            ):
                raise ValueError("interval_minutes must be between 1 and 1440")
            self.interval_minutes = interval_minutes
            self.interval_hours = interval_minutes / 60.0
            self.interval_seconds = float(interval_minutes) * 60.0
        else:
            if (
                not isinstance(interval_hours, int)
                or isinstance(interval_hours, bool)
                or not 1 <= interval_hours <= 24
            ):
                raise ValueError("interval_hours must be between 1 and 24")
            self.interval_hours = interval_hours
            self.interval_minutes = interval_hours * 60
            self.interval_seconds = interval_hours * 3600

        if daily_merge_enabled is not True:
            raise ValueError("Automatic daily merging is required")
        if video_fps <= 0:
            raise ValueError("video_fps must be greater than zero")

        self.output_directory = Path(output_directory)
        self.on_result = on_result
        self.video_fps = video_fps
        self.pre_event_seconds = max(float(pre_event_seconds), 0.0)
        self.post_event_seconds = max(float(post_event_seconds), 0.0)

        self._lock = threading.Lock()
        self._worker = None
        self._active = False
        self._event_writer = None
        self._event_path = None
        self._event_paths = []
        self._events = []
        self._event_started_at = None
        self._frame_buffer = deque(
            maxlen=max(1, int(self.pre_event_seconds * self.video_fps) + 1)
        )
        self._frame_size = None
        self._event_sequence = 0
        self._interval_start_time = None
        self._interval_start_monotonic = None
        self._next_interval_deadline = None
        self._day_start_time = None
        self._day_start_monotonic = None
        self._next_day_deadline = None

    def start(self, monotonic_now=None, wall_time=None):
        with self._lock:
            if self._active:
                raise RuntimeError("summary generator is already running")

            self.output_directory.mkdir(parents=True, exist_ok=True)
            self._jobs = queue.Queue()
            self._active = True
            now = time.monotonic() if monotonic_now is None else monotonic_now
            wall_time = wall_time or datetime.now()
            self._interval_start_time = wall_time
            self._interval_start_monotonic = now
            self._day_start_time = wall_time
            self._day_start_monotonic = now
            self._next_interval_deadline = now + self.interval_seconds
            self._session = uuid4().hex[:10]
            self._seen = set()
            self._video_frames = 0
            self._clip_start = 0
            self._frame_buffer.clear()
            self._event_started_at = None
            self._next_day_deadline = now + self._seconds_to_midnight(wall_time)
            self._worker = threading.Thread(
                target=self._work,
                args=(self._jobs,),
                name="cctv-summary-writer",
                daemon=False,
            )
            self._worker.start()

    @staticmethod
    def _seconds_to_midnight(start):
        midnight = (start + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return midnight.timestamp() - start.timestamp()

    def _add_event(self, timestamp, description):
        stamp = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        key = (stamp, str(description))
        if key not in self._seen and key[1].lower().startswith(self.IMPORTANT_EVENT_PREFIXES):
            self._seen.add(key)
            self._events.append({"timestamp": stamp, "description": key[1]})
            return True
        return False

    def record_event(self, description, timestamp=None):
        with self._lock:
            if self._active:
                self._add_event(timestamp or datetime.now(), description)

    def process_frame(
        self,
        frame,
        motion_detected,
        timestamp,
        events=(),
        monotonic_now=None,
    ):
        with self._lock:
            if not self._active:
                return

            now = time.monotonic() if monotonic_now is None else monotonic_now
            self._advance_schedule(now)
            before = len(self._events)
            for description in events:
                self._add_event(timestamp, description)

            if len(self._events) > before:
                if self._event_started_at is None or now - self._event_started_at > self.post_event_seconds:
                    self._clip_start = self._video_frames
                self._event_started_at = now
            if self._event_started_at is not None and (
                now - self._event_started_at <= self.post_event_seconds
            ):
                self._ensure_event_writer(frame)
                for when, buffered in self._frame_buffer:
                    if now - when <= self.pre_event_seconds and buffered.shape == frame.shape:
                        self._event_writer.write(buffered)
                        self._video_frames += 1
                self._frame_buffer.clear()
                # Count only frames actually kept, excluding quiet-hour status cards.
                for event in self._events[before:]:
                    event["frame"] = self._video_frames
                    event["seek"] = max(self._clip_start, self._video_frames - int(5 * self.video_fps))
                self._event_writer.write(frame)
                self._video_frames += 1
            else:
                self._close_event_writer()
                self._frame_buffer.append((now, frame.copy()))

    def close(self, wait=False, timeout=None, monotonic_now=None, wall_time=None):
        with self._lock:
            if not self._active:
                return

            now = time.monotonic() if monotonic_now is None else monotonic_now
            wall_time = wall_time or datetime.now()
            self._advance_schedule(now)
            self._close_event_writer()
            has_data = bool(self._events or self._event_paths or self._frame_buffer)
            if now > self._interval_start_monotonic or has_data:
                self._queue_interval(
                    self._interval_start_time,
                    wall_time,
                    partial=True,
                )
            if now > self._day_start_monotonic or has_data:
                self._jobs.put({
                    "type": "session",
                    "session": self._session,
                    "start": self._day_start_time,
                    "end": wall_time,
                })
            self._frame_buffer.clear()
            self._active = False
            self._jobs.put(None)
            worker = self._worker

        if wait and worker is not None:
            worker.join(timeout=timeout)

    def _ensure_event_writer(self, frame):
        height, width = frame.shape[:2]
        frame_size = (width, height)
        if self._event_writer is not None and self._frame_size != frame_size:
            self._close_event_writer()

        if self._event_writer is None:
            self._event_sequence += 1
            event_directory = self.output_directory / ".event_segments"
            event_directory.mkdir(parents=True, exist_ok=True)
            self._event_path = event_directory / (
                f"event_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_"
                f"{self._event_sequence}.mp4"
            )
            self._event_writer = cv2.VideoWriter(
                str(self._event_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.video_fps,
                frame_size,
            )
            if not self._event_writer.isOpened():
                self._event_writer.release()
                self._event_writer = None
                raise RuntimeError(f"Could not create event video: {self._event_path}")
            self._frame_size = frame_size

    def _close_event_writer(self):
        if self._event_writer is None:
            return
        self._event_writer.release()
        if self._event_path and self._event_path.exists() and self._event_path.stat().st_size:
            self._event_paths.append(self._event_path)
        self._event_writer = None
        self._event_path = None
        self._frame_size = None

    def _advance_schedule(self, now):
        while now >= min(self._next_interval_deadline, self._next_day_deadline):
            boundary = min(self._next_interval_deadline, self._next_day_deadline)
            boundary_wall_time = datetime.fromtimestamp(
                self._interval_start_time.timestamp() + (boundary - self._interval_start_monotonic),
                tz=self._interval_start_time.tzinfo,
            )
            self._close_event_writer()
            # Unwritten pre-roll can supply context for an alert just after the hour.
            self._queue_interval(
                self._interval_start_time,
                boundary_wall_time,
                partial=boundary < self._next_interval_deadline,
            )

            if boundary >= self._next_day_deadline:
                self._frame_buffer.clear()
                self._jobs.put({
                    "type": "daily", "session": self._session,
                    "start": self._day_start_time,
                    "end": boundary_wall_time,
                })
                self._seen.clear()
                self._video_frames = 0
                self._clip_start = 0
                self._day_start_time = boundary_wall_time
                self._day_start_monotonic = boundary
                self._next_day_deadline = boundary + self._seconds_to_midnight(boundary_wall_time)

            self._interval_start_time = boundary_wall_time
            self._interval_start_monotonic = boundary
            self._next_interval_deadline = boundary + self.interval_seconds

    def _queue_interval(self, start, end, partial):
        self._jobs.put({
            "type": "interval",
            "start": start,
            "end": end,
            "partial": partial,
            "events": sorted(self._events, key=lambda event: event["timestamp"]),
            "session": self._session,
            "event_paths": self._event_paths,
        })
        self._events = []
        self._event_paths = []

    def _work(self, jobs):
        daily_outputs = []
        failed = False
        merger = VideoMerger()
        while True:
            job = jobs.get()
            if job is None:
                jobs.task_done()
                return

            try:
                if job["type"] == "interval":
                    output = self._write_interval(job, merger, daily_outputs)
                    daily_outputs.append(output)
                    self._notify(output)
                else:
                    intervals, daily_outputs = daily_outputs, []
                    incomplete, failed = failed, False
                    if incomplete:
                        raise RuntimeError("Final merge incomplete because an interval failed")
                    self._notify(self._write_final(job, intervals, merger))
            except Exception as exc:
                if job["type"] == "interval":
                    failed = True
                self._notify({
                    "type": "error",
                    "message": f"Summary generation failed: {exc}",
                })
            finally:
                jobs.task_done()

    def _write_pdf(self, **kwargs):
        target = kwargs["pdf_path"]
        pending = target.with_name("." + target.name)
        try:
            kwargs["pdf_path"] = pending
            generate_pdf_report(**kwargs)
            pending.replace(target)
            return True
        except Exception as exc:
            self._notify({"type": "error", "message": f"PDF export failed: {exc}"})
            return False
        finally:
            pending.unlink(missing_ok=True)

    @staticmethod
    def _frame_count(path):
        capture = cv2.VideoCapture(str(path))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count < 1 or not capture.read()[0]:
                raise OSError(f"Unreadable summary video: {path}")
            return count
        finally:
            capture.release()

    def _write_video(self, inputs, path, merger, start, end):
        pending = path.with_name("." + path.name)
        expected = sum(self._frame_count(source) for source in inputs)
        try:
            self._encode_video(inputs, pending, merger, start, end)
            actual = self._frame_count(pending)
            if inputs and actual != expected:
                raise OSError(f"Incomplete video: expected {expected} frames, got {actual}")
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)

    def _encode_video(self, inputs, pending, merger, start, end):
        if inputs:
            merger.merge_videos(inputs, pending)
        else:
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            for y, line in [(160, "No important event footage"),
                            (205, f"{start:%Y-%m-%d %H:%M:%S} - {end:%H:%M:%S}")]:
                cv2.putText(frame, line, (48, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (230, 230, 230), 2, cv2.LINE_AA)
            writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*"mp4v"),
                                     self.video_fps, (640, 360))
            try:
                if not writer.isOpened():
                    raise OSError(f"Cannot create {pending}")
                for _ in range(max(1, round(self.video_fps))):
                    writer.write(frame)
            finally:
                writer.release()

    def _write_interval(self, job, merger, previous):
        start = job["start"]
        end = job["end"]
        first = previous[0]["start"] if previous else start
        folder = self.output_directory / first.date().isoformat()
        folder.mkdir(parents=True, exist_ok=True)
        report_base = folder / f"summary_{first:%Y%m%d_%H%M%S}_{job['session']}"
        output_video = report_base.with_suffix(".mp4")
        has_events = bool(previous and previous[-1]["has_clips"])
        # A quiet interval must never replace real footage with a status card.
        if job["event_paths"] or not has_events:
            inputs = [output_video] if has_events else []
            inputs.extend(job["event_paths"])
            self._write_video(inputs, output_video, merger, first, end)

        report_pdf = report_base.with_suffix(".pdf")
        section = self._format_report(start, end, job["events"], job["partial"], output_video)
        sections = [item["text"] for item in previous] + [section]
        pdf_ready = self._write_pdf(
            pdf_path=report_pdf,
            title="CCTV Summary to Date",
            start_time=first.strftime("%Y-%m-%d %H:%M:%S"),
            end_time=end.strftime("%Y-%m-%d %H:%M:%S"),
            video_path=output_video,
            events=[event for item in previous for event in item["events"]] + job["events"],
            sections=sections,
        )

        for event_path in job["event_paths"]:
            event_path.unlink(missing_ok=True)

        return {
            "type": "interval",
            "start": first,
            "report_path": str(report_pdf) if pdf_ready else None,
            "video_path": str(output_video) if output_video else None,
            "partial": job["partial"],
            "text": section,
            "events": job["events"],
            "has_clips": has_events or bool(job["event_paths"]),
        }

    def _write_final(self, job, interval_outputs, merger):
        start = job["start"]
        # All interval results refer to the same cumulative file.
        running = Path(interval_outputs[-1]["video_path"])
        kind = job["type"]
        base = running.parent / f"{kind}_summary_{start:%Y%m%d_%H%M%S}_{job['session']}"
        output_video = base.with_suffix(".mp4")
        self._write_video([running], output_video, merger, start, job["end"])
        report_pdf = base.with_suffix(".pdf")
        sections = [output["text"].replace(str(output["video_path"]), str(output_video), 1) for output in interval_outputs]
        pdf_ready = self._write_pdf(
            pdf_path=report_pdf,
            title=f"{kind.title()} CCTV Security Summary Report",
            start_time=start.strftime("%Y-%m-%d %H:%M:%S"),
            end_time=job["end"].strftime("%Y-%m-%d %H:%M:%S"),
            events=[event for output in interval_outputs for event in output["events"]],
            video_path=output_video,
            sections=sections,
        )

        # Retire the running files only after the final video and report are saved.
        running.unlink(missing_ok=True)
        if pdf_ready:
            running.with_suffix(".pdf").unlink(missing_ok=True)

        return {
            "type": kind,
            "report_path": str(report_pdf) if pdf_ready else None,
            "video_path": str(output_video) if output_video else None,
            "interval_count": len(interval_outputs),
        }

    @staticmethod
    def _format_report(start, end, events, partial, video_path):
        title = "Partial CCTV interval summary" if partial else "CCTV interval summary"
        lines = [
            title,
            f"Period: {start:%Y-%m-%d %H:%M:%S} - {end:%Y-%m-%d %H:%M:%S}",
            f"Events recorded: {len(events)}",
        ]
        if video_path:
            lines.append(f"Event video: {video_path}")
        else:
            lines.append("Event video: none (no motion clips in this interval)")

        if events:
            lines.extend(("", "Event timeline:"))
            lines.extend(
                f"- {event['timestamp']}  {event['description']}"
                for event in events
            )
        else:
            lines.extend(("", "No important events were recorded."))
        return "\n".join(lines) + "\n"

    def _notify(self, result):
        if self.on_result is not None:
            self.on_result(result)
