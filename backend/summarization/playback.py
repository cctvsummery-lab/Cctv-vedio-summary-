"""Local handoff from a PDF timestamp to the desktop player."""

from datetime import datetime
import json
import re
import threading
from concurrent.futures import Future, TimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pypdf import PdfReader


HOST = "127.0.0.1"
PORT = 48761
LINK = re.compile(r"/play/((?:daily_|session_)?summary_\d{8}_\d{6}_[a-f0-9]{10})/(\d{1,8})")


def playback_url(stem, index):
    return f"http://{HOST}:{PORT}/play/{stem}/{index}"


def read_cues(video):
    report = video.with_suffix(".pdf")
    if not report.is_file():
        return []
    with report.open("rb") as stream:
        subject = PdfReader(stream).metadata.subject
    if not subject or not subject.startswith('{"vision_cues":'):
        return []
    cues = json.loads(subject)["vision_cues"]
    return [cue for cue in cues if isinstance(cue, dict)
            and isinstance(cue.get("seek"), int) and isinstance(cue.get("frame"), int)
            and 0 <= cue["seek"] <= cue["frame"]
            and isinstance(cue.get("timestamp"), str) and isinstance(cue.get("description"), str)]


def resolve_link(folder, route):
    match = LINK.fullmatch(route)
    if not match:
        return None
    stem, index = match.groups()
    root = Path(folder).resolve()
    # Older running PDFs can still refer to a now-finalized recording.
    names = [stem]
    if stem.startswith("summary_"):
        names.extend(["session_" + stem, "daily_" + stem])
    try:
        date = datetime.strptime(stem.split("summary_")[1][:8], "%Y%m%d").date()
    except ValueError:
        return None
    # Also support older recordings saved directly in the output directory.
    for directory in (root / date.isoformat(), root):
        for name in names:
            video = directory / (name + ".mp4")
            report = video.with_suffix(".pdf")
            if (video.is_file() and report.is_file() and video.resolve().parent == directory
                    and report.resolve().parent == directory and int(index) < len(read_cues(video))):
                return video, int(index)
    return None


def start_listener(folder, requests, port=PORT):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if (self.headers.get("Host") != f"{HOST}:{self.server.server_port}"
                    or self.headers.get("Sec-Fetch-Dest") not in (None, "document")
                    or self.headers.get("Sec-Purpose") == "prefetch"):
                self.send_error(403)
                return
            try:
                request = resolve_link(folder(), self.path)
            except Exception:
                request = None
            if not request:
                self.send_error(404, "Recording unavailable. Check the Vision CCTV output folder.")
                return
            # Acknowledge only after Tk has opened and sought the video.
            ready = Future()
            requests.put((*request, ready))
            try:
                ready.result(timeout=20)
            except TimeoutError:
                ready.cancel()
                self.send_error(503, "Vision CCTV is busy. Try the timestamp again.")
                return
            except Exception:
                self.send_error(500, "Could not open the video. Check the recording in Vision CCTV.")
                return
            # Leave the PDF in place instead of navigating to a confirmation page.
            self.send_response(204)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((HOST, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
