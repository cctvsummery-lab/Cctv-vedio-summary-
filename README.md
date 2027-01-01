# CCTV Video Summary

## Desktop application

Run the single-camera desktop monitoring window:

```bash
python -m backend.app
```

The supplied CCTV artwork is used for the desktop window and shortcut icon.

The interface provides one live camera feed, a camera list, playback controls,
event status, and start/stop controls. The CCTV view shows the camera channel,
live date/time overlay, continuously updating system clock, and elapsed live
session timer. Object detection uses the existing YOLO model when available.

### Scheduled summaries

Monitoring saves an MP4 and a timestamped PDF report every hour from the
session start. Install ReportLab from `backend/requirements.txt` for PDF generation. Clips
cover accidents, unauthorized entry, illegal parking and group alerts with
up to ten seconds of surrounding footage. Motion alone is ignored. A one-second
status card is shown until the first event replaces it.

Local midnight closes the current interval and creates a daily summary.
Stopping, switching sources, ending non-looping playback or closing the app
finishes the remaining interval and creates a session summary. Restarting
creates a separate session. Each interval updates one running MP4 and PDF for the current session or day. Quiet intervals leave existing
event footage unchanged. The final video and report replace the running files. Completed sessions remain separate.

Open **Recordings**, choose the recording date and select **Final** to
download a merged video or report. Change the output folder in **Settings**
for the next session. The default is `Videos/CCTV Summaries` in your home folder.
Each recording date has its own `YYYY-MM-DD` subfolder containing the MP4 and PDF
for each session. The date comes from the start of the recorded period.

### Reviewing an event

Keep the desktop app open. In **Recordings**, choose **View report** and
click a blue camera timestamp in a new PDF. If the PDF viewer prompts you,
allow the link to `127.0.0.1:48761`. The desktop player comes forward and
starts up to five seconds before the alert. No confirmation page is served.
The original MP4 and PDF must remain together in the configured output folder.
This connection does not serve footage to the browser.

Alternatively, choose **Play summary** and select an alert in the event list.
Green marks show event positions in the shortened video. Click or drag the
timeline to seek, press Space to pause or resume, and press Escape to close.
Reports created before this update do not contain playback links.

### Illegal parking alerts

Start the live view, choose **Draw zone**, and click at least three points around
the no-parking area in the video. Choose **Save zone** to store it. A tracked car,
motorcycle, bus, or truck that remains stationary in that area for 15 seconds
raises an alert. Use **Undo point** while drawing or **Remove last** to edit the
saved zones. Zones are saved in
`backend/analysis/no_parking_zones.json`.

### Group-forming alerts

The live view highlights groups of three or more people who remain close
together, shows the current group count in the system status panel, and adds
group-forming events to Recent Events. Events are stored locally in
`backend/storage/cctv_events.db`.
The summary tests use `pypdf` to check the generated reports.
