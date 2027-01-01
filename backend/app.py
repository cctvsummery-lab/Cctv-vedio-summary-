import csv
import queue
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.analysis.accident_detection import AccidentDetector
from backend.analysis.event_detection import EventDetector
from backend.analysis.group_detection import GroupDetector
from backend.analysis.illegal_parking import IllegalParkingDetector
from backend.analysis.motion_detection import MotionDetector
from backend.camera.stream import CameraStream
from backend.camera.pipeline import LiveReader, RecordingQueue
from backend.detection.yolo_detector import ObjectDetector
from backend.storage.database import GroupDatabase
from backend.summarization.segment_generator import SegmentGenerator
from backend.summarization.playback import start_listener
from backend.summary_player import SummaryPlayer
from backend.glass import GlassButton, glass_panel, standby

try:
    import winsound
except ImportError:
    winsound = None


COLORS = {
    "bg": "#080f20",
    "panel": "#111f36",
    "panel_light": "#182c47",
    "panel_hover": "#203956",
    "panel_active": "#25476a",
    "border": "#385273",
    "border_strong": "#486587",
    "text": "#f4f8ff",
    "text_soft": "#d3e4fa",
    "muted": "#a9bfd9",
    "accent": "#285dd1",
    "accent_hover": "#4486f3",
    "green": "#55dfc0",
    "green_bg": "#103e40",
    "red": "#f05970",
    "red_bg": "#411f35",
    "yellow": "#f59e0b",
    "yellow_bg": "#2d220e",
    "orange": "#fb923c",
    "cyan": "#75dcff",
    "purple": "#c084fc",
    "magenta": "#e879f9",
}

EVENT_TAG_STYLES = {
    "accident": ("ACCIDENT", COLORS["red"]),
    "illegal_parking": ("PARKING", COLORS["orange"]),
    "unauthorized_entry": ("ZONE", COLORS["magenta"]),
    "group_forming": ("GROUP", COLORS["cyan"]),
    "motion": ("MOTION", COLORS["yellow"]),
    "info": ("INFO", COLORS["muted"]),
    "error": ("ERROR", COLORS["red"]),
}

VEHICLE_CLASSES = {"car", "motorcycle", "motorbike", "bus", "truck", "bicycle"}


class StatusItem:
    def __init__(self, key, text="Waiting", fg=None):
        self.key = key
        self.text = text
        self.fg = fg or COLORS["text"]
        self.label_widget = None

    def configure(self, text=None, fg=None, **kwargs):
        if text is not None:
            self.text = str(text)
        if fg is not None:
            self.fg = fg
        if self.label_widget is not None:
            try:
                if self.label_widget.winfo_exists():
                    cfg = {}
                    if text is not None:
                        cfg["text"] = self.text
                    if fg is not None:
                        cfg["fg"] = self.fg
                    if cfg:
                        self.label_widget.configure(**cfg)
                else:
                    self.label_widget = None
            except Exception:
                self.label_widget = None

    def cget(self, option):
        if option in ("text",):
            return self.text
        if option in ("fg", "foreground"):
            return self.fg
        return ""

    def __getitem__(self, item):
        return self.cget(item)


class CCTVDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Vision CCTV Monitor")
        assets = Path(__file__).resolve().parent / "assets"
        self.icon_ico_path = assets / "cctv_icon.ico"
        if (assets / "cctv_icon.png").exists():
            icon_image = Image.open(assets / "cctv_icon.png").convert("RGBA")
            icon_image.thumbnail((256, 256), Image.Resampling.LANCZOS)
            self.icon_photo = ImageTk.PhotoImage(icon_image)
            self.root.iconphoto(True, self.icon_photo)
        if self.icon_ico_path.exists():
            try:
                self.root.iconbitmap(str(self.icon_ico_path))
            except tk.TclError:
                pass

        self.root.geometry("1460x900")
        self.root.minsize(1120, 680)
        self.root.configure(bg=COLORS["bg"])

        # Paths
        base_dir = Path(__file__).resolve().parent
        self.parking_zone_path = base_dir / "analysis" / "no_parking_zones.json"
        self.restricted_zone_path = base_dir / "analysis" / "restricted_zones_normalized.json"
        self.summary_settings_path = base_dir / "storage" / "summary_settings.json"
        self.group_database_path = base_dir / "storage" / "cctv_events.db"
        self.accident_model_path = (
            Path(__file__).resolve().parents[1]
            / "models"
            / "accident_yolo.pt"
        )

        # Settings
        self.summary_settings, self.settings_load_error = self._load_summary_settings()

        # Source state
        self.source_value = 0
        self.source_label_text = "Webcam 0 (Default)"
        self.source_kind = "camera"  # "camera" | "file" | "rtsp"
        self.camera = CameraStream(
            source=self.source_value,
            loop_video=self.summary_settings.get("loop_video", True),
        )

        # Detectors
        self.detector = None
        self.ai_available = False
        self.motion_detector = MotionDetector()
        self.parking_detector = IllegalParkingDetector(
            dwell_seconds=self.summary_settings.get("parking_dwell_seconds", 15),
            movement_fraction=self.summary_settings.get("parking_movement_fraction", 0.03),
            stale_track_seconds=3.0,
            overlap_threshold=0.30,
        )
        self.group_detector = GroupDetector(
            min_group_size=self.summary_settings.get("group_min_size", 2),
        )
        self.event_detector = EventDetector(zone_cooldown=10.0)
        self.accident_detector = AccidentDetector(
            sensitivity=self.summary_settings.get("accident_sensitivity", 1.0),
        )

        # System status values
        self.status_values = {
            "Connection": StatusItem("Connection", "Offline", COLORS["muted"]),
            "Resolution / FPS": StatusItem("Resolution / FPS", "Auto  •  -- FPS", COLORS["text"]),
            "AI engine": StatusItem("AI engine", "Ready", COLORS["text"]),
            "Motion": StatusItem("Motion", "Waiting", COLORS["muted"]),
            "Accidents": StatusItem("Accidents", "Monitoring", COLORS["green"]),
            "Zone entry": StatusItem("Zone entry", "Setup needed", COLORS["yellow"]),
            "Parking": StatusItem("Parking", "Setup needed", COLORS["yellow"]),
            "Groups": StatusItem("Groups", "Waiting", COLORS["muted"]),
            "Summary": StatusItem("Summary", "Waiting", COLORS["muted"]),
        }

        # Feature toggles & detection UI references
        self.enabled_features = {
            "accidents": True,
            "unauthorized": True,
            "parking": True,
            "groups": True,
            "motion": True,
        }
        self.detection_state_labels = {key: StatusItem(key) for key in self.enabled_features}
        self.detection_rows = {}

        # Database
        self.group_database = None
        self.group_database_error = None
        self.summary_recorder = None
        self._capture_thread = None
        self._summary_results = queue.SimpleQueue()
        self._pending_preview = deque(maxlen=1)
        self._live_reader = None

        # Zones
        self.no_parking_zones, self.zone_load_error = self._load_normalized_zones(
            self.parking_zone_path, "No Parking Zone"
        )
        self.restricted_zones, self.restricted_load_error = self._load_normalized_zones(
            self.restricted_zone_path, "Restricted Zone"
        )
        self.zone_mode = "parking"  # "parking" | "restricted"
        self.zone_points = []
        self.drawing_zone = False
        self.zones_lock = threading.Lock()

        # Runtime state
        self.running = False
        self.paused = False
        self.closing = False
        self.stream_started_at = None
        self.photo = None
        self.motion_streak = 0
        self.motion_active = False
        self.frame_size = None
        self.displayed_frame_size = None
        self.displayed_frame_offset = (0, 0)
        self.preview_crop = (0, 0, 1, 1)
        self.fill_preview = True
        self.latest_annotated_frame = None
        self.latest_frame_lock = threading.Lock()

        # Alert & Event log state
        self.active_tab = "Live"
        self.event_filter = "all"
        self.event_history = []  # list of (timestamp_str, category, message)
        self.session_counts = {
            "accident": 0,
            "illegal_parking": 0,
            "unauthorized_entry": 0,
            "group_forming": 0,
        }
        self._banner_clear_job = None
        self._last_beep_time = 0.0

        # Recordings navigation state
        self.current_recording_date_folder = None
        self._recording_folder_keys = {}
        self._selected_recording_folder = None
        self._selected_recording_path = None
        self._recording_file_filter = "all"
        self._folder_cards = {}
        self._file_cards = {}
        self._folder_grid_cols = 0
        self._big_folder_icon = None
        self._file_type_icons = {}
        self._analytics_filter = "all"
        self._analytics_donut_photo = None
        self._analytics_counts = {}
        self._analytics_events = []

        # Build UI
        self._configure_ttk_styles()
        self._build_layout()

        # Initialize DB
        try:
            self.group_database = GroupDatabase(db_path=str(self.group_database_path))
        except (OSError, sqlite3.Error) as exc:
            self.group_database_error = str(exc)
            self.root.after(
                300,
                lambda error=self.group_database_error: self._group_storage_failed(error),
            )

        self._refresh_zone_ui()
        self._refresh_detection_badges()
        self._refresh_kpi_cards()

        if self.zone_load_error:
            self.root.after(
                300,
                lambda error=self.zone_load_error: self._add_event(
                    f"Could not load no-parking zones: {error}", category="error"
                ),
            )
        if self.restricted_load_error:
            self.root.after(
                300,
                lambda error=self.restricted_load_error: self._add_event(
                    f"Could not load restricted zones: {error}", category="error"
                ),
            )
        if self.settings_load_error:
            self.root.after(
                300,
                lambda error=self.settings_load_error: self._add_event(
                    f"Could not load settings: {error}", category="error"
                ),
            )

        self._player = None
        self._play_requests = queue.SimpleQueue()
        self._listener = None
        try:
            self._listener = start_listener(
                lambda: self.summary_settings["output_directory"], self._play_requests
            )
            self.root.after(75, self._handle_play_requests)
        except OSError as exc:
            self._add_event(f"PDF playback links unavailable: {exc}", category="error")
        self.root.after(120, self._draw_placeholder)
        self.root.after(30, self._show_latest_preview)
        self.root.after(1000, self._tick_clock)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # Styling & Config Loading
    # ------------------------------------------------------------------

    def _configure_ttk_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Glass.Vertical.TScrollbar", background=COLORS["border_strong"],
                        troughcolor=COLORS["panel_light"], borderwidth=0,
                        arrowcolor=COLORS["muted"], arrowsize=11)
        style.configure(
            "CCTV.Treeview",
            background=COLORS["panel_light"],
            foreground=COLORS["text"],
            fieldbackground=COLORS["panel_light"],
            borderwidth=0,
            rowheight=28,
            font=("Segoe UI", 9),
        )
        style.configure(
            "CCTV.Treeview.Heading",
            background=COLORS["panel_hover"],
            foreground=COLORS["text_soft"],
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "CCTV.Treeview",
            background=[("selected", COLORS["panel_active"])],
            foreground=[("selected", COLORS["text"])],
        )

    def _load_normalized_zones(self, path, default_prefix):
        if not path.exists():
            return [], None

        try:
            with path.open("r", encoding="utf-8") as zone_file:
                zones = json.load(zone_file)
            if not isinstance(zones, list):
                raise ValueError("zone data must be a list")

            validated = []
            for index, zone in enumerate(zones, start=1):
                points = zone.get("points") if isinstance(zone, dict) else None
                if not isinstance(points, list) or len(points) < 3:
                    raise ValueError(f"zone {index} must have at least 3 points")

                normalized_points = []
                for point in points:
                    if not isinstance(point, (list, tuple)) or len(point) != 2:
                        raise ValueError(f"zone {index} has an invalid point")
                    x, y = float(point[0]), float(point[1])
                    if not 0 <= x <= 1 or not 0 <= y <= 1:
                        raise ValueError(f"zone {index} coordinates must be between 0 and 1")
                    normalized_points.append((x, y))

                validated.append({
                    "name": str(zone.get("name") or f"{default_prefix} {index}"),
                    "points": normalized_points,
                })
            return validated, None
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            return [], str(exc)

    def _load_summary_settings(self):
        settings = {
            "interval_minutes": 10,
            "interval_hours": 1,
            "daily_merge_enabled": True,
            "output_directory": str(Path.home() / "Videos" / "CCTV Summaries"),
            "parking_dwell_seconds": 15,
            "parking_movement_fraction": 0.03,
            "group_min_size": 2,
            "accident_sensitivity": 1.0,
            "detect_animals": True,
            "sound_alerts": True,
            "loop_video": True,
        }
        if not self.summary_settings_path.exists():
            return settings, None

        try:
            with self.summary_settings_path.open("r", encoding="utf-8") as settings_file:
                saved = json.load(settings_file)
            if not isinstance(saved, dict):
                raise ValueError("settings data must be an object")

            output_directory = saved.get("output_directory", settings["output_directory"])
            if not isinstance(output_directory, str) or not output_directory.strip():
                raise ValueError("summary output folder cannot be empty")

            settings["output_directory"] = output_directory.strip()

            dwell = saved.get("parking_dwell_seconds", 15)
            if isinstance(dwell, (int, float)) and not isinstance(dwell, bool) and 2 <= dwell <= 120:
                settings["parking_dwell_seconds"] = int(dwell)

            mov = saved.get("parking_movement_fraction", 0.03)
            if isinstance(mov, (int, float)) and not isinstance(mov, bool) and 0.005 <= mov <= 0.15:
                settings["parking_movement_fraction"] = float(mov)

            grp = saved.get("group_min_size", 2)
            if isinstance(grp, int) and not isinstance(grp, bool) and 2 <= grp <= 15:
                settings["group_min_size"] = grp

            sens = saved.get("accident_sensitivity", 1.0)
            if isinstance(sens, (int, float)) and not isinstance(sens, bool) and 0.5 <= sens <= 2.0:
                settings["accident_sensitivity"] = float(sens)

            interval_mins = saved.get("interval_minutes", settings["interval_minutes"])
            if (
                isinstance(interval_mins, int)
                and not isinstance(interval_mins, bool)
                and 1 <= interval_mins <= 1440
            ):
                settings["interval_minutes"] = interval_mins

            for key in ("detect_animals", "sound_alerts", "loop_video"):
                if isinstance(saved.get(key), bool):
                    settings[key] = saved[key]

            return settings, None
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            return settings, str(exc)

    # ------------------------------------------------------------------
    # Layout Construction
    # ------------------------------------------------------------------

    def _build_layout(self):
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()

        # Stacked content area for tabs
        self.content_area = tk.Frame(self.root, bg=COLORS["bg"])
        self.content_area.grid(row=1, column=0, sticky="nsew")
        self.content_area.grid_rowconfigure(0, weight=1)
        self.content_area.grid_columnconfigure(0, weight=1)

        self.live_page = tk.Frame(self.content_area, bg=COLORS["bg"])
        self.live_page.grid(row=0, column=0, sticky="nsew")
        self.live_page.grid_rowconfigure(0, weight=1)
        self.live_page.grid_rowconfigure(1, weight=0)
        self.live_page.grid_columnconfigure(0, weight=1)
        self.live_page.grid_columnconfigure(1, weight=0)

        self.camera_expanded = False
        self._preview_frame = None
        self.root.bind("<Escape>", self._restore_camera)
        self._build_video_panel(self.live_page)
        self._build_inspector(self.live_page)
        self._build_full_width_zones_bar(self.live_page)

        self.recordings_page = tk.Frame(self.content_area, bg=COLORS["bg"])
        self.recordings_page.grid(row=0, column=0, sticky="nsew")
        self._build_recordings_page(self.recordings_page)

        self.analytics_page = tk.Frame(self.content_area, bg=COLORS["bg"])
        self.analytics_page.grid(row=0, column=0, sticky="nsew")
        self._build_analytics_page(self.analytics_page)

        self.live_page.tkraise()
        self._build_status_bar()

    def _build_header(self):
        header = tk.Frame(self.root, bg=COLORS["panel"], height=54)
        header.grid(row=0, column=0, sticky="ew")
        header.pack_propagate(False)

        # Subtle bottom border
        tk.Frame(self.root, bg=COLORS["border"], height=1).place(
            in_=header, relx=0, rely=1.0, relwidth=1.0, anchor="sw"
        )

        brand = tk.Frame(header, bg=COLORS["panel"])
        brand.pack(side="left", padx=20)
        tk.Label(
            brand,
            text="VISION",
            bg=COLORS["accent"],
            fg="white",
            font=("Segoe UI", 9, "bold"),
            padx=8,
            pady=3,
        ).pack(side="left")
        tk.Label(
            brand,
            text="  CCTV AI MONITOR",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 11, "bold"),
        ).pack(side="left", padx=(6, 0))
        tk.Label(
            brand,
            text="  v2",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left", pady=(2, 0))

        # Navigation tabs
        nav = tk.Frame(header, bg=COLORS["panel"])
        nav.pack(side="left", padx=20)
        self.nav_buttons = {}
        for name in ("Live", "Recordings", "Analytics", "Settings"):
            cmd = (
                self._open_settings
                if name == "Settings"
                else lambda n=name: self._switch_tab(n)
            )
            btn = GlassButton(
                nav,
                text=name,
                command=cmd,
                bg=COLORS["accent"] if name == "Live" else COLORS["panel"],
                fg=COLORS["text"] if name == "Live" else COLORS["muted"],
                activebackground=COLORS["panel_hover"],
                activeforeground=COLORS["text"],
                relief="flat",
                bd=0,
                padx=13,
                font=("Segoe UI", 9, "bold" if name == "Live" else "normal"),
                cursor="hand2",
            )
            btn.pack(side="left", padx=3)
            self.nav_buttons[name] = btn

        # Right status pill
        account = tk.Frame(header, bg=COLORS["panel"])
        account.pack(side="right", padx=20)
        self.header_status_pill = tk.Label(
            account,
            text="●  SYSTEM READY",
            bg=COLORS["green_bg"],
            fg=COLORS["green"],
            font=("Segoe UI", 8, "bold"),
            padx=12,
            pady=5,
        )
        self.header_status_pill.pack(side="left")
        tk.Label(
            account,
            text="ADMIN",
            bg=COLORS["panel_light"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=5,
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        ).pack(side="left", padx=(10, 0))

    def _switch_tab(self, name):
        self.active_tab = name
        for tab_name, btn in self.nav_buttons.items():
            if tab_name == "Settings":
                continue
            active = tab_name == name
            btn.configure(
                fg=COLORS["text"] if active else COLORS["muted"],
                bg=COLORS["accent"] if active else COLORS["panel"],
                font=("Segoe UI", 9, "bold" if active else "normal"),
            )
        if name == "Live":
            self.live_page.tkraise()
        elif name == "Recordings":
            self._refresh_recordings_list()
            self.recordings_page.tkraise()
        elif name == "Analytics":
            self._refresh_analytics_page()
            self.analytics_page.tkraise()

    def _section_title(self, parent, text, pady=(7, 4)):
        tk.Label(
            parent,
            text=text,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=12, pady=pady)

    def _make_card(self, parent, padx=12, pady=(0, 5)):
        shell, card = glass_panel(parent, COLORS["panel_light"], padding=5, radius=12)
        shell.pack(fill="x", padx=padx, pady=pady)
        return card

    def _build_full_width_zones_bar(self, parent):
        shell, bar = glass_panel(parent, COLORS["panel"], padding=8)
        self.zone_panel = shell
        shell.grid(row=1, column=0, columnspan=2, sticky="ew", padx=10, pady=(0, 6))

        # Title & Mode selection (Left side)
        left_sec = tk.Frame(bar, bg=COLORS["panel"])
        left_sec.pack(side="left", padx=(14, 16), pady=8)

        tk.Label(
            left_sec,
            text="ZONE CONFIGURATION",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))

        mode_row = tk.Frame(left_sec, bg=COLORS["panel"])
        mode_row.pack(side="left")
        self.zone_mode_btns = {}
        for mode_key, text, accent in (
            ("parking", "No-Parking", COLORS["orange"]),
            ("restricted", "Restricted", COLORS["red"]),
        ):
            b = GlassButton(
                mode_row,
                text=text,
                command=lambda m=mode_key: self._set_zone_mode(m),
                bg=accent if mode_key == "parking" else COLORS["panel_hover"],
                fg="#0b111b" if mode_key == "parking" else COLORS["text_soft"],
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=12,
                pady=4,
                cursor="hand2",
            )
            b.pack(side="left", padx=2)
            self.zone_mode_btns[mode_key] = b

        # Status & Guidance text (Center section)
        mid_sec = tk.Frame(bar, bg=COLORS["panel"])
        mid_sec.pack(side="left", fill="x", expand=True, padx=12, pady=6)

        self.zone_count_label = tk.Label(
            mid_sec,
            text="Parking: 0 · Restricted: 0",
            bg=COLORS["panel"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.zone_count_label.pack(anchor="w")

        self.zone_action_label = tk.Label(
            mid_sec,
            text="Start video/camera, pick a zone type, then click Draw zone.",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.zone_action_label.pack(anchor="w", pady=(2, 0))

        # Action Buttons (Right side horizontally)
        actions = tk.Frame(bar, bg=COLORS["panel"])
        actions.pack(side="right", padx=12, pady=8)

        zone_actions = (
            ("Draw zone", self._start_zone_drawing, COLORS["accent"], "white"),
            ("Save zone", self._save_active_zone, COLORS["green"], "#071a14"),
            ("Undo point", self._undo_zone_point, COLORS["panel_hover"], COLORS["text"]),
            ("Cancel", self._cancel_zone_drawing, COLORS["panel_hover"], COLORS["text"]),
            ("Remove last", self._remove_last_zone, COLORS["panel_hover"], COLORS["text_soft"]),
            ("Clear all", self._clear_mode_zones, COLORS["red_bg"], COLORS["red"]),
        )
        for text, command, bg_col, fg_col in zone_actions:
            btn = GlassButton(
                actions,
                text=text,
                command=command,
                bg=bg_col,
                fg=fg_col,
                activebackground=COLORS["border_strong"],
                activeforeground="white",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=5,
                cursor="hand2",
            )
            btn.pack(side="left", padx=3)

    def _build_video_panel(self, parent):
        center = tk.Frame(parent, bg=COLORS["bg"])
        self.camera_panel = center
        center.grid(row=0, column=0, sticky="nsew", padx=(8, 4), pady=6)
        center.grid_rowconfigure(0, weight=1)
        center.grid_columnconfigure(0, weight=1)

        shell, feed = glass_panel(center, COLORS["panel"], padding=6)
        shell.grid(row=0, column=0, sticky="nsew")
        feed.pack_propagate(False)

        header = tk.Frame(feed, bg=COLORS["panel"], height=40)
        header.pack(fill="x")
        header.pack_propagate(False)
        identity = tk.Frame(header, bg=COLORS["panel"])
        self.feed_title_label = tk.Label(
            identity,
            text="CAMERA 01",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.feed_title_label.pack(side="left")
        self.feed_subtitle_label = tk.Label(
            identity,
            text="Webcam 0 (Default)  •  AI Monitoring",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.feed_subtitle_label.pack(side="left", padx=12)

        self.live_label = tk.Label(
            header,
            text="●  OFFLINE",
            bg=COLORS["panel_light"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
            padx=12,
            pady=4,
        )
        self.expand_camera = GlassButton(
            header, text="Expand view", font=("Segoe UI", 9, "bold"),
            bg=COLORS["panel_hover"], fg=COLORS["text"], activeforeground="white",
            cursor="hand2", pady=4, padx=12, command=self._toggle_camera_view,
        )
        self.expand_camera.pack(side="right", padx=(6, 10))
        self.preview_mode = GlassButton(
            header, text="Show full frame", font=("Segoe UI", 9, "bold"),
            bg=COLORS["panel_hover"], fg=COLORS["text"], activeforeground="white",
            cursor="hand2", pady=4, padx=10, command=self._toggle_preview_mode,
        )
        self.preview_mode.pack(side="right", padx=4)
        self.live_label.pack(side="right", padx=4)
        # Reserve the controls before allocating space for long source names.
        identity.pack(side="left", padx=12, pady=2, fill="x", expand=True)

        # Video container (Hero View - camera stands out front and center)
        video_container = tk.Frame(feed, bg="#000000")
        video_container.pack_propagate(False)
        self.video_label = tk.Label(video_container, bg="#000000", bd=0, anchor="center",
                                    padx=0, pady=0, highlightthickness=0)
        self.video_label.pack(fill="both", expand=True)
        self.video_label.bind("<Button-1>", self._add_zone_point)
        self.video_label.bind("<Configure>", self._on_video_resize)

        # Active alert banner (hidden until alert fires)
        self.alert_banner = tk.Frame(feed, bg=COLORS["red_bg"], height=36)
        self.alert_banner_label = tk.Label(
            self.alert_banner,
            text="",
            bg=COLORS["red_bg"],
            fg=COLORS["red"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=14,
        )
        self.alert_banner_label.pack(side="left", fill="x", expand=True)
        GlassButton(
            self.alert_banner,
            text="Dismiss",
            command=self._hide_alert_banner,
            bg=COLORS["red_bg"],
            fg=COLORS["text_soft"],
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            cursor="hand2",
        ).pack(side="right")

        footer = tk.Frame(feed, bg=COLORS["panel"], height=26)
        footer.pack(side="bottom", fill="x")
        footer.pack_propagate(False)
        video_container.pack(fill="both", expand=True, padx=2, pady=2)
        self.video_footer = footer
        self.feed_status = tk.Label(
            footer,
            text="Camera disconnected  •  Select Webcam, Video file, or RTSP URL",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            padx=16,
        )
        self.feed_status.pack(side="left")
        self.timestamp_label = tk.Label(
            footer,
            text=datetime.now().strftime("%d %b %Y  •  %H:%M:%S"),
            bg=COLORS["panel"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8),
            padx=16,
        )
        self.timestamp_label.pack(side="right")
        self.session_elapsed_label = tk.Label(
            footer,
            text="TIME  --:--:--",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Consolas", 8, "bold"),
            padx=10,
        )
        self.session_elapsed_label.pack(side="right")

    def _build_inspector(self, parent):
        shell, inspector = glass_panel(parent, COLORS["panel"], padding=8)
        self.inspector_panel = shell
        shell.grid(row=0, column=1, sticky="ns", padx=(4, 8), pady=6)
        inspector.configure(width=310)
        inspector.pack_propagate(False)
        parent.bind("<Configure>", lambda e: inspector.configure(width=max(302, min(364, e.width//4))))

        self.kpi_labels = {}

        # --- VIDEO SOURCE ---
        self._section_title(inspector, "VIDEO SOURCE", pady=(7, 4))
        sources = self._make_card(inspector)

        selected = tk.Frame(sources, bg=COLORS["panel_hover"], height=48)
        selected.pack(fill="x", padx=6, pady=(6, 6))
        selected.pack_propagate(False)
        tk.Frame(selected, bg=COLORS["accent"], width=3).pack(side="left", fill="y")
        info = tk.Frame(selected, bg=COLORS["panel_hover"])
        info.pack(side="left", fill="both", expand=True, padx=8, pady=6)
        self.source_title_label = tk.Label(
            info,
            text="CH 01 · Webcam",
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.source_title_label.pack(fill="x")
        self.source_sub_label = tk.Label(
            info,
            text="Camera index 0",
            bg=COLORS["panel_hover"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            anchor="w",
        )
        self.source_sub_label.pack(fill="x")
        self.source_dot = tk.Label(
            selected,
            text="●",
            bg=COLORS["panel_hover"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            padx=8,
        )
        self.source_dot.pack(side="right")

        src_btns = tk.Frame(sources, bg=COLORS["panel_light"])
        src_btns.pack(fill="x", padx=6, pady=(0, 6))
        for text, cmd in (
            ("Webcam", self._select_webcam),
            ("Video file", self._select_video_file),
            ("RTSP URL", self._select_rtsp_source),
        ):
            GlassButton(
                src_btns,
                text=text,
                command=cmd,
                bg=COLORS["panel_hover"],
                fg=COLORS["text_soft"],
                activebackground=COLORS["border_strong"],
                activeforeground="white",
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                pady=5,
                cursor="hand2",
            ).pack(side="left", expand=True, fill="x", padx=2)

        # --- PLAYBACK CONTROLS ---
        self._section_title(inspector, "LIVE CONTROLS")
        controls = self._make_card(inspector)

        self.start_button = GlassButton(
            controls,
            text="▶  Start live view",
            command=self._toggle_camera,
            bg=COLORS["accent"],
            fg="white",
            activebackground=COLORS["accent_hover"],
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            pady=8,
            cursor="hand2",
        )
        self.start_button.pack(fill="x", padx=8, pady=(8, 6))

        btn_row = tk.Frame(controls, bg=COLORS["panel_light"])
        btn_row.pack(fill="x", padx=8, pady=(0, 5))
        self.pause_button = GlassButton(
            btn_row,
            text="Pause",
            command=self._toggle_pause,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            activebackground=COLORS["border_strong"],
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 8),
            pady=6,
            cursor="hand2",
        )
        self.pause_button.pack(side="left", expand=True, fill="x", padx=(0, 2))
        GlassButton(
            btn_row,
            text="Snapshot",
            command=self._save_snapshot,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            activebackground=COLORS["border_strong"],
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 8),
            pady=6,
            cursor="hand2",
        ).pack(side="left", expand=True, fill="x", padx=(2, 0))

        # --- EVENT LOG ---
        log_hdr = tk.Frame(inspector, bg=COLORS["panel"])
        log_hdr.pack(fill="x", padx=12, pady=(7, 4))
        tk.Label(
            log_hdr,
            text="RECENT EVENTS",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        GlassButton(
            log_hdr,
            text="Clear",
            command=self._clear_event_log,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            relief="flat",
            font=("Segoe UI", 7),
            cursor="hand2",
        ).pack(side="right")
        GlassButton(
            log_hdr,
            text="CSV",
            command=self._export_events_csv,
            bg=COLORS["panel"],
            fg=COLORS["cyan"],
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side="right", padx=(0, 4))

        # Filter pills
        filter_row = tk.Frame(inspector, bg=COLORS["panel"])
        filter_row.pack(fill="x", padx=12, pady=(0, 4))
        self.filter_buttons = {}
        for f_key, f_lbl in (
            ("all", "All"),
            ("alerts", "Alerts"),
            ("parking", "Park"),
            ("zones", "Zone"),
            ("groups", "Group"),
        ):
            fb = GlassButton(
                filter_row,
                text=f_lbl,
                command=lambda fk=f_key: self._set_event_filter(fk),
                bg=COLORS["accent"] if f_key == "all" else COLORS["panel_light"],
                fg="white" if f_key == "all" else COLORS["muted"],
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                pady=3,
                cursor="hand2",
            )
            fb.pack(side="left", expand=True, fill="x", padx=1)
            self.filter_buttons[f_key] = fb

        event_card = tk.Frame(
            inspector,
            bg=COLORS["panel_light"],
            highlightthickness=1,
            highlightbackground=COLORS["border"],
        )
        event_card.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        self.event_list = tk.Text(
            event_card,
            bg=COLORS["panel_light"],
            fg=COLORS["text"],
            relief="flat",
            font=("Consolas", 8),
            width=1, height=1, spacing3=5,
            padx=9,
            pady=8,
            wrap="word",
            insertbackground=COLORS["text"],
        )
        ev_scroll = ttk.Scrollbar(event_card, command=self.event_list.yview, style="Glass.Vertical.TScrollbar")
        self.event_list.pack(side="left", fill="both", expand=True)

        def scroll_events(first, last):
            ev_scroll.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                ev_scroll.pack_forget()
            elif not ev_scroll.winfo_manager():
                ev_scroll.pack(side="right", fill="y", before=self.event_list)

        self.event_list.configure(yscrollcommand=scroll_events)

        self.event_list.tag_configure("time", foreground=COLORS["muted"])
        self.event_list.tag_configure("msg", foreground=COLORS["text_soft"])
        for cat, (_, color) in EVENT_TAG_STYLES.items():
            self.event_list.tag_configure(
                f"tag_{cat}", foreground=color, font=("Consolas", 8, "bold")
            )
        self.event_list.configure(state="disabled")
        self._add_event("System ready. Waiting for camera or video file.", category="info")

    def _build_recordings_page(self, parent):
        container = tk.Frame(parent, bg=COLORS["bg"])
        container.pack(fill="both", expand=True, padx=16, pady=12)

        top = tk.Frame(container, bg=COLORS["bg"])
        top.pack(fill="x", pady=(0, 14))
        tk.Label(
            top,
            text="Recordings",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 16, "bold"),
        ).pack(side="left")

        self.recordings_back_btn = GlassButton(
            top,
            text="Back to folders",
            command=self._nav_back_to_date_folders,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        )

        GlassButton(
            top,
            text="Open Folder",
            command=self._open_summary_folder,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        GlassButton(
            top,
            text="Video + PDF",
            command=self._download_both_summaries,
            bg=COLORS["cyan"],
            fg="#071a1c",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        GlassButton(
            top,
            text="Download Selected",
            command=self._download_selected_recording,
            bg=COLORS["green"],
            fg="#071a14",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        GlassButton(
            top,
            text="Open Selected",
            command=self._open_selected_recording,
            bg=COLORS["accent"],
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        GlassButton(
            top,
            text="Refresh",
            command=self._refresh_recordings_list,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        self.recordings_path_label = tk.Label(
            container,
            text=f"Folder: {self.summary_settings['output_directory']}",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.recordings_path_label.pack(fill="x", pady=(0, 10))

        shell, self.recordings_content_host = glass_panel(container, COLORS["panel"])
        shell.pack(fill="both", expand=True)

        # Big-icon Dated Folder grid view (shown at root level)
        self.recordings_folder_view = tk.Frame(
            self.recordings_content_host,
            bg=COLORS["panel"],
            highlightthickness=0,
            highlightbackground=COLORS["border"],
        )
        self.recordings_folder_canvas = tk.Canvas(
            self.recordings_folder_view,
            bg=COLORS["panel"],
            highlightthickness=0,
            bd=0,
        )
        self.recordings_folder_scrollbar = ttk.Scrollbar(
            self.recordings_folder_view,
            orient="vertical",
            style="Glass.Vertical.TScrollbar",
            command=self.recordings_folder_canvas.yview,
        )
        self.recordings_folder_canvas.configure(
            yscrollcommand=self.recordings_folder_scrollbar.set
        )
        self.recordings_folder_scrollbar.pack(side="right", fill="y")
        self.recordings_folder_canvas.pack(side="left", fill="both", expand=True)

        self.recordings_folder_inner = tk.Frame(
            self.recordings_folder_canvas,
            bg=COLORS["panel"],
        )
        self._recordings_canvas_window = self.recordings_folder_canvas.create_window(
            (0, 0),
            window=self.recordings_folder_inner,
            anchor="nw",
        )
        self.recordings_folder_inner.bind(
            "<Configure>",
            lambda _e: self.recordings_folder_canvas.configure(
                scrollregion=self.recordings_folder_canvas.bbox("all")
            ),
        )
        self.recordings_folder_canvas.bind(
            "<Configure>", self._on_recordings_folder_canvas_resize
        )
        self.recordings_folder_canvas.bind(
            "<MouseWheel>",
            lambda e: self.recordings_folder_canvas.yview_scroll(
                int(-1 * (e.delta / 120)), "units"
            ),
        )

        # Files card list view (shown inside a selected dated folder)
        self.recordings_files_view = tk.Frame(
            self.recordings_content_host,
            bg=COLORS["panel"],
            highlightthickness=0,
            highlightbackground=COLORS["border"],
        )
        self.recordings_filter_bar = tk.Frame(
            self.recordings_files_view,
            bg=COLORS["panel_light"],
            padx=14,
            pady=10,
        )
        self.recordings_filter_bar.pack(fill="x")
        tk.Frame(self.recordings_files_view, bg=COLORS["border"], height=1).pack(fill="x")

        files_body = tk.Frame(self.recordings_files_view, bg=COLORS["panel"])
        files_body.pack(fill="both", expand=True)

        self.recordings_files_canvas = tk.Canvas(
            files_body,
            bg=COLORS["panel"],
            highlightthickness=0,
            bd=0,
        )
        self.recordings_files_scrollbar = ttk.Scrollbar(
            files_body,
            orient="vertical",
            style="Glass.Vertical.TScrollbar",
            command=self.recordings_files_canvas.yview,
        )
        self.recordings_files_canvas.configure(
            yscrollcommand=self.recordings_files_scrollbar.set
        )
        self.recordings_files_scrollbar.pack(side="right", fill="y")
        self.recordings_files_canvas.pack(side="left", fill="both", expand=True)

        self.recordings_files_inner = tk.Frame(
            self.recordings_files_canvas,
            bg=COLORS["panel"],
        )
        self._recordings_files_window = self.recordings_files_canvas.create_window(
            (0, 0),
            window=self.recordings_files_inner,
            anchor="nw",
        )
        self.recordings_files_inner.bind(
            "<Configure>",
            lambda _e: self.recordings_files_canvas.configure(
                scrollregion=self.recordings_files_canvas.bbox("all")
            ),
        )
        self.recordings_files_canvas.bind(
            "<Configure>",
            lambda e: self.recordings_files_canvas.itemconfigure(
                self._recordings_files_window, width=e.width
            ),
        )
        self.recordings_files_canvas.bind(
            "<MouseWheel>",
            lambda e: self.recordings_files_canvas.yview_scroll(
                int(-1 * (e.delta / 120)), "units"
            ),
        )

        self._recording_paths = {}
        self._big_folder_icon = self._create_big_folder_icon(size=(76, 62))
        self._file_type_icons = {
            kind: self._create_file_type_icon(kind, size=(44, 44))
            for kind in ("video", "pdf", "text", "image", "other")
        }

    def _build_analytics_page(self, parent):
        container = tk.Frame(parent, bg=COLORS["bg"])
        container.pack(fill="both", expand=True, padx=16, pady=12)

        top = tk.Frame(container, bg=COLORS["bg"])
        top.pack(fill="x", pady=(0, 14))
        title_box = tk.Frame(top, bg=COLORS["bg"])
        title_box.pack(side="left")
        tk.Label(
            title_box,
            text="Security Analytics Dashboard",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 16, "bold"),
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            title_box,
            text="Recorded incident metrics, category distribution, and searchable event history",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            anchor="w",
        ).pack(anchor="w", pady=(2, 0))

        GlassButton(
            top,
            text="Export All CSV",
            command=self._export_db_csv,
            bg=COLORS["accent"],
            fg="white",
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right", padx=(6, 0))
        GlassButton(
            top,
            text="Refresh",
            command=self._refresh_analytics_page,
            bg=COLORS["panel_hover"],
            fg=COLORS["text"],
            relief="flat",
            font=("Segoe UI", 9),
            padx=14,
            pady=6,
            cursor="hand2",
        ).pack(side="right")

        # KPI Row (Total + 4 detector categories)
        kpi_row = tk.Frame(container, bg=COLORS["bg"])
        kpi_row.pack(fill="x", pady=(0, 8))
        self.analytics_kpis = {}
        self.analytics_kpi_subs = {}
        for key, label, color in (
            ("total", "Total Incidents", COLORS["accent"]),
            ("accident", "Total Accidents", COLORS["red"]),
            ("illegal_parking", "Illegal Parking", COLORS["orange"]),
            ("unauthorized_entry", "Unauthorized Entries", COLORS["magenta"]),
            ("group_forming", "Group Events", COLORS["cyan"]),
        ):
            shell, card = glass_panel(kpi_row, COLORS["panel"], padding=6)
            shell.pack(side="left", expand=True, fill="x", padx=4)
            tk.Frame(card, bg=color, height=3).pack(fill="x")
            tk.Label(
                card,
                text=label.upper(),
                bg=COLORS["panel"],
                fg=COLORS["muted"],
                font=("Segoe UI", 8, "bold"),
                anchor="w",
            ).pack(fill="x", padx=14, pady=(10, 2))
            val = tk.Label(
                card,
                text="0",
                bg=COLORS["panel"],
                fg=color,
                font=("Segoe UI", 22, "bold"),
                anchor="w",
            )
            val.pack(fill="x", padx=14)
            sub = tk.Label(
                card,
                text="0% of total" if key != "total" else "All categories",
                bg=COLORS["panel"],
                fg=COLORS["text_soft"],
                font=("Segoe UI", 8),
                anchor="w",
            )
            sub.pack(fill="x", padx=14, pady=(2, 10))
            self.analytics_kpis[key] = val
            self.analytics_kpi_subs[key] = sub

        # Two-column charts row
        charts_row = tk.Frame(container, bg=COLORS["bg"])
        charts_row.pack(fill="x", pady=(0, 8))
        charts_row.grid_columnconfigure(0, weight=3, uniform="chart_col")
        charts_row.grid_columnconfigure(1, weight=2, uniform="chart_col")

        # Left: Horizontal bar distribution chart
        shell, bar_card = glass_panel(charts_row, COLORS["panel"], padding=6)
        shell.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        tk.Label(
            bar_card,
            text="EVENT DISTRIBUTION (ALL RECORDED HISTORY)",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(12, 6))
        self.analytics_canvas = tk.Canvas(
            bar_card, bg=COLORS["panel"], height=144, highlightthickness=0
        )
        self.analytics_canvas.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self.analytics_canvas.bind("<Configure>", lambda _e: self._draw_analytics_charts())

        # Right: Donut share + legend
        shell, donut_card = glass_panel(charts_row, COLORS["panel"], padding=6)
        shell.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(
            donut_card,
            text="CATEGORY SHARE BREAKDOWN",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(12, 6))
        donut_body = tk.Frame(donut_card, bg=COLORS["panel"])
        donut_body.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self.analytics_donut_label = tk.Label(donut_body, bg=COLORS["panel"])
        self.analytics_donut_label.pack(side="left", padx=(0, 14))
        self.analytics_legend_frame = tk.Frame(donut_body, bg=COLORS["panel"])
        self.analytics_legend_frame.pack(side="left", fill="both", expand=True)

        # History table with filter bar
        shell, table_card = glass_panel(container, COLORS["panel"], padding=6)
        shell.pack(fill="both", expand=True)

        self.analytics_filter_bar = tk.Frame(
            table_card,
            bg=COLORS["panel_light"],
            padx=12,
            pady=8,
        )
        self.analytics_filter_bar.pack(fill="x")
        tk.Frame(table_card, bg=COLORS["border"], height=1).pack(fill="x")

        tree_wrap = tk.Frame(table_card, bg=COLORS["panel"])
        tree_wrap.pack(fill="both", expand=True)

        cols = ("timestamp", "type", "severity", "title", "zone", "details")
        self.analytics_tree = ttk.Treeview(
            tree_wrap, columns=cols, show="headings", style="CCTV.Treeview"
        )
        analytics_scroll = ttk.Scrollbar(
            tree_wrap, orient="vertical", style="Glass.Vertical.TScrollbar", command=self.analytics_tree.yview
        )
        self.analytics_tree.configure(yscrollcommand=analytics_scroll.set)
        for col, title, width in (
            ("timestamp", "Timestamp", 160),
            ("type", "Type", 150),
            ("severity", "Severity", 95),
            ("title", "Title", 200),
            ("zone", "Zone", 150),
            ("details", "Details", 380),
        ):
            self.analytics_tree.heading(col, text=title, anchor="w")
            self.analytics_tree.column(col, width=width, anchor="w")

        self.analytics_tree.tag_configure("accident", foreground=COLORS["red"])
        self.analytics_tree.tag_configure("illegal_parking", foreground=COLORS["orange"])
        self.analytics_tree.tag_configure("unauthorized_entry", foreground=COLORS["magenta"])
        self.analytics_tree.tag_configure("group_forming", foreground=COLORS["cyan"])

        analytics_scroll.pack(side="right", fill="y")
        self.analytics_tree.pack(side="left", fill="both", expand=True, padx=1, pady=1)

    def _build_status_bar(self):
        status = tk.Frame(self.root, bg=COLORS["panel"], height=28)
        status.grid(row=2, column=0, sticky="ew")
        status.pack_propagate(False)
        tk.Label(
            status,
            text="●  SYSTEM OPERATIONAL",
            bg=COLORS["panel"],
            fg=COLORS["green"],
            font=("Segoe UI", 8, "bold"),
            padx=14,
        ).pack(side="left")
        self.status_bar_detectors = tk.Label(
            status,
            text="Detectors: Accident • Zone (Person/Animal) • Parking • Group • Motion",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 7),
            padx=10,
        )
        self.status_bar_detectors.pack(side="left")
        self.clock_label = tk.Label(
            status,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["text_soft"],
            font=("Consolas", 8, "bold"),
            padx=14,
        )
        self.clock_label.pack(side="right")

    # ------------------------------------------------------------------
    # Video Sources & Controls
    # ------------------------------------------------------------------

    def _set_source(self, source_value, label_text, subtitle, kind):
        was_running = self.running
        if was_running:
            self._stop_stream()

        self.source_value = source_value
        self.source_label_text = label_text
        self.source_kind = kind
        self.camera = CameraStream(
            source=self.source_value,
            loop_video=self.summary_settings.get("loop_video", True),
        )
        self.source_title_label.configure(text=label_text)
        self.source_sub_label.configure(text=subtitle)
        self.feed_subtitle_label.configure(text=f"{label_text}  •  {subtitle}")
        self._add_event(f"Source switched to {label_text}.", category="info")

        if was_running:
            self._start_stream()

    def _select_webcam(self):
        self._set_source(0, "CH 01 · Webcam", "Camera index 0", "camera")

    def _select_video_file(self):
        file_path = filedialog.askopenfilename(
            parent=self.root,
            title="Select CCTV Video File",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return
        name = Path(file_path).name
        self._set_source(file_path, f"FILE · {name[:20]}", name, "file")
        if not self.running:
            self._start_stream()

    def _select_rtsp_source(self):
        url = simpledialog.askstring(
            "RTSP / IP Camera URL",
            "Enter RTSP or HTTP stream URL (e.g., rtsp://user:pass@ip:554/stream):",
            parent=self.root,
        )
        if not url or not url.strip():
            return
        url = url.strip()
        self._set_source(url, "IP · RTSP Stream", url[:34], "rtsp")

    def _save_snapshot(self):
        with self.latest_frame_lock:
            frame = None if self.latest_annotated_frame is None else self.latest_annotated_frame.copy()
        if frame is None:
            messagebox.showinfo(
                "No frame available",
                "Start the camera or a video file before taking a snapshot.",
                parent=self.root,
            )
            return
        out_dir = Path(self.summary_settings["output_directory"]) / "snapshots"
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            out_path = out_dir / filename
            cv2.imwrite(str(out_path), frame)
            self._add_event(f"Snapshot saved: {out_path.name}", category="info")
        except OSError as exc:
            self._add_event(f"Snapshot failed: {exc}", category="error")

    def _toggle_feature(self, key):
        self.enabled_features[key] = not self.enabled_features[key]
        self._refresh_detection_badges()
        state = "enabled" if self.enabled_features[key] else "paused"
        self._add_event(f"Module '{key}' {state}.", category="info")

    def _refresh_detection_badges(self):
        def _set(key, text, color):
            lbl = self.detection_state_labels.get(key)
            if lbl:
                lbl.configure(text=text, fg=color)
            _, title_lbl = self.detection_rows.get(key, (None, None))
            if title_lbl:
                title_lbl.configure(
                    fg=COLORS["text_soft"] if self.enabled_features.get(key) else COLORS["muted"]
                )

        if not self.enabled_features["accidents"]:
            _set("accidents", "Off", COLORS["muted"])
        elif self.running and not self.ai_available:
            _set("accidents", "No AI", COLORS["yellow"])
        else:
            _set("accidents", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["unauthorized"]:
            _set("unauthorized", "Off", COLORS["muted"])
        elif not self.restricted_zones:
            _set("unauthorized", "Draw zone", COLORS["yellow"])
        elif self.running and not self.ai_available:
            _set("unauthorized", "No AI", COLORS["yellow"])
        else:
            _set("unauthorized", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["parking"]:
            _set("parking", "Off", COLORS["muted"])
        elif not self.no_parking_zones:
            _set("parking", "Draw zone", COLORS["yellow"])
        elif self.running and not self.ai_available:
            _set("parking", "No AI", COLORS["yellow"])
        else:
            _set("parking", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["groups"]:
            _set("groups", "Off", COLORS["muted"])
        elif self.running and not self.ai_available:
            _set("groups", "No AI", COLORS["yellow"])
        else:
            _set("groups", "Active" if self.running else "Ready", COLORS["green"])

        if not self.enabled_features["motion"]:
            _set("motion", "Off", COLORS["muted"])
        else:
            _set("motion", "Active" if self.running else "Ready", COLORS["green"])

    # ------------------------------------------------------------------
    # Settings Dialog (Summary + Detection Thresholds)
    # ------------------------------------------------------------------

    def _open_settings(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("CCTV Settings")
        dialog.configure(bg=COLORS["bg"])
        dialog.minsize(620, 0)
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        tk.Label(
            dialog,
            text="CCTV & Detection Settings",
            bg=COLORS["bg"],
            fg=COLORS["text"],
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w", padx=24, pady=(18, 2))
        tk.Label(
            dialog,
            text="Configure summary schedule and AI detection thresholds.",
            bg=COLORS["bg"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(anchor="w", padx=24, pady=(0, 12))

        # Summary card
        shell, form = glass_panel(dialog, COLORS["panel"], padding=6)
        shell.pack(fill="x", padx=24, pady=(0, 10))
        tk.Label(
            form, text="SUMMARY SCHEDULE", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
        ).pack(anchor="w", padx=16, pady=(10, 4))

        tk.Label(
            form, text="Interval summaries merge automatically at midnight or when monitoring stops.",
            wraplength=520, justify="left", bg=COLORS["panel"], fg=COLORS["text"],
        ).pack(anchor="w", padx=16, pady=(6, 4))

        interval_row = tk.Frame(form, bg=COLORS["panel"])
        interval_row.pack(fill="x", padx=16, pady=(2, 6))
        tk.Label(
            interval_row, text="Summary interval (minutes):",
            bg=COLORS["panel"], fg=COLORS["text_soft"], font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        interval_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("interval_minutes", 10))
        )
        tk.Entry(
            interval_row, textvariable=interval_var, width=6,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            insertbackground=COLORS["text"], relief="flat", font=("Segoe UI", 9),
        ).pack(side="right", ipady=3)

        tk.Label(
            form, text="Output folder", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=16, pady=(4, 2))
        output_row = tk.Frame(form, bg=COLORS["panel"])
        output_row.pack(fill="x", padx=16, pady=(0, 8))
        output_var = tk.StringVar(master=dialog, value=self.summary_settings["output_directory"])
        tk.Entry(
            output_row, textvariable=output_var, bg=COLORS["panel_light"],
            fg=COLORS["text"], insertbackground=COLORS["text"], relief="flat", font=("Segoe UI", 8),
        ).pack(side="left", fill="x", expand=True, ipady=4)
        GlassButton(
            output_row, text="Browse",
            command=lambda: self._choose_summary_folder(output_var, dialog),
            bg=COLORS["panel_hover"], fg=COLORS["text"], relief="flat",
            font=("Segoe UI", 8, "bold"), padx=10, pady=4, cursor="hand2",
        ).pack(side="left", padx=(6, 0))

        # Detection settings card
        shell, det_form = glass_panel(dialog, COLORS["panel"], padding=6)
        shell.pack(fill="x", padx=24, pady=(0, 10))
        tk.Label(
            det_form, text="DETECTION THRESHOLDS", bg=COLORS["panel"], fg=COLORS["muted"],
            font=("Segoe UI", 7, "bold"),
        ).pack(anchor="w", padx=16, pady=(10, 4))

        dwell_row = tk.Frame(det_form, bg=COLORS["panel"])
        dwell_row.pack(fill="x", padx=16, pady=3)
        tk.Label(
            dwell_row, text="Illegal parking dwell time (seconds)", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 8),
        ).pack(side="left")
        dwell_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("parking_dwell_seconds", 15))
        )
        tk.Spinbox(
            dwell_row, from_=2, to=120, width=6, textvariable=dwell_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 8),
        ).pack(side="right")

        grp_row = tk.Frame(det_form, bg=COLORS["panel"])
        grp_row.pack(fill="x", padx=16, pady=3)
        tk.Label(
            grp_row, text="Minimum people for group alert", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 8),
        ).pack(side="left")
        grp_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("group_min_size", 2))
        )
        tk.Spinbox(
            grp_row, from_=2, to=15, width=6, textvariable=grp_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 8),
        ).pack(side="right")

        sens_row = tk.Frame(det_form, bg=COLORS["panel"])
        sens_row.pack(fill="x", padx=16, pady=3)
        tk.Label(
            sens_row, text="Accident detection sensitivity (0.5 - 2.0)", bg=COLORS["panel"],
            fg=COLORS["text"], font=("Segoe UI", 8),
        ).pack(side="left")
        sens_var = tk.StringVar(
            master=dialog, value=str(self.summary_settings.get("accident_sensitivity", 1.0))
        )
        tk.Spinbox(
            sens_row, from_=0.5, to=2.0, increment=0.1, width=6, textvariable=sens_var,
            bg=COLORS["panel_light"], fg=COLORS["text"],
            buttonbackground=COLORS["panel_hover"], relief="flat", font=("Segoe UI", 8),
        ).pack(side="right")

        animals_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings.get("detect_animals", True)
        )
        tk.Checkbutton(
            det_form, text="Detect animals entering restricted zones (dog, cat, cow, etc.)",
            variable=animals_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 8),
        ).pack(anchor="w", padx=14, pady=2)

        sound_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings.get("sound_alerts", True)
        )
        tk.Checkbutton(
            det_form, text="Play audible alert beep for critical events",
            variable=sound_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 8),
        ).pack(anchor="w", padx=14, pady=2)

        loop_var = tk.BooleanVar(
            master=dialog, value=self.summary_settings.get("loop_video", True)
        )
        tk.Checkbutton(
            det_form, text="Loop video files automatically",
            variable=loop_var, bg=COLORS["panel"], fg=COLORS["text"],
            activebackground=COLORS["panel"], activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_light"], font=("Segoe UI", 8),
        ).pack(anchor="w", padx=14, pady=(2, 8))

        buttons = tk.Frame(dialog, bg=COLORS["bg"])
        buttons.pack(fill="x", padx=24, pady=(0, 18))
        GlassButton(
            buttons, text="Cancel", command=dialog.destroy,
            bg=COLORS["panel_hover"], fg=COLORS["text"],
            activebackground=COLORS["border"], relief="flat",
            font=("Segoe UI", 9), padx=16, pady=8, cursor="hand2",
        ).pack(side="right", padx=(8, 0))
        GlassButton(
            buttons, text="Save settings",
            command=lambda: self._save_summary_settings(
                dialog, output_var, interval_var,
                dwell_var, grp_var, sens_var, animals_var, sound_var, loop_var,
            ),
            bg=COLORS["accent"], fg="white",
            activebackground=COLORS["accent_hover"], relief="flat",
            font=("Segoe UI", 9, "bold"), padx=18, pady=8, cursor="hand2",
        ).pack(side="right")

    def _choose_summary_folder(self, output_var, parent):
        folder = filedialog.askdirectory(
            parent=parent,
            initialdir=output_var.get() or str(Path.home()),
            title="Choose summary output folder",
        )
        if folder:
            output_var.set(folder)

    def _save_summary_settings(
        self, dialog, output_var, interval_var,
        dwell_var, grp_var, sens_var, animals_var, sound_var, loop_var,
    ):
        try:
            output_directory = str(Path(output_var.get()).expanduser().resolve())
            interval_minutes = int(interval_var.get())
            dwell_seconds = int(dwell_var.get())
            group_min_size = int(grp_var.get())
            accident_sensitivity = float(sens_var.get())

            if not output_var.get().strip():
                raise ValueError("Choose an output folder.")
            if not 1 <= interval_minutes <= 1440:
                raise ValueError("Summary interval must be between 1 and 1440 minutes.")
            if not 2 <= dwell_seconds <= 120:
                raise ValueError("Parking dwell time must be between 2 and 120 seconds.")
            if not 2 <= group_min_size <= 15:
                raise ValueError("Group min size must be between 2 and 15 people.")
            if not 0.5 <= accident_sensitivity <= 2.0:
                raise ValueError("Accident sensitivity must be between 0.5 and 2.0.")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=dialog)
            return

        settings = {
            "interval_minutes": interval_minutes,
            "interval_hours": 1,
            "daily_merge_enabled": True,
            "output_directory": output_directory,
            "parking_dwell_seconds": dwell_seconds,
            "parking_movement_fraction": self.summary_settings.get("parking_movement_fraction", 0.03),
            "group_min_size": group_min_size,
            "accident_sensitivity": round(accident_sensitivity, 2),
            "detect_animals": animals_var.get(),
            "sound_alerts": sound_var.get(),
            "loop_video": loop_var.get(),
        }
        try:
            self.summary_settings_path.parent.mkdir(parents=True, exist_ok=True)
            with self.summary_settings_path.open("w", encoding="utf-8") as settings_file:
                json.dump(settings, settings_file, indent=2)
        except OSError as exc:
            messagebox.showerror("Could not save settings", str(exc))
            return

        self.summary_settings = settings
        self.settings_load_error = None
        self.parking_detector.set_dwell_seconds(dwell_seconds)
        self.group_detector.min_group_size = group_min_size
        self.accident_detector.set_sensitivity(accident_sensitivity)
        self.camera.loop_video = settings["loop_video"]
        self._refresh_zone_ui()
        self._add_event(
            f"Settings saved (parking dwell: {dwell_seconds}s, group: {group_min_size}+, "
            f"animals: {'on' if settings['detect_animals'] else 'off'}).",
            category="info",
        )
        dialog.destroy()

    # ------------------------------------------------------------------
    # Unified Zone Drawing (No-Parking & Restricted)
    # ------------------------------------------------------------------

    def _set_zone_mode(self, mode):
        self.zone_mode = mode
        with self.zones_lock:
            self.drawing_zone = False
            self.zone_points.clear()
        self.video_label.configure(cursor="")
        for key, btn in self.zone_mode_btns.items():
            if key == mode:
                col = COLORS["orange"] if key == "parking" else COLORS["red"]
                btn.configure(bg=col, fg="#0b111b")
            else:
                btn.configure(bg=COLORS["panel_hover"], fg=COLORS["text_soft"])
        label = "No-Parking (vehicles)" if mode == "parking" else "Restricted (person/animal)"
        self.zone_action_label.configure(
            text=f"Selected mode: {label}. Click Draw zone.",
            fg=COLORS["text_soft"],
        )

    def _refresh_zone_ui(self):
        p_count = len(self.no_parking_zones)
        r_count = len(self.restricted_zones)
        dwell = self.summary_settings.get("parking_dwell_seconds", 15)
        self.zone_count_label.configure(
            text=f"Parking: {p_count} ({dwell}s)  •  Restricted: {r_count}",
            fg=COLORS["text"] if (p_count or r_count) else COLORS["yellow"],
        )
        if p_count:
            state = (
                "No AI" if (self.running and not self.ai_available)
                else "Monitoring" if self.running else "Ready"
            )
            color = COLORS["yellow"] if state == "No AI" else COLORS["green"]
        else:
            state, color = "Setup needed", COLORS["yellow"]
        self.status_values["Parking"].configure(text=state, fg=color)

        if r_count:
            r_state = (
                "No AI" if (self.running and not self.ai_available)
                else "Monitoring" if self.running else "Ready"
            )
            r_color = COLORS["yellow"] if r_state == "No AI" else COLORS["green"]
        else:
            r_state, r_color = "Setup needed", COLORS["yellow"]
        self.status_values["Zone entry"].configure(text=r_state, fg=r_color)
        self._refresh_detection_badges()

    def _start_zone_drawing(self):
        if not self.running or self.frame_size is None:
            self.zone_action_label.configure(
                text="Start live view or open a video file before drawing a zone.",
                fg=COLORS["yellow"],
            )
            return

        with self.zones_lock:
            self.drawing_zone = True
            self.zone_points.clear()
        self.video_label.configure(cursor="crosshair")
        kind = "no-parking" if self.zone_mode == "parking" else "restricted"
        self.zone_action_label.configure(
            text=f"Click 3+ points around the {kind} area, then press Save zone.",
            fg=COLORS["accent"],
        )

    def _add_zone_point(self, event):
        if not self.drawing_zone or self.frame_size is None:
            return
        if self.displayed_frame_size is None:
            return

        image_width, image_height = self.displayed_frame_size
        offset_x, offset_y = self.displayed_frame_offset
        x = event.x - offset_x
        y = event.y - offset_y
        if not 0 <= x < image_width or not 0 <= y < image_height:
            return

        left, top, span_x, span_y = self.preview_crop
        normalized_point = (left + span_x * x / image_width, top + span_y * y / image_height)
        with self.zones_lock:
            self.zone_points.append(normalized_point)
            point_count = len(self.zone_points)
        self.zone_action_label.configure(
            text=f"{point_count} point(s) added. Click Save zone when done (3+ needed).",
            fg=COLORS["accent"],
        )

    def _undo_zone_point(self):
        with self.zones_lock:
            if self.zone_points:
                self.zone_points.pop()
            point_count = len(self.zone_points)
        self.zone_action_label.configure(
            text=f"{point_count} point(s) remaining in draft.",
            fg=COLORS["muted"],
        )

    def _cancel_zone_drawing(self):
        with self.zones_lock:
            self.drawing_zone = False
            self.zone_points.clear()
        self.video_label.configure(cursor="")
        self.zone_action_label.configure(text="Zone drawing cancelled.", fg=COLORS["muted"])

    def _save_active_zone(self):
        mode = self.zone_mode
        with self.zones_lock:
            points = list(self.zone_points)
            existing = list(self.no_parking_zones if mode == "parking" else self.restricted_zones)

        if len(points) < 3:
            self.zone_action_label.configure(
                text="A zone needs at least 3 points.", fg=COLORS["yellow"]
            )
            return

        prefix = "No Parking Zone" if mode == "parking" else "Restricted Zone"
        path = self.parking_zone_path if mode == "parking" else self.restricted_zone_path
        zone = {"name": f"{prefix} {len(existing) + 1}", "points": points}
        updated = existing + [zone]
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as zone_file:
                json.dump(updated, zone_file, indent=2)
        except OSError as exc:
            self.zone_action_label.configure(text=f"Could not save: {exc}", fg=COLORS["red"])
            self._add_event(f"Could not save zone: {exc}", category="error")
            return

        with self.zones_lock:
            if mode == "parking":
                self.no_parking_zones = updated
                self.parking_detector.reset()
            else:
                self.restricted_zones = updated
                self.event_detector.reset_zone_states()
            self.zone_points.clear()
            self.drawing_zone = False
        self.video_label.configure(cursor="")
        self._refresh_zone_ui()
        self.zone_action_label.configure(text=f"Saved {zone['name']}.", fg=COLORS["green"])
        self._add_event(f"{zone['name']} saved.", category="info")

    def _remove_last_zone(self):
        mode = self.zone_mode
        path = self.parking_zone_path if mode == "parking" else self.restricted_zone_path
        with self.zones_lock:
            zones = self.no_parking_zones if mode == "parking" else self.restricted_zones
            if not zones:
                self.zone_action_label.configure(
                    text="No saved zones in this mode to remove.", fg=COLORS["muted"]
                )
                return
            zone = zones[-1]
            remaining = zones[:-1]

        if not messagebox.askyesno("Remove zone", f"Remove {zone['name']}?", parent=self.root):
            return

        try:
            with path.open("w", encoding="utf-8") as zone_file:
                json.dump(remaining, zone_file, indent=2)
        except OSError as exc:
            self._add_event(f"Could not remove zone: {exc}", category="error")
            return

        with self.zones_lock:
            if mode == "parking":
                self.no_parking_zones = remaining
                self.parking_detector.reset()
            else:
                self.restricted_zones = remaining
                self.event_detector.reset_zone_states()
        self._refresh_zone_ui()
        self.zone_action_label.configure(text=f"Removed {zone['name']}.", fg=COLORS["muted"])
        self._add_event(f"{zone['name']} removed.", category="info")

    def _clear_mode_zones(self):
        mode = self.zone_mode
        label = "no-parking" if mode == "parking" else "restricted"
        path = self.parking_zone_path if mode == "parking" else self.restricted_zone_path
        with self.zones_lock:
            zones = self.no_parking_zones if mode == "parking" else self.restricted_zones
            if not zones:
                return
        if not messagebox.askyesno(
            "Clear zones", f"Remove ALL {label} zones?", parent=self.root
        ):
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as zone_file:
                json.dump([], zone_file)
        except OSError as exc:
            self._add_event(f"Could not clear zones: {exc}", category="error")
            return
        with self.zones_lock:
            if mode == "parking":
                self.no_parking_zones = []
                self.parking_detector.reset()
            else:
                self.restricted_zones = []
                self.event_detector.reset_zone_states()
        self._refresh_zone_ui()
        self.zone_action_label.configure(text=f"Cleared all {label} zones.", fg=COLORS["muted"])
        self._add_event(f"Cleared all {label} zones.", category="info")

    # ------------------------------------------------------------------
    # Camera / Video Stream Lifecycle
    # ------------------------------------------------------------------

    def _toggle_camera(self):
        if self.running:
            self._stop_stream()
        else:
            self._start_stream()

    def _start_stream(self):
        if self.closing or self.running:
            return
        if self._capture_thread and self._capture_thread.is_alive():
            self.root.after(50, self._start_stream)
            return
        self._pending_preview.clear()
        self.running = True
        self.paused = False
        self.stream_started_at = None
        self.motion_streak = 0
        self.motion_active = False
        self.parking_detector.reset()
        self.event_detector.reset_zone_states()
        self.accident_detector.reset()
        self.group_detector = GroupDetector(
            min_group_size=self.summary_settings.get("group_min_size", 2)
        )
        self.start_button.configure(text="■  Stop monitoring", bg=COLORS["red"])
        self.pause_button.configure(text="Pause")
        self.feed_status.configure(text="Connecting to source...", fg=COLORS["yellow"])
        self.live_label.configure(text="●  CONNECTING", fg=COLORS["yellow"])
        self.header_status_pill.configure(
            text="●  CONNECTING", bg=COLORS["yellow_bg"], fg=COLORS["yellow"]
        )
        self.status_values["Connection"].configure(text="Connecting", fg=COLORS["yellow"])
        self._add_event(f"Starting stream from {self.source_label_text}.", category="info")
        self._capture_thread = threading.Thread(target=self._capture_loop, args=(self.camera,), daemon=True)
        self._capture_thread.start()

    def _stop_stream(self):
        self.running = False
        self.stream_started_at = None
        self._pending_preview.clear()
        self._stop_summary_recorder()
        self.start_button.configure(text="▶  Start live view", bg=COLORS["accent"])
        self.pause_button.configure(text="Pause")
        self.feed_status.configure(text="Stream stopped", fg=COLORS["muted"])
        self.live_label.configure(text="●  OFFLINE", fg=COLORS["muted"])
        self.source_dot.configure(fg=COLORS["muted"])
        self.header_status_pill.configure(
            text="●  SYSTEM READY", bg=COLORS["green_bg"], fg=COLORS["green"]
        )
        self.status_values["Connection"].configure(text="Offline", fg=COLORS["muted"])
        self.status_values["Resolution / FPS"].configure(text="Auto  •  -- FPS")
        self.status_values["Motion"].configure(text="Waiting", fg=COLORS["muted"])
        self.status_values["Summary"].configure(text="Finalizing", fg=COLORS["yellow"])
        self.parking_detector.reset()
        self.event_detector.reset_zone_states()
        self.accident_detector.reset()
        self.group_detector = GroupDetector(
            min_group_size=self.summary_settings.get("group_min_size", 2)
        )
        self._refresh_zone_ui()
        self._refresh_group_status([])
        self._preview_frame = None
        self._draw_placeholder()
        self._add_event("Monitoring stopped.", category="info")

    def _toggle_pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.pause_button.configure(text="Resume" if self.paused else "Pause")
        self.feed_status.configure(
            text="Stream paused" if self.paused else "Stream active",
            fg=COLORS["yellow"] if self.paused else COLORS["green"],
        )

    def _start_summary_recorder(self):
        interval_minutes = self.summary_settings.get("interval_minutes", 10)
        try:
            recorder = SegmentGenerator(
                output_directory=self.summary_settings["output_directory"],
                interval_hours=self.summary_settings.get("interval_hours", 1),
                interval_minutes=interval_minutes,
                daily_merge_enabled=self.summary_settings["daily_merge_enabled"],
                on_result=self._summary_results.put,
                pre_event_seconds=10.0,
                post_event_seconds=10.0,
            )
            recorder.start()
        except (OSError, RuntimeError, ValueError) as exc:
            self.root.after(0, lambda error=str(exc): self._summary_failed(error))
            return

        self.summary_recorder = RecordingQueue(recorder, self._summary_results.put)
        self.root.after(0, lambda: (
            self.status_values["Summary"].configure(
                text=f"Every {interval_minutes}m", fg=COLORS["green"]
            ),
            self._add_event(
                f"Interval summary recorder started (every {interval_minutes} min).",
                category="info",
            ),
        ))

    def _stop_summary_recorder(self, wait=False):
        recorder = self.summary_recorder
        self.summary_recorder = None
        if recorder is not None:
            recorder.close(wait=wait)

    def _handle_summary_result(self, result):
        if result["type"] == "error":
            self._summary_failed(result["message"])
            return
        if result["type"] == "interval":
            title = "Partial summary saved" if result["partial"] else "Interval summary saved"
            self.status_values["Summary"].configure(text="Interval saved", fg=COLORS["green"])
            details = f"{title}: {result['report_path'] or 'PDF unavailable'}"
            if result["video_path"]:
                details += f" | video: {result['video_path']}"
            self._add_event(details, category="info")
        else:
            label = result["type"].title()
            self.status_values["Summary"].configure(text=f"{label} saved", fg=COLORS["green"])
            details = f"{label} summary generated: {result['report_path'] or 'PDF unavailable'}"
            if result["video_path"]:
                details += f" | video: {result['video_path']}"
            self._add_event(details, category="info")
        if self.active_tab == "Recordings":
            self._refresh_recordings_list()

    def _summary_failed(self, error):
        self.status_values["Summary"].configure(text="Error", fg=COLORS["red"])
        self._add_event(f"Summary failed: {error}", category="error")

    # ------------------------------------------------------------------
    # Main Detection Loop
    # ------------------------------------------------------------------

    def _capture_loop(self, camera):
        try:
            self._monitor_source(camera)
        except Exception as exc:
            if self.running:
                self.root.after(0, self._stop_stream)
                self.root.after(0, lambda message=str(exc): self._add_event(message, category="error"))
        finally:
            self._stop_summary_recorder()
            if self._live_reader is not None:
                self._live_reader.close()
                self._live_reader = None
            else:
                camera.release()

    def _monitor_source(self, camera):
        if not camera.connect():
            if self.running:
                self.root.after(0, self._camera_failed)
            return
        if not self.running:
            return
        self.stream_started_at = time.monotonic()
        source_fps = camera.get_source_fps()
        min_frame_interval = (1.0 / source_fps) if camera.is_video_file and source_fps > 0 else 0.0

        try:
            if self.detector is None:
                self.detector = ObjectDetector(
                    conf=0.45,
                    iou=0.50,
                    accident_model_path=self.accident_model_path,
                )
            self.ai_available = True
        except Exception as exc:
            self.detector = None
            self.ai_available = False
            self.root.after(0, lambda err=type(exc).__name__: self._ai_unavailable(err))

        if not self.running:
            return

        self.root.after(0, lambda: (
            self.feed_status.configure(text="Monitoring active", fg=COLORS["green"]),
            self.live_label.configure(
                text="●  PLAYING" if camera.is_video_file else "●  LIVE",
                fg=COLORS["green"],
            ),
            self.source_dot.configure(fg=COLORS["green"]),
            self.header_status_pill.configure(
                text="●  MONITORING LIVE", bg=COLORS["green_bg"], fg=COLORS["green"]
            ),
            self.status_values["Connection"].configure(text="Connected", fg=COLORS["green"]),
            self.status_values["AI engine"].configure(
                text="YOLO Active" if self.ai_available else "Unavailable",
                fg=COLORS["green"] if self.ai_available else COLORS["yellow"],
            ),
            self._refresh_zone_ui(),
            self._add_event(f"Connected to {self.source_label_text}.", category="info"),
        ))
        if not self.running:
            return
        self._start_summary_recorder()
        if not self.running:
            self._stop_summary_recorder()
            return
        if not camera.is_video_file:
            self._live_reader = LiveReader(camera)
        failed_since = None

        frame_count = 0
        fps_start = time.time()
        fps = 0

        while self.running:
            loop_start = time.monotonic()
            if self.paused:
                time.sleep(0.05)
                continue

            if self._live_reader is not None:
                frame, timestamp, captured_at = self._live_reader.take()
            else:
                frame, timestamp = camera.read_frame()
                captured_at = time.monotonic()
            if not self.running or self.paused:
                continue
            if frame is None:
                if not self.running:
                    break
                if failed_since is None:
                    failed_since = time.monotonic()
                if camera.is_video_file or time.monotonic() - failed_since >= 3:
                    self.root.after(0, self._stop_stream)
                    break
                time.sleep(0.05)
                continue
            failed_since = None

            # Motion detection
            motion_percentage = 0.0
            motion_now = False
            summary_events = []
            if self.enabled_features["motion"]:
                _, motion_percentage, is_motion = self.motion_detector.detect_motion(frame)
                self.motion_streak = self.motion_streak + 1 if is_motion else 0
                motion_now = self.motion_streak >= 3
                if motion_now != self.motion_active:
                    self.motion_active = motion_now
                    summary_events.append("Motion detected" if motion_now else "Scene clear")
                    self.root.after(
                        0,
                        lambda active=motion_now, pct=motion_percentage: self._update_motion(active, pct),
                    )
            else:
                self.motion_active = False

            # YOLO tracking
            results = None
            raw_frame = frame
            if self.detector is not None:
                try:
                    frame, results = self.detector.track_objects(frame)
                except Exception as exc:
                    self.detector = None
                    self.ai_available = False
                    self.root.after(0, lambda err=type(exc).__name__: self._ai_unavailable(err))

            visual_accidents = []
            if not self.running:
                break
            if self.enabled_features["accidents"] and self.detector is not None:
                visual_accidents = self.detector.detect_accident_boxes(raw_frame)

            frame_height, frame_width = frame.shape[:2]
            with self.zones_lock:
                parking_zones = list(self.no_parking_zones)
                restricted_zones = list(self.restricted_zones)
                draft_points = list(self.zone_points)
                drawing_zone = self.drawing_zone
                drawing_mode = self.zone_mode

            # 1) Accident Detection
            active_accidents = []
            if self.enabled_features["accidents"] and results is not None:
                active_accidents, accident_events = self.accident_detector.update(
                    results,
                    motion_percentage=motion_percentage,
                    frame_shape=frame.shape,
                    visual_accidents=visual_accidents,
                )
                for acc_event in accident_events:
                    summary_events.append(
                        f"ACCIDENT ({acc_event['severity']}): {acc_event['accident_type']}"
                    )
                    self._record_and_notify_accident(acc_event)

            # 2) Unauthorized Entry (Person & Animal)
            active_intrusions = []
            if self.enabled_features["unauthorized"] and restricted_zones and results is not None:
                active_intrusions, unauth_events = self.event_detector.detect_unauthorized_entry(
                    results,
                    restricted_zones,
                    include_animals=self.summary_settings.get("detect_animals", True),
                    normalized_zones=True,
                    frame_shape=frame.shape,
                    alert_if_already_inside=True,
                    return_active=True,
                    confirm_frames=3,
                    zone_type_cooldown=10.0,
                )
                for unauth_event in unauth_events:
                    summary_events.append(
                        f"Unauthorized {unauth_event['class_name']} entered {unauth_event['zone']}"
                    )
                    self._record_and_notify_unauthorized(unauth_event)

            # 3) Illegal Parking
            active_parked = {}
            if self.enabled_features["parking"] and parking_zones:
                vehicle_tracks = self._extract_vehicle_tracks(results)
                parking_events = self.parking_detector.update(
                    vehicle_tracks, parking_zones, frame_width, frame_height
                )
                active_parked = self.parking_detector.active_vehicles
                for parking_event in parking_events:
                    summary_events.append(
                        f"Illegal parking: {parking_event['vehicle']} in {parking_event['zone']} "
                        f"for {parking_event['duration_seconds']}s"
                    )
                    self._record_and_notify_parking(parking_event)

            # 4) Group Forming
            active_groups = []
            if self.enabled_features["groups"] and results is not None:
                active_groups, group_events = self.group_detector.update(results)
                for group_event in group_events:
                    summary_events.append(
                        f"Group forming: {group_event['person_count']} people "
                        f"for {group_event['duration']:.1f}s"
                    )
                    self._save_group_event(group_event)

            # Draw zone polygons (semi-transparent tinted fills!)
            self._draw_zones(
                frame,
                parking_zones,
                color=(0, 145, 255),
                fill_alpha=0.14,
                prefix="NO PARKING",
            )
            self._draw_zones(
                frame,
                restricted_zones,
                color=(60, 60, 240),
                fill_alpha=0.14,
                prefix="RESTRICTED",
            )
            if drawing_zone and draft_points:
                self._draw_draft_zone(frame, draft_points, drawing_mode)

            # Draw detector overlays
            self._draw_illegal_parking(frame, active_parked)
            self.event_detector.draw_unauthorized_intrusions(frame, active_intrusions)
            self.accident_detector.draw_accidents(frame, active_accidents)
            self.group_detector.draw_groups(frame, active_groups)

            # HUD header overlay
            header = frame[:59]
            overlay = np.empty_like(header)
            overlay[:] = (7, 12, 20)
            cv2.addWeighted(overlay, 0.72, header, 0.28, 0, header)
            cv2.putText(
                frame,
                f"VISION CCTV  |  {self.source_label_text.upper()}",
                (14, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (238, 243, 248), 1, cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                timestamp.strftime("%Y-%m-%d  %H:%M:%S"),
                (14, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 196, 214), 1, cv2.LINE_AA,
            )

            badge_text = "PLAY" if camera.is_video_file else "LIVE"
            cv2.circle(frame, (frame_width - 66, 22), 5, (70, 80, 245), -1, cv2.LINE_AA)
            cv2.putText(
                frame, badge_text, (frame_width - 54, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (238, 243, 248), 1, cv2.LINE_AA,
            )

            # Motion pill at bottom-left
            motion_text = (
                f"MOTION {motion_percentage:.1f}%"
                if motion_now else f"CLEAR {motion_percentage:.1f}%"
            )
            motion_color = (70, 80, 245) if motion_now else (130, 210, 150)
            cv2.putText(
                frame, motion_text, (14, frame_height - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, motion_color, 2, cv2.LINE_AA,
            )

            # Store latest frame for snapshot
            with self.latest_frame_lock:
                self.latest_annotated_frame = frame

            # Summarizer recorder
            recorder = self.summary_recorder
            if recorder is not None:
                try:
                    recorder.process_frame(frame, motion_now, timestamp, summary_events, captured_at)
                except Exception as exc:
                    self._stop_summary_recorder()
                    self.root.after(0, lambda err=str(exc): self._summary_failed(err))

            # Periodic status refresh
            frame_count += 1
            elapsed = time.time() - fps_start
            if elapsed >= 0.75:
                fps = round(frame_count / elapsed)
                frame_count = 0
                fps_start = time.time()
                violating_ids = tuple(
                    tid for tid, info in active_parked.items() if info["alerted"]
                )
                parked_count = len(active_parked)
                intrusion_count = len(active_intrusions)
                accident_count = len(active_accidents)
                groups_snapshot = tuple(active_groups)
                p_cnt, v_cnt, a_cnt = self._count_detected_entities(results)
                self.root.after(
                    0,
                    lambda v=fps, w=frame_width, h=frame_height, pct=motion_percentage,
                    ms=motion_now, vids=violating_ids, pc=parked_count,
                    ic=intrusion_count, ac=accident_count, gr=groups_snapshot,
                    p_c=p_cnt, v_c=v_cnt, a_c=a_cnt: (
                        self.status_values["Resolution / FPS"].configure(text=f"{w}x{h}  •  {v} FPS"),
                        self.status_values["AI engine"].configure(
                            text=f"YOLO · {p_c}P {v_c}V {a_c}A",
                            fg=COLORS["green"],
                        ) if self.ai_available else None,
                        self._refresh_motion_status(ms, pct),
                        self._refresh_parking_status(vids, pc),
                        self._refresh_zone_status(ic),
                        self._refresh_accident_status(ac),
                        self._refresh_group_status(gr),
                    ),
                )

            # Rendering never blocks capture or queues stale Tk callbacks.
            self._pending_preview.append((frame, timestamp))

            # Pace video file playback near native FPS
            if min_frame_interval > 0:
                spent = time.monotonic() - loop_start
                sleep_time = min_frame_interval - spent
                if sleep_time > 0.002:
                    time.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Drawing Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _count_detected_entities(results):
        if results is None or results.boxes is None:
            return 0, 0, 0
        from backend.analysis.event_detection import ANIMAL_CLASSES
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(class_ids)
        )
        persons = vehicles = animals = 0
        for class_id, conf in zip(class_ids, confs):
            if float(conf) < 0.45:
                continue
            name = str(results.names[int(class_id)]).lower()
            if name == "person":
                persons += 1
            elif name in VEHICLE_CLASSES:
                vehicles += 1
            elif name in ANIMAL_CLASSES and float(conf) >= 0.55:
                animals += 1
        return persons, vehicles, animals

    def _extract_vehicle_tracks(self, results, min_confidence=0.45):
        if results is None or results.boxes is None or results.boxes.id is None:
            return []

        boxes = results.boxes.xyxy.cpu().numpy()
        track_ids = results.boxes.id.cpu().numpy().astype(int)
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        conf_attr = getattr(results.boxes, "conf", None)
        confs = (
            conf_attr.cpu().numpy()
            if conf_attr is not None
            else [1.0] * len(track_ids)
        )
        vehicles = []
        for box, track_id, class_id, conf in zip(boxes, track_ids, class_ids, confs):
            if float(conf) < min_confidence:
                continue
            name = results.names[int(class_id)]
            if isinstance(name, str) and name.lower() in VEHICLE_CLASSES:
                x1, y1, x2, y2 = (float(v) for v in box)
                vehicles.append({
                    "track_id": int(track_id),
                    "class_name": name.lower(),
                    "confidence": float(conf),
                    "center": ((x1 + x2) / 2.0, y2),
                    "bbox": (x1, y1, x2, y2),
                })
        return vehicles

    @staticmethod
    def _draw_zones(frame, zones, color, fill_alpha=0.14, prefix="ZONE"):
        if not zones:
            return
        height, width = frame.shape[:2]
        overlay = frame.copy()
        for zone in zones:
            points = np.asarray(
                [(round(x * width), round(y * height)) for x, y in zone["points"]],
                dtype=np.int32,
            )
            if len(points) < 3:
                continue
            cv2.fillPoly(overlay, [points], color)
        cv2.addWeighted(overlay, fill_alpha, frame, 1.0 - fill_alpha, 0, frame)

        for zone in zones:
            points = np.asarray(
                [(round(x * width), round(y * height)) for x, y in zone["points"]],
                dtype=np.int32,
            )
            if len(points) < 3:
                continue
            cv2.polylines(frame, [points], True, color, 2, cv2.LINE_AA)
            label = f"{prefix}: {zone['name']}"
            lx, ly = int(points[0][0]), max(22, int(points[0][1]) - 6)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            cv2.rectangle(frame, (lx, ly - th - 6), (lx + tw + 8, ly + 2), color, -1)
            cv2.putText(
                frame, label, (lx + 4, ly - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA,
            )

    @staticmethod
    def _draw_draft_zone(frame, draft_points, mode):
        height, width = frame.shape[:2]
        color = (0, 165, 255) if mode == "parking" else (80, 80, 255)
        draft = np.asarray(
            [(round(x * width), round(y * height)) for x, y in draft_points],
            dtype=np.int32,
        )
        for point in draft:
            cv2.circle(frame, tuple(point), 6, (80, 230, 120), -1, cv2.LINE_AA)
        if len(draft) > 1:
            cv2.polylines(frame, [draft], False, color, 2, cv2.LINE_AA)

    @staticmethod
    def _draw_illegal_parking(frame, active_parked):
        if not active_parked:
            return
        for info in active_parked.values():
            bbox = info.get("bbox")
            if bbox is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in bbox)
            alerted = info["alerted"]
            parked_for = info["parked_for"]
            dwell = info["dwell_seconds"]
            if alerted:
                color = (50, 50, 245)
                label = f"ILLEGAL PARKING: {info['class_name'].upper()} ({int(parked_for)}s)"
                thickness = 3
            else:
                color = (0, 165, 255)
                label = f"IN NO-PARKING: {parked_for:.0f}/{dwell}s"
                thickness = 2

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
            top = max(th + 8, y1)
            cv2.rectangle(frame, (x1, top - th - 8), (x1 + tw + 10, top), color, -1)
            cv2.putText(
                frame, label, (x1 + 5, top - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # Event Persistence & Alert Dispatch
    # ------------------------------------------------------------------

    def _play_alert_beep(self):
        if not self.summary_settings.get("sound_alerts", True) or winsound is None:
            return
        now = time.monotonic()
        if now - self._last_beep_time < 3.0:
            return
        self._last_beep_time = now
        try:
            threading.Thread(
                target=lambda: winsound.Beep(950, 180), daemon=True
            ).start()
        except Exception:
            pass

    def _save_security_event_bg(self, event_type, severity, title, details, timestamp, zone=""):
        if self.group_database is None:
            return
        try:
            self.group_database.save_security_event(
                event_type=event_type,
                severity=severity,
                title=title,
                details=details,
                timestamp=timestamp,
                zone=zone,
            )
        except (OSError, sqlite3.Error):
            pass

    def _record_and_notify_accident(self, event):
        details = (
            f"{event['accident_type']} ({event['severity']}, "
            f"{int(round(event['confidence'] * 100))}%) — {', '.join(event['labels'])}"
        )
        self._save_security_event_bg(
            "accident", event["severity"], event["accident_type"], details, event["timestamp"]
        )
        self.root.after(0, lambda e=event, d=details: self._handle_accident_alert(e, d))

    def _handle_accident_alert(self, event, details):
        self.session_counts["accident"] += 1
        self._refresh_kpi_cards()
        self.status_values["Accidents"].configure(text="ALERT!", fg=COLORS["red"])
        self._show_alert_banner(f"⚠  ACCIDENT DETECTED: {details}", bg=COLORS["red_bg"], fg=COLORS["red"])
        self._add_event(details, category="accident")
        self._play_alert_beep()

    def _record_and_notify_unauthorized(self, event):
        label = event["class_name"].title()
        details = f"{label} #{event['track_id']} entered {event['zone']}"
        self._save_security_event_bg(
            "unauthorized_entry",
            "HIGH",
            event["event"],
            details,
            event["timestamp"],
            zone=event["zone"],
        )
        self.root.after(0, lambda e=event, d=details: self._handle_unauthorized_alert(e, d))

    def _handle_unauthorized_alert(self, event, details):
        self.session_counts["unauthorized_entry"] += 1
        self._refresh_kpi_cards()
        self.status_values["Zone entry"].configure(
            text=f"ALERT · {event['class_name'].title()}", fg=COLORS["magenta"]
        )
        self._show_alert_banner(f"⚠  UNAUTHORIZED ENTRY: {details}", bg="#2a1230", fg=COLORS["magenta"])
        self._add_event(details, category="unauthorized_entry")
        self._play_alert_beep()

    def _record_and_notify_parking(self, event):
        details = (
            f"{event['vehicle'].title()} #{event['track_id']} parked in "
            f"{event['zone']} for {event['duration_seconds']}s"
        )
        self._save_security_event_bg(
            "illegal_parking",
            "MEDIUM",
            "Illegal Parking",
            details,
            event["timestamp"],
            zone=event["zone"],
        )
        self.root.after(0, lambda e=event, d=details: self._handle_parking_violation(e, d))

    def _handle_parking_violation(self, event, details):
        self.session_counts["illegal_parking"] += 1
        self._refresh_kpi_cards()
        self.status_values["Parking"].configure(
            text=f"ALERT · ID {event['track_id']}", fg=COLORS["orange"]
        )
        self._show_alert_banner(f"⚠  ILLEGAL PARKING: {details}", bg=COLORS["yellow_bg"], fg=COLORS["orange"])
        self._add_event(details, category="illegal_parking")

    def _save_group_event(self, event):
        details = f"Group #{event['group_id']}: {event['person_count']} people for {event['duration']:.1f}s"
        if self.group_database is None:
            error = self.group_database_error or "Group event database unavailable."
            self.root.after(0, lambda item=event, msg=error: self._handle_group_event(item, msg))
            return
        try:
            self.group_database.save_group_event(event)
            self.group_database.save_security_event(
                "group_forming", "MEDIUM", "Group Forming", details, event["timestamp"]
            )
        except (OSError, sqlite3.Error) as exc:
            self.root.after(0, lambda item=event, err=str(exc): self._handle_group_event(item, err))
        else:
            self.root.after(0, lambda item=event: self._handle_group_event(item))

    def _handle_group_event(self, event, storage_error=None):
        self.session_counts["group_forming"] += 1
        self._refresh_kpi_cards()
        self._add_event(
            f"Group #{event['group_id']}: {event['person_count']} people ({event['duration']:.1f}s)",
            category="group_forming",
        )
        if storage_error:
            self._group_storage_failed(storage_error)

    def _group_storage_failed(self, error):
        self.status_values["Groups"].configure(text="Storage err", fg=COLORS["red"])
        self._add_event(f"DB save failed: {error}", category="error")

    def _show_alert_banner(self, message, bg, fg):
        self.alert_banner.configure(bg=bg)
        self.alert_banner_label.configure(text=message, bg=bg, fg=fg)
        self.alert_banner.pack(fill="x", before=self.video_footer)
        if self._banner_clear_job is not None:
            self.root.after_cancel(self._banner_clear_job)
        self._banner_clear_job = self.root.after(8000, self._hide_alert_banner)

    def _hide_alert_banner(self):
        if self._banner_clear_job is not None:
            self.root.after_cancel(self._banner_clear_job)
            self._banner_clear_job = None
        self.alert_banner.pack_forget()

    # ------------------------------------------------------------------
    # Status Refreshers
    # ------------------------------------------------------------------

    def _refresh_kpi_cards(self):
        for key, lbl in self.kpi_labels.items():
            lbl.configure(text=str(self.session_counts.get(key, 0)))

    def _refresh_accident_status(self, active_count):
        if not self.enabled_features["accidents"]:
            self.status_values["Accidents"].configure(text="Off", fg=COLORS["muted"])
        elif active_count:
            self.status_values["Accidents"].configure(
                text=f"ALERT ({active_count})", fg=COLORS["red"]
            )
            self.detection_state_labels["accidents"].configure(text="ALERT", fg=COLORS["red"])
        else:
            self.status_values["Accidents"].configure(text="Monitoring", fg=COLORS["green"])
            self.detection_state_labels["accidents"].configure(text="Active", fg=COLORS["green"])

    def _refresh_zone_status(self, intrusion_count):
        if not self.enabled_features["unauthorized"]:
            self.status_values["Zone entry"].configure(text="Off", fg=COLORS["muted"])
        elif not self.restricted_zones:
            self.status_values["Zone entry"].configure(text="Setup needed", fg=COLORS["yellow"])
        elif intrusion_count:
            self.status_values["Zone entry"].configure(
                text=f"ALERT ({intrusion_count})", fg=COLORS["magenta"]
            )
            self.detection_state_labels["unauthorized"].configure(
                text="ALERT", fg=COLORS["magenta"]
            )
        else:
            self.status_values["Zone entry"].configure(text="Monitoring", fg=COLORS["green"])
            self.detection_state_labels["unauthorized"].configure(
                text="Active", fg=COLORS["green"]
            )

    def _refresh_parking_status(self, violating_ids, parked_count=0):
        if not self.enabled_features["parking"]:
            self.status_values["Parking"].configure(text="Off", fg=COLORS["muted"])
        elif not self.no_parking_zones:
            self.status_values["Parking"].configure(text="Setup needed", fg=COLORS["yellow"])
        elif not self.ai_available:
            self.status_values["Parking"].configure(text="No AI", fg=COLORS["yellow"])
        elif violating_ids:
            self.status_values["Parking"].configure(
                text=f"ALERT ({len(violating_ids)})", fg=COLORS["red"]
            )
            self.detection_state_labels["parking"].configure(text="ALERT", fg=COLORS["red"])
        elif parked_count:
            self.status_values["Parking"].configure(
                text=f"Counting ({parked_count})", fg=COLORS["orange"]
            )
            self.detection_state_labels["parking"].configure(text="Timer", fg=COLORS["orange"])
        else:
            self.status_values["Parking"].configure(
                text="Monitoring" if self.running else "Ready", fg=COLORS["green"]
            )
            self.detection_state_labels["parking"].configure(text="Active", fg=COLORS["green"])

    def _refresh_group_status(self, active_groups):
        count = len(active_groups)
        confirmed_count = sum(group["confirmed"] for group in active_groups)
        if not self.enabled_features["groups"]:
            state, color = "Off", COLORS["muted"]
        elif not self.running:
            state, color = "Ready", COLORS["muted"]
        elif not self.ai_available:
            state, color = "No AI", COLORS["yellow"]
        elif confirmed_count:
            state, color = "Group formed", COLORS["cyan"]
        elif count:
            state, color = "Gathering", COLORS["yellow"]
        else:
            state, color = "Monitoring", COLORS["green"]

        self.status_values["Groups"].configure(
            text=f"{count} active" if count else state, fg=color
        )
        self.detection_state_labels["groups"].configure(text=state, fg=color)

    def _update_motion(self, active, percentage):
        state = "Detected" if active else "Clear"
        color = COLORS["yellow"] if active else COLORS["green"]
        self.status_values["Motion"].configure(text=f"{state} ({percentage:.1f}%)", fg=color)
        self.feed_status.configure(
            text=f"Motion detected ({percentage:.1f}%)" if active else "Monitoring active — scene clear",
            fg=color,
        )
        self._add_event(
            f"Motion detected ({percentage:.1f}%)" if active else "Scene clear",
            category="motion",
        )

    def _refresh_motion_status(self, active, percentage):
        if not self.enabled_features["motion"]:
            self.status_values["Motion"].configure(text="Off", fg=COLORS["muted"])
            return
        state = "Detected" if active else "Clear"
        color = COLORS["yellow"] if active else COLORS["green"]
        self.status_values["Motion"].configure(text=f"{state} ({percentage:.1f}%)", fg=color)

    def _camera_failed(self):
        self.running = False
        self.stream_started_at = None
        self.start_button.configure(text="▶  Start live view", bg=COLORS["accent"])
        self.feed_status.configure(text="Could not open camera/video source", fg=COLORS["red"])
        self.live_label.configure(text="●  OFFLINE", fg=COLORS["red"])
        self.source_dot.configure(fg=COLORS["red"])
        self.header_status_pill.configure(
            text="●  SOURCE ERROR", bg=COLORS["red_bg"], fg=COLORS["red"]
        )
        self.status_values["Connection"].configure(text="Offline", fg=COLORS["red"])
        self._add_event(f"Failed to connect to {self.source_label_text}.", category="error")

    def _ai_unavailable(self, error):
        self.feed_status.configure(
            text=f"Live view active — AI unavailable ({error})", fg=COLORS["yellow"]
        )
        self.status_values["AI engine"].configure(text="Unavailable", fg=COLORS["yellow"])
        self._refresh_detection_badges()
        self._add_event(f"AI object tracking unavailable ({error}).", category="error")

    # ------------------------------------------------------------------
    # Frame Rendering & Placeholder
    # ------------------------------------------------------------------

    def _restore_camera(self, _event):
        if self.active_tab == "Live" and self.camera_expanded:
            self._toggle_camera_view()

    def _toggle_camera_view(self):
        self.camera_expanded = not self.camera_expanded
        if self.camera_expanded:
            self.inspector_panel.grid_remove()
            self.zone_panel.grid_remove()
            self.camera_panel.grid_configure(columnspan=2, padx=8)
            self.expand_camera.configure(text="Exit view")
        else:
            self.camera_panel.grid_configure(columnspan=1, padx=(8, 4))
            self.inspector_panel.grid()
            self.zone_panel.grid()
            self.expand_camera.configure(text="Expand view")

    def _toggle_preview_mode(self):
        self.fill_preview = not self.fill_preview
        self.preview_mode.configure(text="Show full frame" if self.fill_preview else "Fill panel")
        if self._preview_frame is not None:
            self._update_frame(*self._preview_frame)

    def _on_video_resize(self, _event):
        if self.running and self.paused and self._preview_frame is not None:
            self._update_frame(*self._preview_frame)
        if not self.running:
            if getattr(self, "_standby_timer", None):
                self.root.after_cancel(self._standby_timer)
            self._standby_timer = self.root.after(65, self._draw_placeholder)

    def _draw_placeholder(self):
        self._standby_timer = None
        if self.running or self.closing:
            return
        size = self.video_label.winfo_width(), self.video_label.winfo_height()
        if min(size) > 1:
            self.photo = ImageTk.PhotoImage(standby(*size))
            self.video_label.configure(image=self.photo)

    def _show_latest_preview(self):
        if self.closing:
            return
        self.root.after(25, self._show_latest_preview)
        if (self.running and self.active_tab == "Live" and self._pending_preview
                and self.video_label.winfo_viewable()):
            frame, timestamp = self._pending_preview.pop()
            self._update_frame(frame, timestamp)

    def _update_frame(self, frame, timestamp):
        if not self.running:
            return
        self._preview_frame = (frame, timestamp)
        label_width = max(self.video_label.winfo_width(), 1)
        label_height = max(self.video_label.winfo_height(), 1)
        height, width = frame.shape[:2]
        self.frame_size = (width, height)
        if self.fill_preview:
            # Crop before enlarging so off-screen pixels never enter the display buffer.
            scale = max(label_width / width, label_height / height)
            cw = max(1, round(label_width / scale))
            ch = max(1, round(label_height / scale))
            left, top = (width - cw) // 2, (height - ch) // 2
            self.preview_crop = (left / width, top / height, cw / width, ch / height)
            frame = frame[top:top + ch, left:left + cw]
            fit_width, fit_height = label_width, label_height
        else:
            self.preview_crop = (0, 0, 1, 1)
            scale = min(label_width / width, label_height / height)
            fit_width = max(1, round(width * scale))
            fit_height = max(1, round(height * scale))
        self.displayed_frame_size = (fit_width, fit_height)
        # Zone clicks are relative to the centered image, excluding the margins.
        self.displayed_frame_offset = ((label_width - fit_width) // 2,
                                       (label_height - fit_height) // 2)
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        # Convert color on the smaller side of the resize.
        if scale > 1:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            preview = cv2.resize(rgb, self.displayed_frame_size, interpolation=interpolation)
        else:
            small = cv2.resize(frame, self.displayed_frame_size, interpolation=interpolation)
            preview = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(preview)
        self.photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.photo)
        self.timestamp_label.configure(text=timestamp.strftime("%d %b %Y  •  %H:%M:%S"))

    def _tick_clock(self):
        if self.closing:
            return
        while not self._summary_results.empty():
            self._handle_summary_result(self._summary_results.get())
        now = datetime.now().astimezone()
        self.clock_label.configure(text=now.strftime("%d %b %Y  %H:%M:%S %Z"))
        if self.running and self.stream_started_at is not None:
            elapsed = max(0, int(time.monotonic() - self.stream_started_at))
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            color = COLORS["yellow"] if self.paused else COLORS["green"]
            state = "PAUSED" if self.paused else "TIME"
            self.session_elapsed_label.configure(
                text=f"{state}  {hours:02}:{minutes:02}:{seconds:02}", fg=color
            )
        else:
            self.session_elapsed_label.configure(text="TIME  --:--:--", fg=COLORS["muted"])
        self.root.after(1000, self._tick_clock)

    # ------------------------------------------------------------------
    # Event Log Filtering & CSV Export
    # ------------------------------------------------------------------

    def _set_event_filter(self, filter_key):
        self.event_filter = filter_key
        for fk, btn in self.filter_buttons.items():
            active = fk == filter_key
            btn.configure(
                bg=COLORS["accent"] if active else COLORS["panel_light"],
                fg="white" if active else COLORS["muted"],
            )
        self._rerender_event_log()

    def _matches_filter(self, category):
        f = self.event_filter
        if f == "all":
            return True
        if f == "alerts":
            return category in ("accident", "illegal_parking", "unauthorized_entry", "group_forming")
        if f == "parking":
            return category == "illegal_parking"
        if f == "zones":
            return category == "unauthorized_entry"
        if f == "groups":
            return category == "group_forming"
        return True

    def _insert_event_line(self, ts, category, message):
        badge, _ = EVENT_TAG_STYLES.get(category, ("INFO", COLORS["muted"]))
        self.event_list.insert("end", f"{ts} ", "time")
        self.event_list.insert("end", f"[{badge}] ", f"tag_{category}")
        self.event_list.insert("end", f"{message}\n", "msg")

    def _rerender_event_log(self):
        self.event_list.configure(state="normal")
        self.event_list.delete("1.0", "end")
        for ts, cat, msg in self.event_history:
            if self._matches_filter(cat):
                self._insert_event_line(ts, cat, msg)
        self.event_list.see("end")
        self.event_list.configure(state="disabled")

    def _clear_event_log(self):
        self.event_history.clear()
        self.event_list.configure(state="normal")
        self.event_list.delete("1.0", "end")
        self.event_list.configure(state="disabled")

    def _add_event(self, message, category="info"):
        ts = datetime.now().strftime("%H:%M:%S")
        self.event_history.append((ts, category, message))
        if len(self.event_history) > 500:
            self.event_history = self.event_history[-500:]
        if not self._matches_filter(category):
            return
        self.event_list.configure(state="normal")
        self._insert_event_line(ts, category, message)
        if int(self.event_list.index("end-1c").split(".")[0]) > 501:
            self.event_list.delete("1.0", "2.0")
        self.event_list.see("end")
        self.event_list.configure(state="disabled")

    def _export_events_csv(self):
        if not self.event_history:
            messagebox.showinfo("Export CSV", "No session events to export yet.", parent=self.root)
            return
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"cctv_events_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        )
        if not file_path:
            return
        try:
            with open(file_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Time", "Category", "Message"])
                writer.writerows(self.event_history)
            self._add_event(f"Exported CSV: {Path(file_path).name}", category="info")
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.root)

    # ------------------------------------------------------------------
    # Recordings & Analytics Pages
    # ------------------------------------------------------------------

    def _open_path_with_os(self, target):
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(target))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
        except OSError as exc:
            messagebox.showerror("Could not open", str(exc), parent=self.root)

    def _open_summary_folder(self):
        folder = Path(self.summary_settings["output_directory"])
        folder.mkdir(parents=True, exist_ok=True)
        date = self.current_recording_date_folder
        if date and (folder / date).is_dir():
            folder = folder / date
        self._open_path_with_os(folder)

    def _create_big_folder_icon(self, size=(76, 62)):
        w, h = size
        scale = 3
        cw, ch = w * scale, h * scale
        img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Back folder tab and body
        draw.rounded_rectangle(
            [4, 6, int(cw * 0.44), int(ch * 0.45)],
            radius=16,
            fill=(29, 78, 216, 255),
        )
        draw.rounded_rectangle(
            [4, int(ch * 0.17), cw - 4, ch - 6],
            radius=20,
            fill=(30, 64, 175, 255),
        )

        # Subtle document edge peeking from inside the folder
        draw.rounded_rectangle(
            [int(cw * 0.12), int(ch * 0.22), int(cw * 0.88), int(ch * 0.50)],
            radius=10,
            fill=(219, 234, 254, 235),
        )

        # Front folder flap
        draw.rounded_rectangle(
            [4, int(ch * 0.30), cw - 4, ch - 6],
            radius=20,
            fill=(59, 130, 246, 255),
        )

        # Top highlight strip on front flap
        draw.rounded_rectangle(
            [8, int(ch * 0.30), cw - 8, int(ch * 0.35)],
            radius=8,
            fill=(96, 165, 250, 255),
        )

        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        img = img.resize((w, h), resample)
        return ImageTk.PhotoImage(img)

    def _bind_widget_tree(self, widget, sequence, callback):
        widget.bind(sequence, callback)
        for child in widget.winfo_children():
            self._bind_widget_tree(child, sequence, callback)

    def _set_card_background(self, widget, bg_color, skip_widgets=()):
        if widget in skip_widgets:
            return
        try:
            widget.configure(bg=bg_color)
        except tk.TclError:
            pass
        for child in widget.winfo_children():
            self._set_card_background(child, bg_color, skip_widgets=skip_widgets)

    def _select_recording_folder(self, date_key):
        self._selected_recording_folder = date_key
        for key, info in self._folder_cards.items():
            card = info["card"]
            pills = info["pills"]
            is_selected = key == date_key
            bg = COLORS["panel_active"] if is_selected else COLORS["panel_light"]
            border = COLORS["accent"] if is_selected else COLORS["border"]
            card.configure(highlightbackground=border)
            self._set_card_background(card, bg, skip_widgets=pills)

    def _open_recording_folder(self, date_key):
        self._selected_recording_folder = date_key
        self.current_recording_date_folder = date_key
        self._refresh_recordings_list()

    def _on_recordings_folder_canvas_resize(self, event):
        self.recordings_folder_canvas.itemconfigure(
            self._recordings_canvas_window, width=event.width
        )
        self._layout_folder_cards(event.width)

    def _layout_folder_cards(self, width=None):
        if not self._folder_cards:
            return
        if width is None:
            width = self.recordings_folder_canvas.winfo_width()
        if width <= 1:
            width = 960
        cols = max(1, (width - 32) // 250)
        self._folder_grid_cols = cols

        for col in range(12):
            self.recordings_folder_inner.grid_columnconfigure(
                col, weight=(1 if col < cols else 0), uniform=("folder_col" if col < cols else "")
            )

        for idx, (_key, info) in enumerate(self._folder_cards.items()):
            r, c = divmod(idx, cols)
            info["card"].master.grid(row=r, column=c, sticky="nsew", padx=8, pady=8)

    def _build_folder_card(self, parent, date_key, counts_meta, total_size_str, file_count):
        is_selected = date_key == self._selected_recording_folder
        card_bg = COLORS["panel_active"] if is_selected else COLORS["panel_light"]
        border_col = COLORS["accent"] if is_selected else COLORS["border"]

        shell, card = glass_panel(parent, card_bg, padding=6, radius=13)
        card.configure(highlightthickness=1, highlightbackground=border_col,
                       padx=9, pady=6, cursor="hand2")
        pills = set()

        top_row = tk.Frame(card, bg=card_bg)
        top_row.pack(fill="x", pady=(0, 10))

        icon_lbl = tk.Label(
            top_row,
            image=self._big_folder_icon,
            bg=card_bg,
        )
        icon_lbl.pack(side="left")

        count_pill = tk.Label(
            top_row,
            text=f"{file_count} item{'s' if file_count != 1 else ''}",
            bg=COLORS["panel_hover"],
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=3,
        )
        count_pill.pack(side="right", anchor="ne")
        pills.add(count_pill)

        tk.Label(
            card,
            text=date_key,
            bg=card_bg,
            fg=COLORS["text"],
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        ).pack(fill="x")

        try:
            subtitle = datetime.strptime(date_key, "%Y-%m-%d").strftime("%A, %b %d, %Y")
        except ValueError:
            subtitle = "Dated Summary Folder"
        tk.Label(
            card,
            text=subtitle,
            bg=card_bg,
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(fill="x", pady=(1, 8))

        badges_row = tk.Frame(card, bg=card_bg)
        badges_row.pack(fill="x", pady=(0, 10))
        for label_text, pill_bg, pill_fg in counts_meta:
            badge = tk.Label(
                badges_row,
                text=label_text,
                bg=pill_bg,
                fg=pill_fg,
                font=("Segoe UI", 8, "bold"),
                padx=7,
                pady=2,
            )
            badge.pack(side="left", padx=(0, 6))
            pills.add(badge)

        footer = tk.Frame(card, bg=card_bg)
        footer.pack(fill="x")
        tk.Label(
            footer,
            text=f"Size: {total_size_str}",
            bg=card_bg,
            fg=COLORS["text_soft"],
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(side="left")
        tk.Label(
            footer,
            text="Double-click",
            bg=card_bg,
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
            anchor="e",
        ).pack(side="right")

        def on_enter(_e):
            if self._selected_recording_folder != date_key:
                card.configure(highlightbackground=COLORS["border_strong"])
                self._set_card_background(card, COLORS["panel_hover"], skip_widgets=pills)

        def on_leave(_e):
            if self._selected_recording_folder != date_key:
                card.configure(highlightbackground=COLORS["border"])
                self._set_card_background(card, COLORS["panel_light"], skip_widgets=pills)

        def on_wheel(e):
            self.recordings_folder_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        self._bind_widget_tree(card, "<Button-1>", lambda _e, k=date_key: self._select_recording_folder(k))
        self._bind_widget_tree(card, "<Double-1>", lambda _e, k=date_key: self._open_recording_folder(k))
        self._bind_widget_tree(card, "<MouseWheel>", on_wheel)
        card.bind("<Enter>", on_enter)
        card.bind("<Leave>", on_leave)

        return card, pills

    def _create_file_type_icon(self, kind, size=(44, 44)):
        w, h = size
        scale = 3
        cw, ch = w * scale, h * scale
        img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        palette = {
            "video": ((30, 58, 138, 255), (59, 130, 246, 255)),
            "pdf": ((127, 29, 29, 255), (239, 68, 68, 255)),
            "text": ((6, 78, 59, 255), (16, 185, 129, 255)),
            "image": ((76, 29, 149, 255), (168, 85, 247, 255)),
            "other": ((30, 41, 59, 255), (100, 116, 139, 255)),
        }
        bg_col, border_col = palette.get(kind, palette["other"])

        draw.rounded_rectangle(
            [4, 4, cw - 4, ch - 4],
            radius=28,
            fill=bg_col,
            outline=border_col,
            width=4,
        )

        if kind == "video":
            # Play triangle
            draw.polygon(
                [
                    (int(cw * 0.39), int(ch * 0.30)),
                    (int(cw * 0.39), int(ch * 0.70)),
                    (int(cw * 0.71), int(ch * 0.50)),
                ],
                fill=(239, 246, 255, 255),
            )
        elif kind == "pdf":
            # Document sheet with red/white accent bar
            draw.rounded_rectangle(
                [int(cw * 0.28), int(ch * 0.22), int(cw * 0.72), int(ch * 0.78)],
                radius=10,
                fill=(254, 242, 242, 245),
            )
            draw.rounded_rectangle(
                [int(cw * 0.34), int(ch * 0.42), int(cw * 0.66), int(ch * 0.58)],
                radius=6,
                fill=(220, 38, 38, 255),
            )
        elif kind == "text":
            # Document sheet with text lines
            draw.rounded_rectangle(
                [int(cw * 0.28), int(ch * 0.22), int(cw * 0.72), int(ch * 0.78)],
                radius=10,
                fill=(236, 253, 245, 245),
            )
            for y_frac, w_frac in ((0.38, 0.64), (0.50, 0.64), (0.62, 0.52)):
                draw.rounded_rectangle(
                    [int(cw * 0.36), int(ch * y_frac), int(cw * w_frac), int(ch * (y_frac + 0.06))],
                    radius=3,
                    fill=(16, 185, 129, 255),
                )
        elif kind == "image":
            # Landscape frame with sun + mountain
            draw.rounded_rectangle(
                [int(cw * 0.24), int(ch * 0.26), int(cw * 0.76), int(ch * 0.74)],
                radius=10,
                outline=(243, 232, 255, 245),
                width=5,
            )
            draw.ellipse(
                [int(cw * 0.55), int(ch * 0.34), int(cw * 0.67), int(ch * 0.46)],
                fill=(243, 232, 255, 255),
            )
            draw.polygon(
                [
                    (int(cw * 0.30), int(ch * 0.68)),
                    (int(cw * 0.47), int(ch * 0.47)),
                    (int(cw * 0.68), int(ch * 0.68)),
                ],
                fill=(216, 180, 254, 245),
            )
        else:
            draw.rounded_rectangle(
                [int(cw * 0.30), int(ch * 0.24), int(cw * 0.70), int(ch * 0.76)],
                radius=10,
                outline=(226, 232, 240, 240),
                width=5,
            )

        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        img = img.resize((w, h), resample)
        return ImageTk.PhotoImage(img)

    def _set_recording_file_filter(self, filter_key):
        self._recording_file_filter = filter_key
        self._refresh_recordings_list()

    def _select_recording_file(self, path):
        self._selected_recording_path = path
        selected_key = str(path) if path is not None else None
        for key, info in self._file_cards.items():
            card = info["card"]
            pills = info["pills"]
            is_selected = key == selected_key
            bg = COLORS["panel_active"] if is_selected else COLORS["panel_light"]
            border = COLORS["accent"] if is_selected else COLORS["border"]
            card.configure(highlightbackground=border)
            self._set_card_background(card, bg, skip_widgets=pills)

    def _handle_play_requests(self):
        if self.closing:
            return
        while not self._play_requests.empty():
            path, index, ready = self._play_requests.get()
            if ready.set_running_or_notify_cancel():
                self._play_summary(path, index, ready)
        self.root.after(75, self._handle_play_requests)

    def _play_summary(self, path, cue_index=None, ready=None):
        try:
            if self._player and self._player.window.winfo_exists():
                self._player.close()
            self._player = SummaryPlayer(self.root, path, cue_index)
            if ready is not None:
                ready.set_result(True)
        except Exception as exc:
            if ready is not None:
                ready.set_exception(exc)
                return
            messagebox.showerror("Summary playback", str(exc), parent=self.root)

    def _open_recording_file(self, path):
        self._selected_recording_path = path
        if path and path.exists():
            if path.suffix.lower() == ".mp4":
                self._play_summary(path)
            else:
                self._open_path_with_os(path)
        else:
            self._open_summary_folder()

    def _download_single_recording_file(self, path):
        if not path or not path.exists():
            messagebox.showerror("Download Error", "The selected file could not be found.", parent=self.root)
            return

        ext = path.suffix.lower()
        filetypes = [
            ("PDF Summary", "*.pdf") if ext == ".pdf" else (("MP4 Video", "*.mp4") if ext == ".mp4" else ("Summary File", f"*{ext}")),
            ("All Files", "*.*"),
        ]

        save_dest = filedialog.asksaveasfilename(
            parent=self.root,
            title="Download Summary File",
            initialfile=path.name,
            defaultextension=ext,
            filetypes=filetypes,
        )
        if not save_dest:
            return

        shutil.copy2(path, save_dest)
        messagebox.showinfo(
            "Download Complete",
            f"Successfully downloaded:\n{Path(save_dest).name}\n\nSaved to:\n{save_dest}",
            parent=self.root,
        )
        self._add_event(f"Downloaded summary file: {Path(save_dest).name}.", category="info")

    def _build_file_card(self, parent, path, kind, type_label, pill_bg, pill_fg, size_str, mod_str):
        is_selected = self._selected_recording_path == path
        card_bg = COLORS["panel_active"] if is_selected else COLORS["panel_light"]
        border_col = COLORS["accent"] if is_selected else COLORS["border"]

        shell, card = glass_panel(parent, card_bg, padding=6, radius=13)
        card.configure(highlightthickness=1, highlightbackground=border_col,
                       padx=9, pady=6, cursor="hand2")
        pills = set()

        icon_lbl = tk.Label(
            card,
            image=self._file_type_icons.get(kind, self._file_type_icons["other"]),
            bg=card_bg,
        )
        icon_lbl.pack(side="left", padx=(0, 14))

        # Action buttons on right
        actions = tk.Frame(card, bg=card_bg)
        actions.pack(side="right", padx=(12, 0))
        pills.add(actions)

        dl_btn = GlassButton(
            actions,
            text="Download",
            command=lambda p=path: self._download_single_recording_file(p),
            bg=COLORS["panel_hover"],
            fg=COLORS["text_soft"],
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
        )
        dl_btn.pack(side="right", padx=(6, 0))
        pills.add(dl_btn)

        open_btn = GlassButton(
            actions,
            text={"video": "Play summary", "pdf": "View report"}.get(kind, "Open"),
            command=lambda p=path: self._open_recording_file(p),
            bg=COLORS["accent"],
            fg="white",
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=12,
            pady=5,
            cursor="hand2",
        )
        open_btn.pack(side="right")
        pills.add(open_btn)

        # File details in middle
        info_col = tk.Frame(card, bg=card_bg)
        info_col.pack(side="left", fill="both", expand=True)

        tk.Label(
            info_col,
            text=path.name,
            bg=card_bg,
            fg=COLORS["text"],
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill="x")

        meta_row = tk.Frame(info_col, bg=card_bg)
        meta_row.pack(fill="x", pady=(4, 0))

        type_pill = tk.Label(
            meta_row,
            text=type_label,
            bg=pill_bg,
            fg=pill_fg,
            font=("Segoe UI", 8, "bold"),
            padx=8,
            pady=2,
        )
        type_pill.pack(side="left", padx=(0, 10))
        pills.add(type_pill)

        tk.Label(
            meta_row,
            text=f"{size_str}   •   Modified {mod_str}",
            bg=card_bg,
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(side="left")

        def on_enter(_e):
            if self._selected_recording_path != path:
                card.configure(highlightbackground=COLORS["border_strong"])
                self._set_card_background(card, COLORS["panel_hover"], skip_widgets=pills)

        def on_leave(_e):
            if self._selected_recording_path != path:
                card.configure(highlightbackground=COLORS["border"])
                self._set_card_background(card, COLORS["panel_light"], skip_widgets=pills)

        def on_wheel(e):
            self.recordings_files_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        for w in (card, icon_lbl, info_col, meta_row):
            w.bind("<Button-1>", lambda _e, p=path: self._select_recording_file(p))
            w.bind("<Double-1>", lambda _e, p=path: self._open_recording_file(p))
            w.bind("<MouseWheel>", on_wheel)
        for child in info_col.winfo_children() + meta_row.winfo_children():
            if child not in pills:
                child.bind("<Button-1>", lambda _e, p=path: self._select_recording_file(p))
                child.bind("<Double-1>", lambda _e, p=path: self._open_recording_file(p))
                child.bind("<MouseWheel>", on_wheel)
        card.bind("<Enter>", on_enter)
        card.bind("<Leave>", on_leave)

        return card, pills

    def _nav_back_to_date_folders(self):
        self.current_recording_date_folder = None
        self._selected_recording_path = None
        self._recording_file_filter = "all"
        self._refresh_recordings_list()

    def _open_selected_recording(self):
        if self.current_recording_date_folder is None:
            if self._selected_recording_folder:
                self._open_recording_folder(self._selected_recording_folder)
            return

        if self._selected_recording_path is not None:
            self._open_recording_file(self._selected_recording_path)

    def _download_selected_recording(self):
        if self.current_recording_date_folder is None:
            date_key = self._selected_recording_folder
            if not date_key:
                messagebox.showinfo(
                    "Download Summary",
                    "Please select a folder to download.",
                    parent=self.root,
                )
                return

            target_dir = filedialog.askdirectory(
                parent=self.root,
                title=f"Choose folder to save summaries for {date_key}",
            )
            if not target_dir:
                return

            target_path = Path(target_dir) / date_key
            target_path.mkdir(parents=True, exist_ok=True)

            folder = Path(self.summary_settings["output_directory"])
            files = [
                p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() != ".txt" and not any(part.startswith(".") for part in p.relative_to(folder).parts)
            ]

            copied_count = 0
            for p in files:
                p_date = self._recording_date(folder, p)

                if p_date == date_key:
                    if p.resolve() != (target_path / p.name).resolve():
                        shutil.copy2(p, target_path / p.name)
                    copied_count += 1

            messagebox.showinfo(
                "Download Complete",
                f"Successfully downloaded {copied_count} summary files (Video & PDF) for {date_key} to:\n{target_path}",
                parent=self.root,
            )
            self._add_event(f"Downloaded {copied_count} summaries for {date_key} to {target_path.name}.", category="info")

        else:
            path = self._selected_recording_path
            if not path:
                messagebox.showinfo(
                    "Download Summary",
                    "Please select a file from the list to download.",
                    parent=self.root,
                )
                return
            self._download_single_recording_file(path)

    def _download_both_summaries(self):
        folder = Path(self.summary_settings["output_directory"])
        if not folder.exists():
            messagebox.showinfo("Download", "No summary output folder found.", parent=self.root)
            return

        date_key = self.current_recording_date_folder
        if date_key is None:
            date_key = self._selected_recording_folder

        title_msg = f"Choose folder to save Video and PDF summaries for {date_key}" if date_key else "Choose folder to save Video and PDF summaries"
        target_dir = filedialog.askdirectory(parent=self.root, title=title_msg)
        if not target_dir:
            return

        target_path = Path(target_dir)
        if date_key:
            target_path = target_path / date_key
            target_path.mkdir(parents=True, exist_ok=True)

        files = [
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() != ".txt" and not any(part.startswith(".") for part in p.relative_to(folder).parts)
        ]

        copied_count = 0
        for p in files:
            p_date = self._recording_date(folder, p)

            if date_key is None or p_date == date_key:
                destination = target_path if date_key else target_path / p_date
                destination.mkdir(parents=True, exist_ok=True)
                if p.resolve() != (destination / p.name).resolve():
                    shutil.copy2(p, destination / p.name)
                copied_count += 1

        if copied_count:
            messagebox.showinfo(
                "Download Complete",
                f"Successfully downloaded {copied_count} video and PDF summary files to:\n{target_path}",
                parent=self.root,
            )
            self._add_event(f"Downloaded {copied_count} video & PDF summary files to {target_path.name}.", category="info")
        else:
            messagebox.showinfo("Download", "No summary files found to download.", parent=self.root)

    @staticmethod
    def _recording_date(folder, path):
        for prefix in ("daily_summary_", "session_summary_", "summary_"):
            if path.name.startswith(prefix):
                try:
                    return datetime.strptime(path.name[len(prefix):][:8], "%Y%m%d").date().isoformat()
                except ValueError:
                    break
        for part in path.relative_to(folder).parts[:-1]:
            if len(part) == 10 and part.count("-") == 2:
                return part
        return datetime.fromtimestamp(path.stat().st_mtime).date().isoformat()

    def _refresh_recordings_list(self):
        folder = Path(self.summary_settings["output_directory"])
        for child in self.recordings_folder_inner.winfo_children():
            child.destroy()
        for child in self.recordings_files_inner.winfo_children():
            child.destroy()
        for child in self.recordings_filter_bar.winfo_children():
            child.destroy()
        self._recording_paths.clear()
        self._recording_folder_keys.clear()
        self._folder_cards.clear()
        self._file_cards.clear()

        if self.current_recording_date_folder is None:
            self.recordings_back_btn.pack_forget()
            self.recordings_files_view.pack_forget()
            self.recordings_folder_view.pack(fill="both", expand=True)
            self.recordings_path_label.configure(
                text=f"Folder: {folder}  •  Double-click a Dated Folder to view video & PDF summaries"
            )
        else:
            self.recordings_back_btn.pack(side="left", padx=(16, 0))
            self.recordings_folder_view.pack_forget()
            self.recordings_files_view.pack(fill="both", expand=True)
            self.recordings_path_label.configure(
                text=f"Folder: {folder}  /  {self.current_recording_date_folder}"
            )

        # Gather all recording files excluding hidden temporary work directories
        files = []
        if folder.exists():
            for p in folder.rglob("*"):
                if p.is_file() and p.suffix.lower() != ".txt" and not any(part.startswith(".") for part in p.relative_to(folder).parts):
                    files.append(p)

        # Group files into Dated Folders (YYYY-MM-DD)
        date_groups = {}
        for path in files:
            stat = path.stat()
            date_key = self._recording_date(folder, path)

            if date_key not in date_groups:
                date_groups[date_key] = []
            date_groups[date_key].append((path, stat, stat.st_mtime))

        # Sort dated folders in descending order (newest date first)
        sorted_dates = sorted(date_groups.keys(), reverse=True)

        if self.current_recording_date_folder is None:
            if not sorted_dates:
                self._selected_recording_folder = None
                empty = tk.Frame(self.recordings_folder_inner, bg=COLORS["panel"], pady=64)
                empty.pack(fill="both", expand=True)
                tk.Label(empty, image=self._big_folder_icon, bg=COLORS["panel"]).pack(pady=(0, 12))
                tk.Label(
                    empty,
                    text="No Dated Summary Folders Yet",
                    bg=COLORS["panel"],
                    fg=COLORS["text"],
                    font=("Segoe UI", 12, "bold"),
                ).pack()
                tk.Label(
                    empty,
                    text="Processed video and PDF summaries will appear here organized by date.",
                    bg=COLORS["panel"],
                    fg=COLORS["muted"],
                    font=("Segoe UI", 9),
                ).pack(pady=(4, 0))
                return

            if self._selected_recording_folder not in date_groups:
                self._selected_recording_folder = sorted_dates[0]

            self.recordings_folder_inner.configure(padx=12, pady=12)
            for date_key in sorted_dates:
                date_files = date_groups[date_key]
                v_count = sum(1 for p, _, _ in date_files if p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"))
                p_count = sum(1 for p, _, _ in date_files if p.suffix.lower() == ".pdf")
                img_count = sum(1 for p, _, _ in date_files if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

                counts_meta = []
                if v_count:
                    counts_meta.append((f"{v_count} Video", "#172554", "#93c5fd"))
                if p_count:
                    counts_meta.append((f"{p_count} PDF", COLORS["green_bg"], "#6ee7b7"))
                if img_count:
                    counts_meta.append((f"{img_count} Snapshot", COLORS["yellow_bg"], "#fcd34d"))
                if not counts_meta:
                    counts_meta.append((f"{len(date_files)} Files", COLORS["panel_hover"], COLORS["text_soft"]))

                total_bytes = sum(st.st_size for _, st, _ in date_files)
                size_mb = total_bytes / (1024.0 * 1024.0)
                total_size_str = (
                    f"{size_mb:.2f} MB" if size_mb >= 1.0 else f"{total_bytes / 1024.0:.1f} KB"
                )

                card, pills = self._build_folder_card(
                    self.recordings_folder_inner,
                    date_key,
                    counts_meta,
                    total_size_str,
                    len(date_files),
                )
                self._folder_cards[date_key] = {"card": card, "pills": pills}
                self._recording_folder_keys[date_key] = date_key

            self._layout_folder_cards()
            self.recordings_folder_canvas.yview_moveto(0)
        else:
            date_key = self.current_recording_date_folder
            date_files = sorted(date_groups.get(date_key, []), key=lambda x: x[2], reverse=True)

            # Classify files and compute counts for filter pills
            classified = []
            kind_counts = {"all": len(date_files), "final": 0, "video": 0, "pdf": 0, "text": 0, "image": 0}
            total_bytes = 0
            for path, stat, mtime in date_files:
                total_bytes += stat.st_size
                ext = path.suffix.upper().lstrip(".") or "FILE"
                if ext == "PDF":
                    kind = "pdf"
                    type_label = "PDF Summary Report"
                    pill_bg, pill_fg = COLORS["red_bg"], "#fca5a5"
                elif ext in ("MP4", "AVI", "MKV", "MOV"):
                    kind = "video"
                    type_label = "Video Summary"
                    pill_bg, pill_fg = "#172554", "#93c5fd"
                elif ext in ("TXT", "LOG", "JSON"):
                    kind = "text"
                    type_label = "Text Report"
                    pill_bg, pill_fg = COLORS["green_bg"], "#6ee7b7"
                elif ext in ("PNG", "JPG", "JPEG"):
                    kind = "image"
                    type_label = "Snapshot Image"
                    pill_bg, pill_fg = "#2e1065", "#d8b4fe"
                else:
                    kind = "other"
                    type_label = f"{ext} File"
                    pill_bg, pill_fg = COLORS["panel_hover"], COLORS["text_soft"]
                if path.name.startswith(("daily_summary_", "session_summary_")):
                    kind_counts["final"] += 1
                    type_label = f"{path.name.split('_')[0].title()} summary ({ext})"
                if kind in kind_counts:
                    kind_counts[kind] += 1
                classified.append((path, stat, mtime, kind, type_label, pill_bg, pill_fg))

            # Build filter pills bar
            filter_defs = [
                ("all", f"All ({kind_counts['all']})"),
                ("final", f"Final ({kind_counts['final']})"),
                ("video", f"Videos ({kind_counts['video']})"),
                ("pdf", f"PDFs ({kind_counts['pdf']})"),
                ("text", f"Text ({kind_counts['text']})"),
                ("image", f"Snapshots ({kind_counts['image']})"),
            ]
            for f_key, f_label in filter_defs:
                if f_key != "all" and kind_counts[f_key] == 0:
                    continue
                is_active = self._recording_file_filter == f_key
                GlassButton(
                    self.recordings_filter_bar,
                    text=f_label,
                    command=lambda k=f_key: self._set_recording_file_filter(k),
                    bg=COLORS["accent"] if is_active else COLORS["panel_hover"],
                    fg="white" if is_active else COLORS["text_soft"],
                    relief="flat",
                    font=("Segoe UI", 8, "bold"),
                    padx=12,
                    pady=4,
                    cursor="hand2",
                ).pack(side="left", padx=(0, 6))

            total_mb = total_bytes / (1024.0 * 1024.0)
            folder_size_str = (
                f"{total_mb:.2f} MB" if total_mb >= 1.0 else f"{total_bytes / 1024.0:.1f} KB"
            )
            tk.Label(
                self.recordings_filter_bar,
                text=f"{len(date_files)} item{'s' if len(date_files) != 1 else ''}  •  {folder_size_str}",
                bg=COLORS["panel_light"],
                fg=COLORS["muted"],
                font=("Segoe UI", 8, "bold"),
            ).pack(side="right")

            visible_files = [
                item for item in classified
                if self._recording_file_filter == "all" or item[3] == self._recording_file_filter
                or (self._recording_file_filter == "final" and
                    item[0].name.startswith(("daily_summary_", "session_summary_")))
            ]

            if not visible_files:
                self._selected_recording_path = None
                empty = tk.Frame(self.recordings_files_inner, bg=COLORS["panel"], pady=48)
                empty.pack(fill="both", expand=True)
                tk.Label(
                    empty,
                    text="No matching files in this folder",
                    bg=COLORS["panel"],
                    fg=COLORS["muted"],
                    font=("Segoe UI", 10),
                ).pack()
                return

            visible_paths = [item[0] for item in visible_files]
            if self._selected_recording_path not in visible_paths:
                self._selected_recording_path = visible_paths[0]

            self.recordings_files_inner.configure(padx=14, pady=12)
            for path, stat, mtime, kind, type_label, pill_bg, pill_fg in visible_files:
                file_size_kb = stat.st_size / 1024.0
                file_size_str = (
                    f"{file_size_kb / 1024.0:.2f} MB"
                    if file_size_kb >= 1024
                    else f"{file_size_kb:.1f} KB"
                )
                mod_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
                card, pills = self._build_file_card(
                    self.recordings_files_inner,
                    path,
                    kind,
                    type_label,
                    pill_bg,
                    pill_fg,
                    file_size_str,
                    mod_str,
                )
                card.master.pack(fill="x", pady=(0, 8))
                self._file_cards[str(path)] = {"card": card, "pills": pills, "path": path}
                self._recording_paths[str(path)] = path

            self.recordings_files_canvas.yview_moveto(0)

    def _set_analytics_filter(self, filter_key):
        self._analytics_filter = filter_key
        self._render_analytics_table()

    def _create_donut_chart_photo(self, slices, total_val, size=128):
        scale = 3
        cs = size * scale
        img = Image.new("RGBA", (cs, cs), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        pad = 12
        bbox = [pad, pad, cs - pad, cs - pad]
        hole_pad = int(cs * 0.27)
        hole_bbox = [hole_pad, hole_pad, cs - hole_pad, cs - hole_pad]

        if total_val <= 0:
            draw.ellipse(bbox, fill=(30, 41, 59, 255))
        else:
            start_angle = -90.0
            for _label, value, hex_color in slices:
                if value <= 0:
                    continue
                sweep = (value / total_val) * 360.0
                draw.pieslice(bbox, start=start_angle, end=start_angle + sweep, fill=hex_color)
                start_angle += sweep

        panel_rgb = tuple(int(COLORS["panel"].lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
        draw.ellipse(hole_bbox, fill=panel_rgb)

        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        img = img.resize((size, size), resample)
        return ImageTk.PhotoImage(img)

    def _draw_analytics_charts(self):
        counts = self._analytics_counts or {}
        bars = [
            ("Accidents", counts.get("accident", 0), COLORS["red"]),
            ("Illegal Parking", counts.get("illegal_parking", 0), COLORS["orange"]),
            ("Zone Entries", counts.get("unauthorized_entry", 0), COLORS["magenta"]),
            ("Group Forming", counts.get("group_forming", 0), COLORS["cyan"]),
        ]
        total_val = sum(v for _, v, _ in bars)

        # Horizontal bar chart
        canvas = self.analytics_canvas
        canvas.delete("all")
        w = max(canvas.winfo_width(), 360)
        max_val = max([val for _, val, _ in bars] + [1])
        label_w = 116
        right_pad = 86
        bar_area = max(80, w - label_w - right_pad)
        y = 10
        for label, value, color in bars:
            pct = (value / total_val * 100.0) if total_val > 0 else 0.0
            canvas.create_text(
                0, y + 10, text=label, fill=COLORS["text_soft"],
                font=("Segoe UI", 9, "bold"), anchor="w",
            )
            canvas.create_rectangle(
                label_w, y + 2, label_w + bar_area, y + 20,
                fill=COLORS["panel_light"], outline="",
            )
            fill_w = int((value / max_val) * bar_area) if value > 0 else 0
            if fill_w > 0:
                canvas.create_rectangle(
                    label_w, y + 2, label_w + max(6, fill_w), y + 20,
                    fill=color, outline="",
                )
            canvas.create_text(
                label_w + bar_area + 10, y + 11,
                text=f"{value}  ({pct:.0f}%)",
                fill=COLORS["text"], font=("Segoe UI", 9, "bold"), anchor="w",
            )
            y += 33

        # Donut chart + legend
        self._analytics_donut_photo = self._create_donut_chart_photo(bars, total_val, size=124)
        self.analytics_donut_label.configure(image=self._analytics_donut_photo)

        for child in self.analytics_legend_frame.winfo_children():
            child.destroy()
        for label, value, color in bars:
            pct = (value / total_val * 100.0) if total_val > 0 else 0.0
            row = tk.Frame(self.analytics_legend_frame, bg=COLORS["panel"])
            row.pack(fill="x", pady=3)
            tk.Label(
                row, text="●", bg=COLORS["panel"], fg=color, font=("Segoe UI", 10)
            ).pack(side="left", padx=(0, 6))
            tk.Label(
                row, text=label, bg=COLORS["panel"], fg=COLORS["text_soft"],
                font=("Segoe UI", 9), anchor="w"
            ).pack(side="left")
            tk.Label(
                row, text=f"{value} ({pct:.0f}%)", bg=COLORS["panel"], fg=COLORS["text"],
                font=("Segoe UI", 9, "bold"), anchor="e"
            ).pack(side="right")

    def _render_analytics_table(self):
        for child in self.analytics_filter_bar.winfo_children():
            child.destroy()

        events = self._analytics_events
        counts = self._analytics_counts
        total_events = len(events)
        filter_defs = [
            ("all", f"All ({total_events})"),
            ("accident", f"Accidents ({counts.get('accident', 0)})"),
            ("illegal_parking", f"Parking ({counts.get('illegal_parking', 0)})"),
            ("unauthorized_entry", f"Zone ({counts.get('unauthorized_entry', 0)})"),
            ("group_forming", f"Group ({counts.get('group_forming', 0)})"),
        ]
        for f_key, f_label in filter_defs:
            is_active = self._analytics_filter == f_key
            GlassButton(
                self.analytics_filter_bar,
                text=f_label,
                command=lambda k=f_key: self._set_analytics_filter(k),
                bg=COLORS["accent"] if is_active else COLORS["panel_hover"],
                fg="white" if is_active else COLORS["text_soft"],
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=11,
                pady=4,
                cursor="hand2",
            ).pack(side="left", padx=(0, 6))

        filtered = [
            ev for ev in events
            if self._analytics_filter == "all" or ev["event_type"] == self._analytics_filter
        ]
        tk.Label(
            self.analytics_filter_bar,
            text=f"Showing {len(filtered)} of {total_events} events",
            bg=COLORS["panel_light"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8, "bold"),
        ).pack(side="right")

        type_labels = {
            "accident": "Accident",
            "illegal_parking": "Illegal Parking",
            "unauthorized_entry": "Unauthorized Entry",
            "group_forming": "Group Forming",
        }
        for item in self.analytics_tree.get_children():
            self.analytics_tree.delete(item)
        for ev in filtered:
            ev_type = ev["event_type"]
            tag = (ev_type,) if ev_type in type_labels else ()
            self.analytics_tree.insert(
                "", "end",
                values=(
                    ev["timestamp"],
                    type_labels.get(ev_type, ev_type),
                    str(ev["severity"]).upper(),
                    ev["title"],
                    ev["zone"] or "—",
                    ev["details"],
                ),
                tags=tag,
            )

    def _refresh_analytics_page(self):
        counts = {
            "accident": 0,
            "illegal_parking": 0,
            "unauthorized_entry": 0,
            "group_forming": 0,
        }
        events = []
        if self.group_database is not None:
            try:
                counts = self.group_database.get_event_counts()
                events = self.group_database.get_security_events(limit=200)
            except sqlite3.Error:
                pass

        total_incidents = sum(counts.get(k, 0) for k in ("accident", "illegal_parking", "unauthorized_entry", "group_forming"))
        self._analytics_counts = counts
        self._analytics_events = events

        for key, lbl in self.analytics_kpis.items():
            val = total_incidents if key == "total" else counts.get(key, 0)
            lbl.configure(text=str(val))
            sub = self.analytics_kpi_subs.get(key)
            if sub is not None:
                if key == "total":
                    sub.configure(text=f"{len(events)} recent logged")
                else:
                    pct = (val / total_incidents * 100.0) if total_incidents > 0 else 0.0
                    sub.configure(text=f"{pct:.0f}% of total")

        self.analytics_canvas.update_idletasks()
        self._draw_analytics_charts()
        self._render_analytics_table()

    def _export_db_csv(self):
        if self.group_database is None:
            messagebox.showinfo("Export CSV", "Database unavailable.", parent=self.root)
            return
        events = self.group_database.get_security_events(limit=5000)
        if not events:
            messagebox.showinfo("Export CSV", "No recorded events in database yet.", parent=self.root)
            return
        file_path = filedialog.asksaveasfilename(
            parent=self.root,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            initialfile=f"cctv_security_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        )
        if not file_path:
            return
        try:
            with open(file_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["Timestamp", "Type", "Severity", "Title", "Zone", "Details"])
                for ev in events:
                    writer.writerow([
                        ev["timestamp"], ev["event_type"], ev["severity"],
                        ev["title"], ev["zone"], ev["details"],
                    ])
            messagebox.showinfo("Export complete", f"Saved to {file_path}", parent=self.root)
        except OSError as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.root)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _on_close(self):
        self.closing = True
        if self._listener:
            self._listener.shutdown()
            self._listener.server_close()
        if self._player and self._player.window.winfo_exists():
            self._player.close()
        self.running = False
        self.stream_started_at = None
        self._pending_preview.clear()
        self._stop_summary_recorder(wait=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    CCTVDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
