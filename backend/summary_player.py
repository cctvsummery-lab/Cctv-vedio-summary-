from datetime import datetime
import shutil
import tempfile
import time
import tkinter as tk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from backend.summarization.playback import read_cues
from backend.glass import GlassButton, glass_panel


BG = "#090f19"
PANEL = "#111c2c"
EDGE = "#25354c"
TEXT = "#eef4ff"
MUTED = "#9bafc9"
BLUE = "#2966d9"
MINT = "#58e1c0"


def category(description):
    name = description.lower()
    for prefix, label, color in (
        ("unauthorized", "Restricted entry", "#ff8996"),
        ("accident", "Accident", "#ff8996"),
        ("illegal parking", "Parking violation", "#ffca7c"),
        ("group", "Group detected", "#bda5ff"),
    ):
        if name.startswith(prefix):
            return label, color
    return "Camera event", MINT


def clock(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    if minutes >= 60:
        return f"{minutes//60}:{minutes%60:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


class SummaryPlayer:
    """Review a snapshot so Windows can replace a running MP4 during playback."""

    def __init__(self, root, video, cue_index=None):
        self.tmp = None
        self.cap = None
        self.window = None
        try:
            self.cues = read_cues(video)
            source = video
            if video.name.startswith("summary_"):
                self.tmp = tempfile.TemporaryDirectory()
                source = Path(self.tmp.name) / video.name
                shutil.copyfile(video, source)
            self.cap = cv2.VideoCapture(str(source))
            self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            if self.count < 1 or self.fps <= 0:
                raise ValueError("Could not read the summary video.")
            self.frame = None
            self.timer = None
            self.speed = 1
            self.fullscreen = False
            self.dragging = False
            self.cards = []
            self.playing = True
            self.position = 0
            self.active = -1
            self.build(root, video)
            if cue_index is not None:
                self.jump(cue_index)
                # PDF viewers may activate the browser while dispatching the link.
                # Raise the mapped player briefly, then restore normal stacking.
                self.window.deiconify()
                self.window.attributes("-topmost", True)
                self.window.lift()
                self.window.focus_force()
                self.window.update_idletasks()
                self.window.after(1500, lambda: self.window.attributes("-topmost", False))
            else:
                self.render()
            self.timer = self.window.after(round(1000/self.fps), self.tick)
        except Exception:
            self.close()
            raise

    @staticmethod
    def action(parent, text, command, primary=False):
        return GlassButton(parent, text=text, command=command, font=("Segoe UI", 10, "bold"),
                         bg=BLUE if primary else EDGE, fg=TEXT, activebackground="#355883",
                         activeforeground="white", cursor="hand2", relief="flat", bd=0,
                         padx=12, pady=7, highlightthickness=0)

    def build(self, root, video):
        self.window = win = tk.Toplevel(root)
        win.title("Vision CCTV   /   Summary playback")
        win.geometry(f"{min(1240, root.winfo_screenwidth()-48)}x{min(760, root.winfo_screenheight()-90)}")
        win.minsize(760, 480)
        win.configure(bg=BG)
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<space>", self.toggle)
        win.bind("<Escape>", lambda _: self.expand() if self.fullscreen else self.close())
        win.bind("<F11>", lambda _: self.expand())
        win.bind("<Left>", lambda _: self.skip(-5))
        win.bind("<Right>", lambda _: self.skip(5))
        title = "Daily" if video.name.startswith("daily_") else (
            "Session" if video.name.startswith("session_") else "Running")
        self.header, header = glass_panel(win, PANEL, padding=6)
        header.configure(padx=12, pady=4)
        self.header.pack(fill="x", padx=6, pady=5)
        tk.Label(header, text="VISION", font=("Segoe UI", 11, "bold"),
                 bg=PANEL, fg=MINT).pack(side="left")
        tk.Frame(header, width=1, bg="#394861").pack(side="left", fill="y", padx=15, pady=4)
        tk.Label(header, text=f"{title} summary", font=("Segoe UI", 14, "bold"),
                 bg=PANEL, fg=TEXT).pack(side="left")
        self.events_button = self.action(header, "Hide events", self.toggle_panel)
        if self.cues:
            self.events_button.pack(side="right")
        date = self.cues[0]["timestamp"][:10] if self.cues else ""
        try:
            date = datetime.strptime(date, "%Y-%m-%d").strftime("%d %b %Y")
        except ValueError:
            pass
        tk.Label(header, text=date, font=("Segoe UI", 10), bg=PANEL,
                 fg=MUTED).pack(side="right", padx=16)

        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        main = tk.Frame(body, bg=BG)
        main.grid(row=0, column=0, sticky="nsew")
        main.grid_propagate(False)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(0, weight=1)
        self.screen = tk.Label(main, bg="#020509", bd=0, width=1, height=1, cursor="hand2")
        self.screen.grid(row=0, column=0, sticky="nsew")
        self.screen.bind("<Button-1>", self.toggle)
        self.screen.bind("<Configure>", self.paint)
        shell, dock = glass_panel(main, PANEL, padding=6)
        dock.configure(padx=8, pady=4)
        shell.grid(row=1, column=0, sticky="ew", padx=5, pady=5)
        self.bar = tk.Canvas(dock, bg=PANEL, height=30, highlightthickness=0, cursor="hand2")
        self.bar.pack(fill="x", pady=(0, 5))
        self.bar.bind("<Configure>", self.timeline)
        self.bar.bind("<Button-1>", self.scrub)
        self.bar.bind("<B1-Motion>", self.scrub)
        self.bar.bind("<ButtonRelease-1>", self.release_scrub)
        row = tk.Frame(dock, bg=PANEL)
        row.pack(fill="x")
        self.button = self.action(row, "Pause", self.toggle, True)
        self.button.pack(side="left", padx=(0, 6))
        for seconds in (-5, 5):
            self.action(row, f"{seconds:+}s", lambda n=seconds: self.skip(n)).pack(side="left", padx=2)
        self.expand_button = self.action(row, "Full screen", self.expand)
        self.expand_button.pack(side="right")
        self.rate = self.action(row, "1x", self.change_speed)
        self.rate.pack(side="right", padx=6)
        self.elapsed = tk.Label(row, bg=PANEL, fg=TEXT, font=("Consolas", 10))
        self.elapsed.pack(side="left", padx=8)
        row.bind("<Configure>", self.fit_controls)
        self.side, self.event_body = glass_panel(body, PANEL, padding=6)
        self.panel_visible = bool(self.cues)
        if self.cues:
            self.side.grid(row=0, column=1, sticky="ns", padx=(1, 0))
            self.build_events()
        win.update_idletasks()

    def fit_controls(self, event):
        # Keep the clock visible on small screens and at high Windows DPI.
        compact = event.width < 565
        for widget in event.widget.winfo_children():
            if isinstance(widget, tk.Button):
                widget.configure(padx=5 if compact else 12)
        self.expand_button.configure(text="F11" if compact else (
            "Exit full screen" if self.fullscreen else "Full screen"))

    def build_events(self):
        side = self.event_body
        top = tk.Frame(side, bg=PANEL)
        top.pack(fill="x", padx=16, pady=(16, 4))
        tk.Label(top, text="Event timeline", fg=TEXT, bg=PANEL,
                 font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(top, text=str(len(self.cues)), fg=MINT, bg="#183b40",
                 padx=8, font=("Segoe UI", 10, "bold")).pack(side="right")
        tk.Label(side, text="Camera time   /   Select to replay", fg=MUTED, bg=PANEL,
                 font=("Segoe UI", 9)).pack(anchor="w", padx=16, pady=(0, 14))
        self.canvas = canvas = tk.Canvas(side, width=283, height=1, bg=PANEL, highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        self.stack = stack = tk.Frame(canvas, bg=PANEL)
        slot = canvas.create_window(0, 0, anchor="nw", window=stack)
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(slot, width=e.width))
        stack.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        self.window.bind("<MouseWheel>", self.wheel)
        if len(self.cues) == 1:
            # Show the actual alert frame even while the pre-roll is playing.
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.cues[0]["frame"])
            ok, preview = self.cap.read()
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if ok:
                image = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
                image.thumbnail((270, 155), Image.Resampling.LANCZOS)
                self.preview = ImageTk.PhotoImage(image)
                thumb = tk.Label(stack, image=self.preview, bg="#020509", bd=0, cursor="hand2")
                thumb.pack(fill="x", padx=12, pady=(0, 6))
                thumb.bind("<Button-1>", lambda _: self.jump(0))
        for i, cue in enumerate(self.cues):
            label, color = category(cue["description"])
            shell, card = glass_panel(stack, "#19283d", padding=5, radius=12)
            card.configure(padx=8, pady=6, cursor="hand2", highlightthickness=1, highlightbackground=EDGE)
            shell.pack(fill="x", padx=8, pady=(0, 10))
            self.cards.append(card)
            stamp = tk.Label(card, text=cue["timestamp"][-8:], fg=TEXT, font=("Consolas", 12, "bold"))
            stamp.grid(row=0, column=0, sticky="w")
            offset = clock(cue["frame"]/self.fps)
            tk.Label(card, text=f"Play  {offset}", fg="#96c4ff",
                     font=("Segoe UI", 9, "bold")).grid(row=0, column=1, sticky="e")
            card.grid_columnconfigure(1, weight=1)
            tk.Label(card, text=label, fg=color, font=("Segoe UI", 10, "bold")).grid(
                row=1, column=0, columnspan=2, sticky="w", pady=(7, 0))
            detail = tk.Label(card, text=cue["description"], fg="#d2dfef", justify="left",
                              anchor="w", wraplength=235, font=("Segoe UI", 10))
            detail.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))
            card.bind("<Configure>", lambda e, d=detail: d.configure(wraplength=max(120, e.width-34)))
            for widget in (card, *card.winfo_children()):
                widget.configure(bg=card["bg"])
                widget.bind("<Button-1>", lambda _, n=i: self.jump(n))
                widget.bind("<Enter>", lambda _, n=i: self.style_card(n, True))
                widget.bind("<Leave>", lambda _, n=i: self.style_card(n))
        if len(self.cues) > 1:
            nav = tk.Frame(side, bg=PANEL)
            nav.pack(side="bottom", fill="x", padx=12, pady=12)
            for step, name in [(-1, "Previous"), (1, "Next")]:
                self.action(nav, name, lambda n=step: self.jump(
                    (self.active+n) % len(self.cues) if self.active >= 0 else (0 if n>0 else len(self.cues)-1)
                )).pack(side="left", expand=True, fill="x", padx=2)

    def wheel(self, event):
        if self.stack.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def style_card(self, index, hover=False):
        card = self.cards[index]
        selected = index == self.active
        color = "#19365b" if selected else ("#223751" if hover else "#19283d")
        card.configure(bg=color, highlightbackground="#499bff" if selected else EDGE)
        for label in card.winfo_children():
            label.configure(bg=color)

    def highlight(self, index):
        if index == self.active:
            return
        old, self.active = self.active, index
        if old >= 0:
            self.style_card(old)
        if index >= 0:
            self.style_card(index)
            card = self.cards[index]
            y = card.master.winfo_y()
            top = self.canvas.canvasy(0)
            if len(self.cues) > 1 and (y < top or y + card.winfo_height() > top + self.canvas.winfo_height()):
                self.canvas.yview_moveto(y / max(1, self.stack.winfo_height()))

    def toggle_panel(self):
        self.panel_visible = not self.panel_visible
        self.events_button.configure(text="Hide events" if self.panel_visible else "Show events")
        self.update_panel()

    def update_panel(self):
        if self.panel_visible and not self.fullscreen:
            self.side.grid()
        else:
            self.side.grid_remove()

    def expand(self):
        self.fullscreen = not self.fullscreen
        self.window.attributes("-fullscreen", self.fullscreen)
        self.expand_button.configure(text="Exit full screen" if self.fullscreen else "Full screen")
        if self.fullscreen:
            self.header.pack_forget()
        else:
            self.header.pack(fill="x", before=self.side.master, padx=6, pady=5)
        self.update_panel()

    def change_speed(self):
        self.speed = {1: 1.5, 1.5: 2, 2: 0.5, 0.5: 1}[self.speed]
        self.rate.configure(text=f"{self.speed}x")

    def jump(self, index):
        self.highlight(index)
        self.playing = True
        self.button.configure(text="Pause")
        self.seek(self.cues[index]["seek"])

    def seek(self, frame):
        self.position = max(0, min(self.count - 1, frame))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.position)
        self.render()

    def skip(self, seconds):
        self.highlight(-1)
        self.seek(self.position - 1 + round(seconds*self.fps))
        if not self.playing:
            self.button.configure(text="Play")

    def scrub(self, event):
        self.dragging = True
        self.highlight(-1)
        fraction = (event.x - 8) / max(1, self.bar.winfo_width() - 16)
        self.seek(round(fraction * (self.count - 1)))

    def release_scrub(self, _):
        self.dragging = False
        if not self.playing:
            self.button.configure(text="Play")

    def toggle(self, _=None):
        self.playing = not self.playing
        if self.playing and self.position >= self.count:
            self.highlight(-1)
            self.seek(0)
        self.button.configure(text="Pause" if self.playing else "Play")
        return "break"

    def render(self):
        ok, frame = self.cap.read()
        if not ok:
            self.playing = False
            self.button.configure(text="Replay")
            return
        self.frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.position += 1
        self.paint()
        self.timeline()
        self.elapsed.configure(text=f"{clock(self.position/self.fps)} / {clock(self.count/self.fps)}")
        for i, cue in enumerate(self.cues):
            if cue["frame"] == self.position-1 and (
                    self.active < 0 or self.cues[self.active]["frame"] < cue["frame"]):
                self.highlight(i)

    def paint(self, _=None):
        if self.frame is None:
            return
        scale = min(self.screen.winfo_width()/self.frame.width, self.screen.winfo_height()/self.frame.height)
        size = tuple(max(1, round(n * scale)) for n in self.frame.size)
        self.photo = ImageTk.PhotoImage(self.frame.resize(size, Image.Resampling.BILINEAR))
        self.screen.configure(image=self.photo)

    def timeline(self, _=None):
        width = max(1, self.bar.winfo_width()-16)
        self.bar.delete("all")
        x = 8 + width * max(0, self.position-1) / max(1, self.count-1)
        self.bar.create_line(8, 15, width+8, 15, fill="#394d69", width=6)
        self.bar.create_line(8, 15, x, 15, fill="#519cff", width=6)
        for cue in self.cues:
            marker = 8 + width * cue["frame"] / max(1, self.count-1)
            self.bar.create_line(marker, 7, marker, 23, fill=MINT, width=3)
        self.bar.create_oval(x-6, 9, x+6, 21, fill=TEXT, outline="")

    def tick(self):
        start = time.monotonic()
        if self.playing and not self.dragging:
            self.render()
        delay = max(1, round(1000 * (1/(self.fps*self.speed) - (time.monotonic()-start))))
        self.timer = self.window.after(delay, self.tick)

    def close(self):
        if self.cap is not None:
            self.cap.release()
        if self.window is not None:
            if self.timer:
                self.window.after_cancel(self.timer)
            self.window.destroy()
        if self.tmp is not None:
            self.tmp.cleanup()
