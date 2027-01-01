"""Glass surfaces for the monitor. Compositing stays outside the CCTV frame pipeline."""
import tkinter as tk
from tkinter import font as tkfont
from pathlib import Path
import os

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageTk


def _surface(size, color, radius, hover=False):
    w, h = size
    base = np.array(ImageColor.getrgb(color), dtype=float)
    y, x = np.mgrid[0:1:32j, 0:1:64j]
    light = (1-y)**3 * 16 + 9 * (1-x) + (12 if hover else 0)
    pixels = base + light[..., None] + (x*y)[..., None] * [9, 1, 20]
    tint = Image.fromarray(np.clip(pixels, 0, 255).astype("uint8")).resize(size)
    mask = Image.new("L", (w*2, h*2))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w*2-1, h*2-1), radius*2, fill=255)
    tint.putalpha(mask.resize(size, Image.Resampling.LANCZOS))
    draw = ImageDraw.Draw(tint)
    rim = tuple(np.minimum(base + [48, 58, 69], 255).astype(int))
    draw.rounded_rectangle((0, 0, w-1, h-1), radius, outline=rim)
    if w > 2*radius:
        draw.line((radius, 0, w-radius, 0), fill=tuple(np.minimum(base+85, 255).astype(int)))
    return tint


class GlassButton(tk.Button):
    """Retain Tk button commands, keyboard access and state while styling the face."""

    def __init__(self, parent, **options):
        font = tkfont.Font(root=parent, font=options["font"])
        self.face_font = font
        self.inset = options.pop("padx", 8)
        width = font.measure(options["text"]) + 2*self.inset
        height = font.metrics("linespace") + 2*options.pop("pady", 6) + 4
        self.tint = options.pop("bg")
        self.hover = False
        self._face_key = None
        options.update(bg=parent["bg"], activebackground=parent["bg"], bd=0, highlightthickness=0,
                       padx=0, pady=0, width=width, height=height, compound="center")
        self.face = ImageTk.PhotoImage(Image.new("RGBA", (1, 1)), master=parent)
        super().__init__(parent, image=self.face, **options)
        self.bind("<Configure>", self.paint)
        self.bind("<Enter>", lambda _: self.set_hover(True))
        self.bind("<Leave>", lambda _: self.set_hover(False))
        self.bind("<FocusIn>", self.paint)
        self.bind("<FocusOut>", self.paint)

    def set_hover(self, value):
        self.hover = value
        self.paint()

    def configure(self, cnf=None, **options):
        # Native image buttons size in pixels. Re-measure changing captions and padding.
        if "padx" in options or "text" in options:
            self.inset = options.pop("padx", self.inset)
            caption = options.get("text", self["text"])
            options.setdefault("width", self.face_font.measure(caption) + 2*self.inset)
        tint = options.pop("bg", None)
        if tint:
            self.tint = tint
        result = super().configure(cnf, **options) if cnf or options or not tint else None
        if tint:
            self.paint()
        return result

    def paint(self, _event=None):
        w, h = self.winfo_width(), self.winfo_height()
        if min(w, h) < 5:
            return
        highlight = self.hover or self.focus_get() == self
        key = (w, h, self.tint, highlight)
        if key == self._face_key:
            return
        self._face_key = key
        image = _surface((w, h), self.tint, min(10, h//3), highlight)
        self.face = ImageTk.PhotoImage(image, master=self)
        super().configure(image=self.face)


def glass_panel(parent, color, padding=9, radius=16):
    """A rounded, reflective perimeter around an opaque native widget group."""
    shell = tk.Frame(parent, bg=parent["bg"])
    background = tk.Label(shell, bg=parent["bg"], bd=0, highlightthickness=0)
    background.place(x=0, y=0, relwidth=1, relheight=1)
    inner = tk.Frame(shell, bg=color)
    inner.pack(fill="both", expand=True, padx=padding, pady=padding)

    timer = None
    painted_size = None

    def resize(event):
        nonlocal timer
        if timer is not None:
            shell.after_cancel(timer)
            timer = None
        size = (event.width, event.height)
        if min(size) < 6 or size == painted_size:
            return
        # Coalesce rapid resize events instead of rebuilding a full-panel image per pixel.
        timer = shell.after(55 if painted_size else 0, paint, *size)

    def paint(width, height):
        nonlocal timer, painted_size
        timer = None
        painted_size = (width, height)
        image = _surface(painted_size, color, radius)
        # Fade the reflection into the native content area without a square seam.
        fade = Image.new("L", image.size)
        draw = ImageDraw.Draw(fade)
        for inset in range(2, min(padding + 1, width//2, height//2)):
            draw.rounded_rectangle(
                (inset, inset, width-inset-1, height-inset-1),
                max(0, radius-inset), fill=round(255*(inset-1)/(padding-1)),
            )
        image.paste(color, (0, 0, *image.size), fade)
        background.face = ImageTk.PhotoImage(image, master=shell)
        background.configure(image=background.face)

    shell.bind("<Configure>", resize)
    shell.bind("<Destroy>", lambda _: shell.after_cancel(timer) if timer else None)
    return shell, inner


def _font(size, bold=False):
    directory = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    try:
        return ImageFont.truetype(str(directory / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)
    except OSError:
        return ImageFont.load_default()


def standby(width, height):
    """Low-resolution light field, sharp viewfinder and a frosted standby panel."""
    y, x = np.mgrid[0:1:110j, 0:1:160j]
    blue = np.exp(-((x-.1)**2+(y-.12)**2)*4)
    violet = np.exp(-((x-.91)**2+(y-.77)**2)*5)
    mint = np.exp(-((x-.36)**2+(y-1.1)**2)*9)
    colors = ([7, 15, 35] + blue[..., None]*[6, 54, 76]
              + violet[..., None]*[48, 22, 81] + mint[..., None]*[1, 38, 44])
    image = Image.fromarray(colors.astype("uint8")).resize((width, height), Image.Resampling.BICUBIC)
    if width < 260 or height < 145:
        return image
    d = ImageDraw.Draw(image, "RGBA")
    cx, cy = width//2, height//2
    for px in range(cx % 30, width, 30):
        for py in range(cy % 30, height, 30):
            d.ellipse((px, py, px+1, py+1), fill=(174, 222, 255, 34))
    for sx in (-1, 1):
        for sy in (-1, 1):
            px, py = cx+sx*(cx-24), cy+sy*(cy-24)
            d.line([(px-sx*23, py), (px, py), (px, py-sy*23)], fill=(169, 225, 255, 115), width=2)
    half = min(194, (width-30)//2)
    tall = min(105, (height-14)//2)
    rect = (cx-half, cy-tall, cx+half, cy+tall)
    d.rounded_rectangle(rect, 26, fill=(168, 204, 255, 24), outline=(189, 225, 255, 82))
    d.line((cx-half+26, cy-tall, cx+half-26, cy-tall), fill=(220, 248, 255, 122))
    iy = cy - tall//2 + 4
    d.ellipse((cx-29, iy-29, cx+29, iy+29), fill=(73, 208, 255, 36), outline=(143, 229, 255, 112))
    d.rounded_rectangle((cx-16, iy-10, cx+6, iy+10), 5, outline="#a5edff", width=2)
    d.line([(cx+6, iy-4), (cx+15, iy-9), (cx+15, iy+9), (cx+6, iy+4)], fill="#a5edff", width=2)
    d.text((cx, cy+12), "Camera offline", anchor="mm", font=_font(21, True), fill="#f5f9ff")
    note = "Choose a source and start live view" if width > 340 else "Start live view to connect"
    d.text((cx, cy+43), note, anchor="mm", font=_font(15), fill="#c0d6ec")
    return image
