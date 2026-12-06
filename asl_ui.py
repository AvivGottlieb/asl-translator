"""
Drawing helpers for the ASL translator screen (used by amMergedH.py).

Everything is drawn into ONE OpenCV window, so it can go full screen:
  - shapes (cards, buttons, bars) are drawn with OpenCV
  - text is drawn with Pillow, which has nice smooth fonts
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Screen size we draw at (the window scales it to fit / full screen)
SCREEN_W, SCREEN_H = 1600, 900

# Colours (B, G, R) - dark theme
BG = (30, 24, 20)
CARD = (48, 40, 34)
CARD_LIGHT = (66, 56, 48)
BORDER = (90, 78, 68)
TEXT = (245, 240, 235)
MUTED = (170, 160, 150)
ACCENT = (255, 170, 60)       # blue-ish
GREEN = (120, 210, 90)
YELLOW = (60, 210, 250)
RED = (90, 90, 235)
PURPLE = (220, 120, 200)

_FONT_FILES = {False: [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
                       "DejaVuSans.ttf"],
               True: [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf",
                      "DejaVuSans-Bold.ttf"]}
_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        for path in _FONT_FILES[bold]:
            try:
                _fonts[key] = ImageFont.truetype(path, size)
                break
            except OSError:
                continue
        else:
            _fonts[key] = ImageFont.load_default()
    return _fonts[key]


def text_width(s, size, bold=False):
    return font(size, bold).getlength(s)


class Painter:
    """Collects text while the frame is built, then draws it all in one go.
    Each piece of text is drawn by Pillow only once and then reused (fast:
    the same words appear on every frame)."""

    def __init__(self):
        self.jobs = []
        self.cache = {}           # (text, size, bold, anchor) -> (dx, dy, mask)

    def text(self, xy, s, size=20, color=TEXT, bold=False, anchor="la"):
        self.jobs.append((xy, str(s), size, color, bold, anchor))

    def _sprite(self, s, size, bold, anchor):
        key = (s, size, bold, anchor)
        if key not in self.cache:
            if len(self.cache) > 3000:
                self.cache.clear()
            f = font(size, bold)
            l, t, r, b = f.getbbox(s, anchor=anchor)
            w, h = max(1, r - l), max(1, b - t)
            im = Image.new("L", (w, h), 0)
            ImageDraw.Draw(im).text((-l, -t), s, font=f, fill=255, anchor=anchor)
            self.cache[key] = (l, t, np.asarray(im, np.float32)[..., None] / 255)
        return self.cache[key]

    def render(self, img):
        H, W = img.shape[:2]
        for (x, y), s, size, color, bold, anchor in self.jobs:
            if not s.strip():
                continue
            dx, dy, m = self._sprite(s, size, bold, anchor)
            x0, y0 = int(x) + dx, int(y) + dy
            x1, y1 = x0 + m.shape[1], y0 + m.shape[0]
            cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if cx0 >= cx1 or cy0 >= cy1:
                continue
            mm = m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
            region = img[cy0:cy1, cx0:cx1]
            region[:] = (region * (1 - mm) + np.array(color, np.float32) * mm).astype(np.uint8)
        self.jobs = []
        return img


def rounded_rect(img, x, y, w, h, color, radius=14, thickness=-1):
    """Filled (thickness=-1) or outlined rectangle with round corners."""
    x, y, w, h, r = int(x), int(y), int(w), int(h), int(min(radius, w // 2, h // 2))
    if thickness < 0:
        cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
        cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
        for cx, cy in ((x + r, y + r), (x + w - r, y + r),
                       (x + r, y + h - r), (x + w - r, y + h - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        t = thickness
        cv2.line(img, (x + r, y), (x + w - r, y), color, t, cv2.LINE_AA)
        cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, t, cv2.LINE_AA)
        cv2.line(img, (x, y + r), (x, y + h - r), color, t, cv2.LINE_AA)
        cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, t, cv2.LINE_AA)
        for cx, cy, a in ((x + r, y + r, 180), (x + w - r, y + r, 270),
                          (x + r, y + h - r, 90), (x + w - r, y + h - r, 0)):
            cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, color, t, cv2.LINE_AA)


def progress_bar(img, x, y, w, h, fraction, color):
    rounded_rect(img, x, y, w, h, CARD_LIGHT, radius=h // 2)
    fraction = float(np.clip(fraction, 0, 1))
    if fraction > 0:
        rounded_rect(img, x, y, max(h, w * fraction), h, color, radius=h // 2)


class Button:
    def __init__(self, x, y, w, h, label, action, active=False, size=18):
        self.rect = (x, y, w, h)
        self.label, self.action, self.active, self.size = label, action, active, size

    def hit(self, px, py):
        x, y, w, h = self.rect
        return x <= px <= x + w and y <= py <= y + h

    def draw(self, img, painter, hover=False):
        x, y, w, h = self.rect
        color = ACCENT if self.active else (CARD_LIGHT if not hover else BORDER)
        rounded_rect(img, x, y, w, h, color, radius=10)
        painter.text((x + w / 2, y + h / 2), self.label, self.size,
                     BG if self.active else TEXT, bold=True, anchor="mm")


def paste_camera(canvas, frame, x, y, w, h):
    """Camera picture scaled to fit the box (keeps its shape)."""
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    nw, nh = int(fw * s), int(fh * s)
    small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = small
    return ox, oy, nw, nh


def wrap(text, size, max_width, bold=False):
    """Splits text into lines that fit. Returns [(start, end)] indexes."""
    f = font(size, bold)
    lines, start, last_space = [], 0, -1
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\n":
            lines.append((start, i))
            start, last_space = i + 1, -1
        else:
            if ch == " ":
                last_space = i
            if i > start and f.getlength(text[start:i + 1]) > max_width:
                if last_space >= start and ch != " ":
                    lines.append((start, last_space + 1))
                    start = last_space + 1
                else:
                    lines.append((start, i))
                    start = i
                last_space = -1
                continue          # measure this character again on the new line
        i += 1
    lines.append((start, len(text)))
    return lines


# ----------------------------------------------------------------------
# Clipboard (a hidden Tk window, only used for copy / paste)
# ----------------------------------------------------------------------
_tk_root = None


def _tk():
    global _tk_root
    if _tk_root is None:
        import tkinter as tk
        _tk_root = tk.Tk()
        _tk_root.withdraw()
    return _tk_root


def copy_text(s):
    try:
        r = _tk()
        r.clipboard_clear()
        r.clipboard_append(s)
        r.update()
        return True
    except Exception as e:
        print("Copy failed:", e)
        return False


def paste_text():
    try:
        return _tk().clipboard_get()
    except Exception:
        return ""


def close_clipboard():
    global _tk_root
    if _tk_root is not None:
        try:
            _tk_root.destroy()
        except Exception:
            pass
        _tk_root = None


# ----------------------------------------------------------------------
# Start screen: choose Presenting or Training
# ----------------------------------------------------------------------
def draw_menu(painter, hover=None):
    img = np.full((SCREEN_H, SCREEN_W, 3), BG, np.uint8)
    painter.text((SCREEN_W / 2, 150), "ASL  \u2192  English", 64, TEXT, True, "mm")
    painter.text((SCREEN_W / 2, 215), "Sign language to text, live from the camera",
                 26, MUTED, False, "mm")
    cards = [
        ("present", "1", "Presenting mode",
         ["Sign letters and words -", "they are written as text.", "",
          "Edit the text, copy it,", "see the history."], ACCENT),
        ("train", "2", "Training mode",
         ["Teach the program new", "letters, words and", "moving signs.", "",
          "Shows the library and", "debug information."], GREEN),
    ]
    buttons = []
    cw, ch, gap = 520, 420, 80
    x0 = (SCREEN_W - 2 * cw - gap) // 2
    for k, (action, key, title, lines, color) in enumerate(cards):
        x, y = x0 + k * (cw + gap), 290
        b = Button(x, y, cw, ch, "", action)
        buttons.append(b)
        rounded_rect(img, x, y, cw, ch, CARD_LIGHT if hover == action else CARD, 24)
        rounded_rect(img, x, y, cw, ch, color, 24, thickness=3 if hover == action else 1)
        rounded_rect(img, x + 30, y + 30, 56, 56, color, 14)
        painter.text((x + 58, y + 58), key, 32, BG, True, "mm")
        painter.text((x + 110, y + 58), title, 38, TEXT, True, "lm")
        for i, line in enumerate(lines):
            painter.text((x + 40, y + 130 + i * 40), line, 27, MUTED)
    painter.text((SCREEN_W / 2, 790), "Click a card, or press 1 / 2", 26, TEXT, False, "mm")
    painter.text((SCREEN_W / 2, 835), "F = full screen     Q = quit", 22, MUTED, False, "mm")
    return img, buttons
