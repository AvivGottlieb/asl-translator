"""
ASL translator - everything in one file.

The camera recognises American Sign Language (letters and words) and writes it
as English text. The program sees the signer's face (age group, gender and
mood) and reads the text out loud in a matching voice: natural human voices
from ElevenLabs with real emotion (an angry face really shouts), or the
Windows voice when there is no key / internet.

Run:   py -3.12 asl_translator.py
Setup: py -3.12 -m pip install -r requirements.txt
Natural voices: put your ElevenLabs key in ELEVENLABS_API_KEY (see README).
"""
import cv2, hashlib, json, math, os, queue, re, shutil, subprocess, tempfile, threading, time, urllib.error, urllib.request, wave, zipfile
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from collections import Counter, deque
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

os.chdir(os.path.dirname(os.path.abspath(__file__)))   # data folders are next to this file


##############################################################################
# SCREEN DESIGN (menu, cards, buttons, text)
##############################################################################
#
# Drawing helpers for the ASL translator screen (used by amMergedH.py).
#
# Everything is drawn into ONE OpenCV window, so it can go full screen:
#   - shapes (cards, buttons, bars) are drawn with OpenCV
#   - text is drawn with Pillow, which has nice smooth fonts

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


##############################################################################
# FACE -> AGE + GENDER (which voice to use)
##############################################################################
#
# Face -> age group + gender, used to choose the speaking voice.
#
# 1. MediaPipe finds the face in the camera picture.
# 2. The face is cropped to 96x96 and given to InsightFace's "genderage" model,
#    which returns an estimated age and gender.
# 3. The last few seconds of readings are averaged, so the result is steady but
#    still follows whoever is in front of the camera; when a different person
#    appears it starts again. V changes it by hand if the guess is wrong.
#
# Nothing is saved: no face pictures, no numbers - everything stays in memory.
# Note: InsightFace's pretrained models are licensed for non-commercial
# research use only (fine for a hackathon).

try:
    import onnxruntime as ort
except ImportError:          # face part is switched off, hands still work
    ort = None

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL_PATH = os.path.join(HERE, "blaze_face_short_range.tflite")
FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                  "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
AGE_MODEL_PATH = os.path.join(HERE, "genderage.onnx")
AGE_MODEL_ZIP_URL = ("https://github.com/deepinsight/insightface/releases/"
                     "download/v0.7/buffalo_s.zip")     # official InsightFace models

ANALYZE_EVERY_N_FRAMES = 3     # run the age model every N frames (saves CPU)
WINDOW_READINGS = 15           # the voice uses the last N readings (keeps updating)
MIN_READINGS = 6               # readings needed before a first guess is shown
FORGET_AFTER_SECONDS = 1.0     # no face this long = new person, start again
NEW_PERSON_JUMP = 0.6          # face moved more than this x its width = new person
TEEN_MAX_AGE = 20              # under this age -> teen
ADULT_MAX_AGE = 60             # under this age -> adult, otherwise elderly
INPUT_MEAN, INPUT_STD = 0.0, 1.0   # genderage.onnx normalises inside the model

# Index = age group * 2 + (0 = male, 1 = female)
VOICES = [("נער", "Teen boy"), ("נערה", "Teen girl"),
          ("מבוגר", "Adult man"), ("מבוגרת", "Adult woman"),
          ("זקן", "Elderly man"), ("זקנה", "Elderly woman")]

FONT_PATH = r"C:\Windows\Fonts\arial.ttf"    # has Hebrew letters


def _download(url, path, what):
    print(f"Downloading {what}...")
    def hook(blocks, block_size, total):
        if total > 0 and blocks % 200 == 0:
            print(f"  {min(100, blocks * block_size * 100 // total)}%", end="\r")
    urllib.request.urlretrieve(url, path, hook)
    print(f"  done: {os.path.basename(path)}")


def ensure_models():
    """Download the two small model files the first time (once)."""
    if not os.path.exists(FACE_MODEL_PATH):
        _download(FACE_MODEL_URL, FACE_MODEL_PATH, "face finder model (0.2 MB)")
    if not os.path.exists(AGE_MODEL_PATH):
        # genderage.onnx (~1.3 MB) only comes inside InsightFace's model pack:
        # download the pack, keep only that file, delete the rest.
        fd, tmp = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        try:
            _download(AGE_MODEL_ZIP_URL, tmp, "age/gender model pack (122 MB, once)")
            with zipfile.ZipFile(tmp) as z:
                name = next(n for n in z.namelist() if n.endswith("genderage.onnx"))
                with open(AGE_MODEL_PATH, "wb") as out:
                    out.write(z.read(name))
        finally:
            os.remove(tmp)


def category(age, male_prob):
    group = 0 if age < TEEN_MAX_AGE else 1 if age < ADULT_MAX_AGE else 2
    return group * 2 + (0 if male_prob >= 0.5 else 1)


class FaceVoice:
    """Finds the face, estimates age + gender, and picks one of VOICES."""

    def __init__(self):
        self.enabled = ort is not None
        if not self.enabled:
            print("Face/voice detection is off: install it with "
                  "'py -3.12 -m pip install onnxruntime'")
            return
        ensure_models()
        # Models are loaded from bytes, so Hebrew folder names don't matter.
        with open(FACE_MODEL_PATH, "rb") as f:
            self.detector = vision.FaceDetector.create_from_options(
                vision.FaceDetectorOptions(
                    base_options=mp_python.BaseOptions(model_asset_buffer=f.read()),
                    running_mode=vision.RunningMode.VIDEO,
                    min_detection_confidence=0.6))
        with open(AGE_MODEL_PATH, "rb") as f:
            self.session = ort.InferenceSession(
                f.read(), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = self.session.get_inputs()[0].shape[2] or 96
        self.font = None
        try:
            from PIL import ImageFont
            self.font = ImageFont.truetype(FONT_PATH, 34)
        except Exception:
            pass
        self.reset()
        print("Face/voice detection is on.")

    # -- state ------------------------------------------------------------
    def reset(self):
        """Forget everything about the current person."""
        self.readings = []          # last WINDOW_READINGS (age, male_probability)
        self.auto = None            # VOICES index guessed from the face
        self.manual = None          # VOICES index chosen with V
        self.presses = 0
        self.box = None             # face box shown on screen
        self.last_box = None        # last face box (to notice a different person)
        self.last_seen = 0.0
        self.age = None

    @property
    def voice(self):
        """Index into VOICES, or None while still deciding."""
        return self.manual if self.manual is not None else self.auto

    def cycle(self):
        """V key: step through the six voices, then back to automatic."""
        if not self.enabled:
            return
        others = len(VOICES) - (1 if self.auto is not None else 0)
        if self.manual is None:
            self.presses = 1
            self.manual = 0 if self.auto is None else (self.auto + 1) % len(VOICES)
        elif self.presses >= others:
            self.manual = None                      # full circle -> automatic
        else:
            self.presses += 1
            self.manual = (self.manual + 1) % len(VOICES)

    # -- per frame ----------------------------------------------------------
    def estimate(self, frame_bgr, box):
        """Age (years) and probability of male for one face box."""
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        s = self.input_size / (max(w, h) * 1.5)       # same crop as InsightFace
        M = np.array([[s, 0, self.input_size / 2 - s * cx],
                      [0, s, self.input_size / 2 - s * cy]], dtype=np.float32)
        crop = cv2.warpAffine(frame_bgr, M, (self.input_size, self.input_size),
                              borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / INPUT_STD,
                                     (self.input_size, self.input_size),
                                     (INPUT_MEAN,) * 3, swapRB=True)
        pred = self.session.run(None, {self.input_name: blob})[0][0]
        g = np.exp(pred[:2] - pred[:2].max())
        male_prob = float(g[1] / g.sum())            # index 1 = male
        return float(pred[2] * 100), male_prob

    def update(self, frame_bgr, mp_img, ts, frame_counter, box="detect"):
        """box="detect": find the face here. Or pass the face box (x, y, w, h)
        from another face tracker (saves CPU), or None = no face visible."""
        if not self.enabled or frame_counter % ANALYZE_EVERY_N_FRAMES:
            return
        now = time.time()
        if isinstance(box, str):
            faces = self.detector.detect_for_video(mp_img, ts).detections
            box = None
            if faces:
                b = max(faces, key=lambda d: d.bounding_box.width *
                        d.bounding_box.height).bounding_box   # biggest = closest
                box = (b.origin_x, b.origin_y, b.width, b.height)
        if box is None:
            self.box = None
            if self.last_seen and now - self.last_seen > FORGET_AFTER_SECONDS:
                self.reset()                          # person left
            return

        # A face that suddenly appears somewhere else = a different person
        if self.last_box is not None:
            (x0, y0, w0, h0), (x1, y1, w1, h1) = self.last_box, box
            jump = np.hypot((x1 + w1 / 2) - (x0 + w0 / 2), (y1 + h1 / 2) - (y0 + h0 / 2))
            if jump > NEW_PERSON_JUMP * w0:
                self.reset()
        self.box = self.last_box = box
        self.last_seen = now

        # Keep only the latest readings, so the voice follows whoever is there
        self.readings = (self.readings + [self.estimate(frame_bgr, box)])[-WINDOW_READINGS:]
        if len(self.readings) >= MIN_READINGS:
            ages, males = zip(*self.readings)
            self.age = float(np.median(ages))
            new = category(self.age, float(np.mean(males)))
            if new != self.auto:
                print(f"Voice: {VOICES[new][1]} "
                      f"(age ~{self.age:.0f}, male {np.mean(males):.0%})")
            self.auto = new

    def draw(self, frame):
        """Draws the face box and the chosen voice. Returns the frame."""
        if not self.enabled:
            return frame
        if self.box is not None:
            x, y, w, h = map(int, self.box)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (200, 200, 0), 2)
            if self.voice is None:
                text = f"Analyzing face {len(self.readings)}/{MIN_READINGS}"
            else:
                text = VOICES[self.voice][1] + (" (manual)" if self.manual is not None
                                                else f" (~{self.age:.0f})")
            cv2.putText(frame, text, (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)
        if self.voice is not None and self.font is not None:
            frame = self._hebrew(frame, f"קול: {VOICES[self.voice][0]}"
                                 + (" - ידני" if self.manual is not None else ""))
        return frame

    def _hebrew(self, frame, text):
        """OpenCV can't write Hebrew, so Pillow draws it (right-to-left)."""
        from PIL import Image, ImageDraw
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        rtl = text[::-1]                 # Pillow here draws left-to-right only
        width = draw.textlength(rtl, font=self.font)
        draw.text((img.width - width - 15, 45), rtl, font=self.font,
                  fill=(255, 220, 0), stroke_width=2, stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def close(self):
        if self.enabled:
            self.detector.close()


##############################################################################
# WINDOWS VOICE (backup when there is no internet / key)
##############################################################################
#
# Speaks recognised letters in a voice that matches the person (face_age_gender).
#
# Uses the voices that come with Windows (David = male, Zira = female), so it
# works offline and needs nothing extra installed except sounddevice.
# Windows can only change a voice's pitch a little, so the sound is made here:
#   1. Windows "says" the letter into a short sound clip (in memory, cached).
#   2. Python raises the pitch (younger) or lowers it (older) by stretching the
#      clip, and the speaking speed is corrected so it isn't a chipmunk.
#   3. The clip is played in a background thread - the camera never waits.

try:
    import sounddevice as sd
except ImportError:
    sd = None

# One style per voice in face_age_gender.VOICES (same order):
#   (Windows voice, pitch factor, speed: 0 = normal, minus = slower)
VOICE_STYLES = [
    ("Microsoft David Desktop", 1.35,  1),   # Teen boy:    higher, a bit quicker
    ("Microsoft Zira Desktop",  1.15,  1),   # Teen girl:   higher, a bit quicker
    ("Microsoft David Desktop", 1.00,  0),   # Adult man:   normal
    ("Microsoft Zira Desktop",  1.00,  0),   # Adult woman: normal
    ("Microsoft David Desktop", 0.88, -3),   # Elderly man:   lower, slower
    ("Microsoft Zira Desktop",  0.85, -3),   # Elderly woman: lower, slower
]
DEFAULT_VOICE = 2              # used while the face is still being analysed

# Tone of voice for each facial mood (on top of the age / gender voice):
#   pitch  = x pitch            speed  = + faster / - slower (Windows steps)
#   volume = loudness (0-1)     curve  = pitch at the start -> at the end
#   vibrato = pitch shake       effect = sound colour       end = punctuation
MOOD_TONES = {
    #           pitch speed volume  curve         vibrato effect    end
    "NEUTRAL": (1.00,  0,   0.70, (1.00, 1.00), 0.00, None,      ""),
    "HAPPY":   (1.20,  2,   0.85, (0.92, 1.18), 0.00, "bright",  "!"),  # high, rising, lively
    "SAD":     (0.84, -4,   0.35, (1.04, 0.86), 0.00, "soft",    "."),  # low, falling, slow, quiet
    "ANGRY":   (1.22,  3,   1.00, (1.15, 0.92), 0.00, "shout",   "!"),  # SHOUTING: loud, high,
                                                                         # fast, rough
    "WORRIED": (1.08, -1,   0.55, (1.00, 1.06), 0.05, "tremble", "?"),  # shaky, unsure
}
LETTER_SLOWER = -2             # letters are said a bit slower, so they're clear
VOLUME = 0.9                   # loudness of every clip (1.0 = maximum)
LEAD_SILENCE = 0.08            # seconds of silence before each letter

# How each letter is said (a single "A" is often read as the word "a")
LETTER_SOUNDS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", [
    "ay", "bee", "see", "dee", "ee", "eff", "jee", "aitch", "eye", "jay",
    "kay", "el", "em", "en", "oh", "pee", "cue", "are", "ess", "tee",
    "you", "vee", "double you", "ex", "why", "zee"]))

# Small PowerShell program that stays open and turns text into .wav files
_PS_SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
while ($null -ne ($line = [Console]::In.ReadLine())) {
    $voice, $rate, $path, $text = $line.Split('|', 4)
    try {
        $s.SelectVoice($voice); $s.Rate = [int]$rate
        $s.SetOutputToWaveFile($path); $s.Speak($text); $s.SetOutputToNull()
        [Console]::Out.WriteLine('ok')
    } catch { $s.SetOutputToNull(); [Console]::Out.WriteLine('error') }
    [Console]::Out.Flush()
}
"""


class Speaker:
    def __init__(self):
        self.enabled = False
        self.muted = False
        self.cache = {}                     # (voice, text) -> (samples, rate)
        if sd is None:
            print("Sound is off: install it with 'py -3.12 -m pip install sounddevice'")
            return
        try:
            self.proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_SCRIPT],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            print("Sound is off:", e)
            return
        fd, self.wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        # One sound channel stays open the whole time (playing silence between
        # letters). Opening it again for every letter makes Windows swallow
        # the start of the sound - and a letter is only ~0.3 s long.
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.buf, self.pos = np.zeros(0, np.float32), 0
        try:
            self.out_rate = int(sd.query_devices(kind="output")["default_samplerate"])
            self.stream = sd.OutputStream(samplerate=self.out_rate, channels=1,
                                          dtype="float32", latency="high",
                                          callback=self._play_callback)
            self.stream.start()
        except Exception as e:
            print("Sound is off (no speakers found?):", e)
            self.proc.kill()
            return
        self.jobs = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        self.enabled = True
        print("Sound is on (S = mute).")

    def say(self, letter, voice, mood="NEUTRAL"):
        """Queue a letter to be spoken. voice = index into VOICE_STYLES or None,
        mood = a key of MOOD_TONES. Letters may be skipped if the speaker is
        behind (it catches up)."""
        if not self.enabled or self.muted:
            return
        text = LETTER_SOUNDS.get(letter.upper(), letter)
        self.jobs.put((DEFAULT_VOICE if voice is None else voice, text,
                       mood if mood in MOOD_TONES else "NEUTRAL", True))

    def say_text(self, text, voice, mood="NEUTRAL"):
        """Queue a word / sentence. These are never skipped."""
        text = " ".join(text.replace("_", " ").split()).lower()
        if not self.enabled or self.muted or not text:
            return
        mood = mood if mood in MOOD_TONES else "NEUTRAL"
        text += MOOD_TONES[mood][-1]       # "!" / "?" changes Windows' intonation
        self.jobs.put((DEFAULT_VOICE if voice is None else voice, text, mood, False))

    def toggle_mute(self):
        self.muted = not self.muted
        print("Sound muted." if self.muted else "Sound on.")

    # -- background thread ---------------------------------------------------
    def _play_callback(self, out, frames, time_info, status):
        """Called by the sound card all the time; gives it the next piece."""
        with self.lock:
            piece = self.buf[self.pos:self.pos + frames]
            self.pos += len(piece)
            finished = self.pos >= len(self.buf)
        out[:len(piece), 0] = piece
        out[len(piece):, 0] = 0             # nothing to say -> silence
        if finished:
            self.done.set()

    def _worker(self):
        try:                                # first use of Windows voices is slow:
            self._clip(DEFAULT_VOICE, "ay") # do it now, not on the first letter
        except Exception as e:
            print("Sound error:", e)
        while True:
            job = self.jobs.get()
            if job is None:
                return
            voice, text, mood, droppable = job
            if droppable and not self.jobs.empty():
                continue                    # behind: skip this letter, not words
            try:
                samples = self._clip(voice, text, mood)
                self.done.clear()
                with self.lock:
                    self.buf, self.pos = samples, 0
                self.done.wait(len(samples) / self.out_rate + 1.0)
            except Exception as e:          # never crash the camera program
                print("Sound error:", e)

    def _clip(self, voice, text, mood="NEUTRAL"):
        key = (voice, text, mood)
        if key not in self.cache:
            name, pitch, speed = VOICE_STYLES[voice]
            m_pitch, m_speed, volume, curve, vibrato, effect, _ = MOOD_TONES[mood]
            pitch, speed = pitch * m_pitch, speed + m_speed     # age/gender + mood
            # Raising the pitch by stretching also speeds the clip up, so ask
            # Windows to speak slower by the same amount (rate 10 = 3x faster).
            avg = pitch * (curve[0] + curve[1]) / 2
            rate = round(speed + LETTER_SLOWER - 10 * math.log(avg) / math.log(3))
            rate = max(-10, min(10, rate))
            self.proc.stdin.write(f"{name}|{rate}|{self.wav_path}|{text}\n")
            self.proc.stdin.flush()
            if self.proc.stdout.readline().strip() != "ok":
                raise RuntimeError(f"Windows voice '{name}' failed")
            with wave.open(self.wav_path) as w:
                sr = w.getframerate()
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
                x = x.reshape(-1, w.getnchannels())[:, 0].astype(np.float32) / 32768
            loud = np.flatnonzero(np.abs(x) > 0.01)    # cut long silence at the ends
            if len(loud):                              # (keep soft starts like "f", "h")
                x = x[max(0, loud[0] - sr // 20): loud[-1] + sr // 10]
            # Convert to the sound card's rate and change the pitch in the same
            # step: reading the clip faster = higher pitch (and slower = lower).
            # The speed can change along the word, so the pitch can rise (happy),
            # fall (sad / angry) or shake (worried).
            u = np.linspace(0, 1, len(x))                  # progress through the word
            step = pitch * (curve[0] + (curve[1] - curve[0]) * u)
            if vibrato:
                step *= 1 + vibrato * np.sin(2 * np.pi * 5.5 * np.arange(len(x)) / sr)
            out_time = np.cumsum(self.out_rate / sr / step)    # when each input sample plays
            x = np.interp(np.arange(int(out_time[-1])), out_time, x)
            x /= max(np.abs(x).max(), 1e-6)
            t = np.arange(len(x)) / self.out_rate
            if effect == "shout":           # angry: SHOUTING - bright, pushed, rough
                x = np.append(x[0], x[1:] - 0.75 * x[:-1])      # more "edge"
                x /= max(np.abs(x).max(), 1e-6)
                x = np.tanh(7.0 * x) / np.tanh(7.0)             # pushed / strained
                x *= 1 - 0.18 * (0.5 + 0.5 * np.sin(2 * np.pi * 32 * t))   # rasp
            elif effect == "bright":        # happy: a lighter, brighter sound
                x = np.append(x[0], x[1:] - 0.4 * x[:-1])
            elif effect == "soft":          # sad: dull, muffled, tired
                x = np.convolve(x, np.ones(12) / 12, mode="same")
                x *= np.linspace(1.0, 0.6, len(x))              # fades away
            elif effect == "tremble":       # worried: shaky voice
                x *= 1 - 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * 6 * t))
            x *= volume / max(np.abs(x).max(), 1e-6)   # loudness for this mood
            fade = min(len(x) // 4, self.out_rate // 200)   # 5 ms, avoids clicks
            if fade:
                x[:fade] *= np.linspace(0, 1, fade)
                x[-fade:] *= np.linspace(1, 0, fade)
            lead = np.zeros(int(LEAD_SILENCE * self.out_rate))
            self.cache[key] = np.concatenate([lead, x]).astype(np.float32)
        return self.cache[key]

    def close(self):
        if self.enabled:
            self.jobs.put(None)
            try:
                self.stream.stop(); self.stream.close()
            except Exception:
                pass
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            try:
                os.remove(self.wav_path)
            except OSError:
                pass


##############################################################################
# NATURAL VOICES (ElevenLabs, real emotion)
##############################################################################
#
# Natural human voices for the translator (ElevenLabs), with real emotion:
# an angry woman really shouts, a sad voice sounds sad - not a robot with effects.
#
# Same job as voice_speaker.Speaker (and a drop-in replacement for it):
#   * the voice matches the face: teen / adult / elderly, man / woman
#   * the tone matches the face's mood (happy / sad / angry / worried)
#   * every clip is saved in audio_cache/, so a word costs credits only once
#   * no key, no internet or no credits left -> the old Windows voice is used
#
# You need a free ElevenLabs API key (https://elevenlabs.io -> profile ->
# API keys). Put it in an environment variable, once, in PowerShell:
#     setx ELEVENLABS_API_KEY "your-key"
# then close and reopen VS Code / the terminal.

API = "https://api.elevenlabs.io"
CACHE_DIR = "audio_cache"         # saved clips (not uploaded to GitHub)
# Models to try, best first. The first one your account may use is kept.
# v4 / v3 understand emotion tags like [angry] [shouting].
WORD_MODELS = ["eleven_v4", "eleven_v3", "eleven_multilingual_v2"]
TAG_MODELS = {"eleven_v4", "eleven_v3"}
LETTER_MODEL = "eleven_flash_v2_5"   # letters: fast and half the credits
SAMPLE_RATE = 22050                  # raw 16-bit sound from ElevenLabs
TIMEOUT = 10                         # seconds to wait for the internet

# How each mood is said.  {t} = the text, {T} = the text in CAPITALS
# (capitals = more force).  stability: low = more emotional / dramatic.
#            text,                              stability, loudness
MOOD_STYLE = {
    "NEUTRAL": ("{t}.",                           0.5,  0.80),
    "HAPPY":   ("[happy] [excited] {t}!",         0.0,  0.85),
    "SAD":     ("[sad] {t}...",                   0.0,  0.65),
    "ANGRY":   ("[angry] [shouting] {T}!",        0.0,  1.00),
    "WORRIED": ("[nervously] {t}?",               0.0,  0.75),
}

# Voices are chosen automatically from your account by their labels
# (gender + age). To force a voice, put its voice_id here instead of None.
#              (name in face_age_gender.VOICES, gender, ages to look for)
VOICE_SLOTS = [("Teen boy",      "male",   ["young"]),
               ("Teen girl",     "female", ["young"]),
               ("Adult man",     "male",   ["middle_aged", "young"]),
               ("Adult woman",   "female", ["middle_aged", "young"]),
               ("Elderly man",   "male",   ["old", "middle_aged"]),
               ("Elderly woman", "female", ["old", "middle_aged"])]
VOICE_OVERRIDES = [None, None, None, None, None, None]
VOICE_CHOICE_FILE = "voice_choice.json"   # the voice chosen by hand (remembered)
PREVIEW_TEXT = "hi, this is my voice"     # said when you pick a voice


class NaturalSpeaker(Speaker):
    def __init__(self):
        super().__init__()            # the Windows voice stays as a backup
        self.key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        self.online = bool(self.key) and self.enabled
        self.voice_ids = None         # one voice per face type (chosen automatically)
        self.voice_list = []          # every ElevenLabs voice in the account
        self.voices_status = ("loading voices..." if self.online else
                              "no ElevenLabs key - see the README")
        self.fixed_voice, self.fixed_name, self.fixed_gender = None, "", ""
        self.model = None
        self.offline_until = 0.0      # no internet: try again after a while
        os.makedirs(CACHE_DIR, exist_ok=True)
        try:                          # the voice picked by hand last time
            with open(VOICE_CHOICE_FILE, encoding="utf-8") as f:
                c = json.load(f)
            self.fixed_voice = c.get("voice_id")
            self.fixed_name, self.fixed_gender = c.get("name", ""), c.get("gender", "")
        except (OSError, ValueError):
            pass
        if not self.enabled:
            return
        if self.online:
            print("Natural voices: ElevenLabs (clips are saved in audio_cache/).")
            threading.Thread(target=self._load_voices, daemon=True).start()
        else:
            print("Natural voices are OFF: no ELEVENLABS_API_KEY - using the Windows "
                  "voice. See the README for how to add the key.")
        if self.fixed_voice:
            print(f"Voice chosen by hand: {self.fixed_name} (Voice button = change)")

    # -- choosing the voice by hand ---------------------------------------------
    def choose_voice(self, voice=None):
        """voice = one of self.voice_list, or None = automatic (by the face)."""
        if voice is None:
            self.fixed_voice, self.fixed_name, self.fixed_gender = None, "", ""
        else:
            self.fixed_voice, self.fixed_name = voice["id"], voice["name"]
            self.fixed_gender = voice["gender"]
        try:
            with open(VOICE_CHOICE_FILE, "w", encoding="utf-8") as f:
                json.dump({"voice_id": self.fixed_voice, "name": self.fixed_name,
                           "gender": self.fixed_gender}, f)
        except OSError:
            pass
        if voice is not None:
            self.preview(voice["id"])

    def preview(self, voice):
        """Says a short sentence in this voice (voice_id, or a face-type index)."""
        if self.enabled and not self.muted:
            self.jobs.put((voice, PREVIEW_TEXT, "NEUTRAL", False))

    def _load_voices(self):
        """Background: the account's voices (for the picker + automatic choice)."""
        try:
            voices = self._fetch_voices()
            norm = lambda s: str(s or "").replace("_", " ").strip()
            self.voice_list = sorted(
                ({"id": v["voice_id"], "name": v.get("name") or v["voice_id"],
                  "gender": norm((v.get("labels") or {}).get("gender")),
                  "age": norm((v.get("labels") or {}).get("age")),
                  "accent": norm((v.get("labels") or {}).get("accent"))}
                 for v in voices), key=lambda v: (v["gender"], v["name"].lower()))
            if self.voice_ids is None:
                self.voice_ids = self._choose_voices(voices)
            self.voices_status = "" if voices else "no voices in the ElevenLabs account"
        except _Stop as e:
            self.voices_status = str(e)
            self.online = False
        except Exception as e:
            self.voices_status = f"could not load the voices ({e})"

    # -- what the program calls -----------------------------------------------
    def say(self, letter, voice, mood="NEUTRAL"):
        if not self.enabled or self.muted:
            return
        self.jobs.put((DEFAULT_VOICE if voice is None else voice,
                       letter.upper() + ".", mood if mood in MOOD_TONES else "NEUTRAL",
                       True))

    def say_text(self, text, voice, mood="NEUTRAL"):
        text = " ".join(text.replace("_", " ").split()).lower()
        if not self.enabled or self.muted or not text:
            return
        self.jobs.put((DEFAULT_VOICE if voice is None else voice, text,
                       mood if mood in MOOD_TONES else "NEUTRAL", False))

    # -- making the sound ------------------------------------------------------
    def _clip(self, voice, text, mood="NEUTRAL"):
        if text == "ay":                  # start-up warm-up of the Windows voice
            return super()._clip(voice, text, mood)
        is_letter = bool(re.fullmatch(r"[A-Z]\.", text))
        if self.online and time.time() >= self.offline_until:
            try:
                return self._natural(voice, text, mood, is_letter)
            except _Stop as e:            # bad key / no credits: stop trying
                print("Natural voices OFF:", e)
                self.online = False
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                print("No internet for the natural voice - Windows voice for now:", e)
                self.offline_until = time.time() + 30
            except Exception as e:        # anything else: this clip only
                print("Natural voice error:", e)
        # backup: the robotic Windows voice (old program's sound)
        if isinstance(voice, str) or self.fixed_voice:     # a voice chosen by hand:
            gender = self.fixed_gender if not isinstance(voice, str) else next(
                (v["gender"] for v in self.voice_list if v["id"] == voice), "")
            voice = 3 if gender == "female" else 2         # Windows woman / man
        if is_letter:
            text = LETTER_SOUNDS.get(text[0], text[0])
        else:
            text += MOOD_TONES[mood][-1]
        return super()._clip(voice, text, mood)

    def _natural(self, voice, text, mood, is_letter):
        if isinstance(voice, str):                  # a preview of one voice
            voice_id = voice
        elif self.fixed_voice:                      # chosen by hand: always this one
            voice_id = self.fixed_voice
        else:                                       # automatic: by the face
            if self.voice_ids is None:
                self.voice_ids = self._choose_voices(self._fetch_voices())
            voice_id = self.voice_ids[voice]
        if is_letter:
            prompt, stability, loud = text, 0.5, MOOD_STYLE[mood][2]
            models = [LETTER_MODEL]
        else:
            fmt, stability, loud = MOOD_STYLE[mood]
            prompt = fmt.format(t=text, T=text.upper())
            models = [self.model] if self.model else WORD_MODELS
        key = (voice_id, prompt, stability, "letter" if is_letter else "word")
        mem = self.cache.get(key)
        if mem is not None:
            return mem
        name = hashlib.sha1(repr(key).encode()).hexdigest()[:20] + ".pcm"
        path = os.path.join(CACHE_DIR, name)
        if os.path.exists(path):                    # said before: no credits
            with open(path, "rb") as f:
                raw = f.read()
        else:
            raw = self._download(voice_id, prompt, stability, models, is_letter)
            with open(path, "wb") as f:
                f.write(raw)
        x = self._finish(np.frombuffer(raw, np.int16).astype(np.float32) / 32768, loud)
        self.cache[key] = x
        return x

    def _download(self, voice_id, prompt, stability, models, is_letter):
        for model in models:
            text = prompt if model in TAG_MODELS or is_letter else \
                re.sub(r"\[[^\]]*\]\s*", "", prompt)   # old models read tags aloud
            body = {"text": text, "model_id": model,
                    "voice_settings": {"stability": stability, "similarity_boost": 0.75,
                                       "style": 0.0 if stability else 0.6,
                                       "use_speaker_boost": True}}
            try:
                return self._post(f"/v1/text-to-speech/{voice_id}"
                                  f"?output_format=pcm_{SAMPLE_RATE}", body)
            except _ModelRefused as e:
                print(f"Model {model} not available ({e}) - trying the next one")
        raise RuntimeError("no ElevenLabs model could be used")

    def _post(self, path, body):
        req = urllib.request.Request(API + path, data=json.dumps(body).encode(),
                                     headers={"xi-api-key": self.key,
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            _raise_for(e)
        if body.get("model_id") in WORD_MODELS and self.model is None:
            self.model = body["model_id"]
            print("Natural voice model:", self.model)
        return data

    def _fetch_voices(self):
        req = urllib.request.Request(API + "/v2/voices?page_size=100",
                                     headers={"xi-api-key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                return json.load(r).get("voices", [])
        except urllib.error.HTTPError as e:
            _raise_for(e)

    def _choose_voices(self, voices):
        """Picks 6 different voices from the account by gender + age labels."""
        norm =lambda s: str(s or "").lower().replace(" ", "_").replace("-", "_")
        used, chosen = set(), []
        for (slot, gender, ages), forced in zip(VOICE_SLOTS, VOICE_OVERRIDES):
            pick = forced
            for age in ages if not pick else []:
                for v in voices:
                    lab = v.get("labels") or {}
                    if (norm(lab.get("gender")) == gender and norm(lab.get("age")) == age
                            and v["voice_id"] not in used):
                        pick = v["voice_id"]
                        break
                if pick:
                    break
            if not pick:                               # any voice of that gender
                same = [v["voice_id"] for v in voices
                        if norm((v.get("labels") or {}).get("gender")) == gender]
                pick = next((i for i in same if i not in used), same[0] if same else None)
            if not pick:
                raise _Stop("no voices found in the ElevenLabs account")
            used.add(pick)
            name = next((v.get("name") for v in voices if v["voice_id"] == pick), pick)
            print(f"  {slot:13s} -> {name}")
            chosen.append(pick)
        return chosen

    def _finish(self, x, loud):
        """ElevenLabs sound -> sound card: rate, trimmed silence, loudness."""
        n = int(len(x) * self.out_rate / SAMPLE_RATE)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
        quiet = np.flatnonzero(np.abs(x) > 0.02)
        if len(quiet):
            x = x[max(0, quiet[0] - self.out_rate // 50): quiet[-1] + self.out_rate // 10]
        x = x * (loud / max(np.abs(x).max(), 1e-6))
        fade = min(len(x) // 4, self.out_rate // 200)
        if fade:
            x[:fade] *= np.linspace(0, 1, fade)
            x[-fade:] *= np.linspace(1, 0, fade)
        lead = np.zeros(int(LEAD_SILENCE * self.out_rate))
        return np.concatenate([lead, x]).astype(np.float32)


class _Stop(Exception):
    """Natural voices can't work now (bad key, no credits)."""


class _ModelRefused(Exception):
    """This model / format isn't allowed for the account: try the next one."""


def _raise_for(e):
    try:
        detail = json.loads(e.read().decode()).get("detail", {})
    except Exception:
        detail = {}
    if not isinstance(detail, dict):
        detail = {"message": str(detail)}
    code = str(detail.get("code") or detail.get("status") or "")
    msg = str(detail.get("message", ""))
    if e.code == 401:
        raise _Stop(f"the API key is wrong ({code})")
    if e.code == 402 or "quota" in str(code) or "credits" in str(code):
        raise _Stop("no ElevenLabs credits left this month")
    if e.code in (400, 403, 422) and any(w in str(code) for w in
                                          ("model", "subscription", "feature", "unsupported")):
        raise _ModelRefused(code or msg)
    raise RuntimeError(f"ElevenLabs {e.code}: {code} {msg}")


##############################################################################
# THE PROGRAM (camera, signs, face controls, screen)
##############################################################################

# Always work next to this file, so the databases are the ones in the repo
# even if the script is started from another folder.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
DB_DIR = "asl_database"        # letters (one hand): one sub-folder per letter
WORD_DB_DIR = "asl_word_database"  # words (two hands): one sub-folder per word
ONE_HAND_WORD_DB_DIR = "asl_one_hand_word_database"  # words (one hand)
SAMPLES_PER_LETTER = 200      # default for letters (you can type another number)
SAMPLES_PER_WORD = 200        # default for words (you can type another number)
MAX_SAMPLES_PER_WORD = 2000    # upper limit for one recording (letters too)
DELETED_DIR = "asl_deleted"    # deleted letters / words are moved here (not erased),
                               # so a mistake can be undone by moving the folder back
AUTO_PUSH = True               # commit + push each recorded word to GitHub
CAPTURE_EVERY_N_FRAMES = 3     # spacing between saved samples (variety)
DELETE_OLD_IMAGES = False      # True = also delete .jpg files from older versions
                               # when they are converted to vectors
DYNAMIC_DB_DIR = "asl_dynamic_database"  # moving signs
DYNAMIC_FRAMES = 12            # every take is shrunk/stretched to this many
                               # (don't change after recording)
DYNAMIC_SCALE = 40             # float -> 1 byte (don't change after recording)
DYNAMIC_MAX_SECONDS = 10       # a take stops by itself after this long
DYNAMIC_MOTION_WEIGHT = 0.7    # how much movement matters compared to shape
DYNAMIC_UNKNOWN_DISTANCE = 1.1 # larger than this -> "?"
# Location: only used to choose between words whose GESTURE already matches.
STATIC_TIE_MARGIN = 0.25       # gesture distances this close = a tie
DYNAMIC_TIE_MARGIN = 0.2       # same for dynamic signs
BODY_EVERY_N_FRAMES = 2        # track face/shoulders every N frames (speed)
BODY_MEMORY_SECONDS = 1.0      # keep last position while a hand hides the face
LOCATION_SCALE = 16            # float -> 1 byte (don't change after recording)
K_NEIGHBORS = 5                # how many closest stored samples vote
UNKNOWN_DISTANCE = 0.8         # larger distance than this -> show "?" (letters)
WORD_UNKNOWN_DISTANCE = 1.2    # same for words (two hands = longer vector)
HAND_OFFSET_WEIGHT = 0.5       # how much the distance between hands matters
WORD_COUNTDOWN_SECONDS = 3     # time to get both hands in place
MAX_WORD_LENGTH = 30
WORD_STABLE_FRAMES = 5         # frames a static word must be held to be typed
FAST_CONFIDENCE = 0.85         # when the model is this sure, a letter / word is
FAST_FRAMES = 2                # typed after only this many frames

# Moving letters (J, Z) and words trained from videos (from the older program).
# Anything that exists in YOUR databases (letters, words, dynamic signs)
# overrides a sign with the same name in these.
WORDS_VIDEO_DIR = os.environ.get("WORDS_VIDEO_DIR", "asl_word_videos")
                               # folder structure: asl_word_videos/<WORD>/*.mp4
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
AUTO_TRAIN_VIDEOS = True       # on startup, train words that are not trained yet
DYNAMIC_LETTERS = {"J", "Z"}   # letters recorded and matched as motion sequences
DYN_SEQ_LEN = 20               # frames per sequence
DYN_SAMPLES_PER_LETTER = 8     # sequences saved per dynamic-letter recording
DYN_CAPTURE_STEP = 2           # frame step while recording a dynamic letter
DYN_MOTION_MIN = 0.04          # min wrist travel to try a dynamic letter
DYN_MAX_DISTANCE = 0.85        # max distance for a dynamic letter/word match
WORD_MOTION_MIN = 0.12         # min wrist travel (spelling OFF) to match a word
WORD_COOLDOWN_FRAMES = 25      # cooldown frames after typing a word

# Face controls
BROW_RAISE_THRESHOLD = 0.45    # average brow blendshape score to trigger "?"
BROW_HOLD_FRAMES = 3           # consecutive frames needed to confirm eyebrow raise
WINK_THRESHOLD = 0.45          # closed eye score above this -> wink candidate
WINK_DIFF_MIN = 0.22           # min difference between left and right eye blink
WINK_RELEASE_THRESHOLD = 0.20  # must drop below this before another wink delete
WINK_HOLD_FRAMES = 2           # consecutive frames needed to confirm wink
WINK_COOLDOWN_FRAMES = 12      # cooldown frames between wink deletions
MOUTH_OPEN_THRESHOLD = 0.25    # jawOpen score above this -> fingerspelling active
MOUTH_CLOSE_THRESHOLD = 0.12   # jawOpen score below this -> mouth closed (add space)
MOUTH_HOLD_FRAMES = 2          # consecutive frames to confirm mouth state change
LETTER_STABLE_FRAMES = 4       # consecutive frames of same letter to append it
                               # (FAST_FRAMES when the model is very sure)
MOOD_THRESHOLD = 0.35          # minimum score to classify an emotion
ANGRY_THRESHOLD = 0.25         # angry has its own, lower threshold (cues are weak)
ANGRY_CUES = ("browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight",
              "eyeSquintLeft", "eyeSquintRight", "mouthPressLeft", "mouthPressRight",
              "mouthFrownLeft", "mouthFrownRight", "mouthShrugUpper")
mood_baseline = {}             # your relaxed face (press N to measure it)
MOOD_HOLD_FRAMES = 4           # consecutive frames needed to confirm mood change
HISTORY_LENGTH = 200           # letters / words kept in the history list
SPEAK_LETTERS = True           # say every letter while spelling
SPEAK_SPELLED_WORDS = True     # when you close your mouth, say the spelled word
MOOD_VOICE = True              # the voice sounds happy / sad / angry / worried
                               # like the face (False = always neutral)
WORDS_AFTER_SPELLING = 0.6     # seconds after closing the mouth before words are
                               # typed (the hand still shows the last letter)
word_block_until = 0.0
WINDOW_NAME = "ASL translator"

LETTER_FEATURES = 63           # 21 landmarks * (x, y, z)
WORD_FEATURES = 63 * 2 + 2     # both hand shapes + offset between the wrists

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

FACE_URL = ("https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
FACE_PATH = "face_landmarker.task"
POSE_URL = ("https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/1/"
            "pose_landmarker_lite.task")
POSE_PATH = "pose_landmarker_lite.task"
for url, path in ((FACE_URL, FACE_PATH), (POSE_URL, POSE_PATH)):
    if not os.path.exists(path):
        print(f"Downloading {path}...")
        urllib.request.urlretrieve(url, path)

_model_cache = {}


def model_options(path):
    """MediaPipe can't open files when the folder name has Hebrew letters
    (Windows), so Python reads the model and gives MediaPipe the bytes."""
    if path not in _model_cache:
        with open(path, "rb") as f:
            _model_cache[path] = f.read()
    return mp_python.BaseOptions(model_asset_buffer=_model_cache[path])

# Landmarks stored for dynamic signs: middle joint + tip of each finger
DYNAMIC_POINTS = [3, 4, 6, 8, 10, 12, 14, 16, 18, 20]

# Body anchors: face-mesh point numbers (averaged) and pose point numbers
FACE_ANCHORS = {"hairline": (10,), "eyes": (33, 133, 362, 263), "nose": (1,),
                "lips": (13, 14), "chin": (152,)}
SHOULDERS = (11, 12)
ANCHOR_NAMES = list(FACE_ANCHORS) + ["shoulder_a", "shoulder_b"]

# Landmark indices
WRIST = 0
FINGERS = {                      # name: (MCP, PIP, DIP, TIP)
    "thumb":  (1, 2, 3, 4),
    "index":  (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring":   (13, 14, 15, 16),
    "pinky":  (17, 18, 19, 20),
}
PALM_POINTS = [0, 5, 9, 13, 17]
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
               (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
               (13,17),(17,18),(18,19),(19,20),(0,17)]


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def analyze(pts):
    """pts: (21,3) array of normalized x, y, z. Returns dict of vectors."""
    out = {}
    out["finger_dirs"] = {name: unit(pts[j[3]] - pts[j[0]])
                          for name, j in FINGERS.items()}
    out["bones"] = {c: pts[c[1]] - pts[c[0]] for c in CONNECTIONS}
    out["palm_center"] = pts[PALM_POINTS].mean(axis=0)
    out["palm_normal"] = unit(np.cross(pts[5] - pts[0], pts[17] - pts[0]))
    out["tips"] = {name: pts[j[3]] for name, j in FINGERS.items()}
    out["extended"] = {name: np.linalg.norm(pts[j[3]] - pts[WRIST]) >
                             np.linalg.norm(pts[j[1]] - pts[WRIST])
                       for name, j in FINGERS.items()}
    return out


# ----------------------------------------------------------------------
# Feature extraction: turns 21 landmarks into a position/size-independent
# 63-number "fingerprint" of the hand shape.
# ----------------------------------------------------------------------
def make_features(pts, side):
    p = pts.copy()
    p -= p[WRIST]                              # 1) wrist becomes the origin
    scale = np.linalg.norm(p[9])               # 2) palm size (wrist -> middle MCP)
    if scale > 0:
        p /= scale
    if side == "Left":                         # 3) mirror left hands so both
        p[:, 0] *= -1                          #    hands share one library
    return p.flatten()


def make_word_features(hands):
    """hands: list of two (pts, side) tuples. Returns a 128-number vector:
    left hand shape + right hand shape + where the right wrist is
    relative to the left wrist (measured in palm sizes)."""
    (a, side_a), (b, side_b) = hands
    if side_a != side_b:
        left, right = (a, b) if side_a == "Left" else (b, a)
    else:   # both reported as the same side: fall back to screen position
        left, right = (a, b) if a[WRIST, 0] <= b[WRIST, 0] else (b, a)

    palm = (np.linalg.norm(left[9] - left[WRIST]) +
            np.linalg.norm(right[9] - right[WRIST])) / 2
    offset = right[WRIST, :2] - left[WRIST, :2]
    if palm > 0:
        offset = offset / palm

    return np.concatenate([make_features(left, "Left"),
                           make_features(right, "Right"),
                           offset * HAND_OFFSET_WEIGHT])


# ----------------------------------------------------------------------
# Location: where the hand is compared to the face and shoulders.
# ----------------------------------------------------------------------
def order_hands(hands):
    """Two hands are always stored as [left, right]."""
    if len(hands) != 2:
        return hands
    (a, side_a), (b, side_b) = hands
    swap = (side_a == "Right") if side_a != side_b else a[WRIST, 0] > b[WRIST, 0]
    return [(b, "Left"), (a, "Right")] if swap else [(a, "Left"), (b, "Right")]


def find_anchors(face_result, pose_result):
    """Returns {name: (x, y)} for whatever is visible right now."""
    found = {}
    if face_result.face_landmarks:
        face = face_result.face_landmarks[0]
        for name, ids in FACE_ANCHORS.items():
            found[name] = np.mean([[face[i].x, face[i].y] for i in ids], axis=0)
    if pose_result is not None and pose_result.pose_landmarks:
        pose = pose_result.pose_landmarks[0]
        seen = [np.array([pose[i].x, pose[i].y]) for i in SHOULDERS
                if pose[i].visibility > 0.5]
        if len(seen) == 2:
            seen.sort(key=lambda v: v[0])      # screen left, screen right
            found["shoulder_a"], found["shoulder_b"] = seen
    return found


def describe_location(hands, anchors, aspect):
    """Offset from every anchor to each hand, measured in face heights.
    Missing anchors are NaN. Returns None if the face is not visible."""
    if not hands or "hairline" not in anchors or "chin" not in anchors:
        return None
    stretch = np.array([aspect, 1.0])
    unit_size = np.linalg.norm((anchors["chin"] - anchors["hairline"]) * stretch)
    if unit_size <= 0:
        return None
    rows = []
    for pts, side in order_hands(hands):
        mirror = len(hands) == 1 and side == "Left"
        names = list(ANCHOR_NAMES)
        if mirror:                                   # swap the two shoulders
            names[-2:] = names[-1], names[-2]
        center = pts[:, :2].mean(axis=0)
        for name in names:
            if name in anchors:
                off = (center - anchors[name]) * stretch / unit_size
                rows.append(off * np.array([-1 if mirror else 1, 1]))
            else:
                rows.append(np.array([np.nan, np.nan]))
    return np.array(rows).ravel()


def median_location(rows):
    """Median of several descriptors, ignoring missing values."""
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    stack = np.array(rows)
    return np.array([np.median(c[~np.isnan(c)]) if (~np.isnan(c)).any()
                     else np.nan for c in stack.T])


def take_location(take, n_hands):
    """Start, middle and end location of a dynamic take."""
    rows = [describe_location(h, anchors, a)
            for _, h, a, anchors in take if len(h) == n_hands]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    if len(rows) < 3:                  # very short take: repeat what we have
        rows = rows * 3
    third = len(rows) // 3
    return np.concatenate([median_location(part) for part in
                           (rows[:third], rows[third:-third], rows[-third:])])


location_cache = {}


def load_locations(folder):
    if folder not in location_cache:
        path = f"{folder}/location.npy"
        rows = []
        if os.path.exists(path):
            raw = np.load(path).astype(np.float32)
            raw[raw == -128] = np.nan
            rows = list(raw / LOCATION_SCALE)
        location_cache[folder] = rows
    return location_cache[folder]


def save_location(folder, location):
    """One tiny row (1 byte per number) per recording."""
    if location is None:
        print("Face not visible - no location saved for this recording.")
        return
    row = np.clip(np.round(location * LOCATION_SCALE), -127, 127)
    row = np.where(np.isnan(row), -128, row).astype(np.int8)[None]
    path = f"{folder}/location.npy"
    if os.path.exists(path):
        row = np.concatenate([np.load(path), row])
    np.save(path, row)
    location_cache.pop(folder, None)


def location_distance(a, b):
    diff = (a - b).reshape(-1, 2)
    diff = diff[~np.isnan(diff).any(axis=1)]
    return np.linalg.norm(diff, axis=1).mean() if len(diff) else None


def break_tie(words, current, folder_of):
    """words: names whose gesture matches equally well. Returns the one recorded
    closest to where the hand is now, or None if location can't decide."""
    if current is None or len(words) < 2:
        return None
    scores = {}
    for word in words:
        found = [location_distance(current, row)
                 for row in load_locations(folder_of(word))
                 if row.shape == current.shape]
        found = [d for d in found if d is not None]
        if not found:
            return None       # a candidate has no location: don't guess
        scores[word] = min(found)
    return min(scores, key=scores.get)


def tied_words(X, labels, features, limit):
    """Words whose closest samples are about as near as the best word's."""
    if not labels:
        return []
    d = np.linalg.norm(X - features, axis=1)
    names = np.array(labels)
    per_word = {w: np.sort(d[names == w])[:K_NEIGHBORS].mean() for w in set(labels)}
    best = min(per_word.values())
    return [w for w, v in per_word.items()
            if v <= best + STATIC_TIE_MARGIN and v <= limit]


# ----------------------------------------------------------------------
# Dynamic signs. A take is NOT a video: it is DYNAMIC_FRAMES small vectors.
# Per frame: x,y of 10 landmarks per hand (+ offset between two hands)
# + how far the hand(s) moved since the start. Stored as raw int8, so one take
# is 264 bytes (one hand) or 528 bytes (two hands).
# ----------------------------------------------------------------------
def dynamic_frame(hands, aspect):
    """Returns (shape numbers, wrist position, palm size) for one frame."""
    ordered = order_hands(hands)
    mirror = -1 if len(hands) == 1 and hands[0][1] == "Left" else 1

    stretch = np.array([aspect, 1.0])
    wrists = [pts[WRIST, :2] * stretch for pts, _ in ordered]
    palm = np.mean([np.linalg.norm((pts[9, :2] - pts[WRIST, :2]) * stretch)
                    for pts, _ in ordered])
    # only DYNAMIC_POINTS, and no z (noisy)
    shape = [make_features(pts, side).reshape(21, 3)[DYNAMIC_POINTS, :2].ravel()
             for pts, side in ordered]
    if len(ordered) == 2:
        shape.append((wrists[1] - wrists[0]) / max(palm, 1e-6) * 0.4)
    position = np.mean(wrists, axis=0) * np.array([mirror, 1])
    return np.concatenate(shape), position, palm


def encode_take(take, n_hands):
    """take: list of (time, hands, aspect, anchors). Returns int8 array
    (DYNAMIC_FRAMES, features), or None if no frame shows the hand(s)."""
    frames = [(t, dynamic_frame(h, a)) for t, h, a, _ in take
              if len(h) == n_hands]
    if not frames:
        return None
    times = np.array([t for t, _ in frames])
    shapes = np.array([f[0] for _, f in frames])
    pos = np.array([f[1] for _, f in frames])
    palm = max(np.median([f[2] for _, f in frames]), 1e-6)
    motion = (pos - pos[0]) / palm * 0.4
    full = np.hstack([shapes, motion])
    wanted = np.linspace(times[0], times[-1], DYNAMIC_FRAMES)
    out = np.stack([np.interp(wanted, times, column) for column in full.T], axis=1)
    return np.clip(np.round(out * DYNAMIC_SCALE), -127, 127).astype(np.int8)


def sequence_distance(a, b):
    """Dynamic time warping: tolerates parts being signed faster or slower."""
    a = a.astype(np.float32) / DYNAMIC_SCALE
    b = b.astype(np.float32) / DYNAMIC_SCALE
    diff = a[:, None, :] - b[None, :, :]
    n_hands = 1 if a.shape[1] < 30 else 2
    # sqrt(2): half as many points as before, keeps the same distance range
    cost = (np.linalg.norm(diff[..., :-2], axis=2) * np.sqrt(2 / n_hands)
            + DYNAMIC_MOTION_WEIGHT * np.linalg.norm(diff[..., -2:], axis=2) / 0.4)
    n = len(a)
    total = np.full((n + 1, n + 1), np.inf)
    steps = np.zeros((n + 1, n + 1))
    total[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - 4), min(n, i + 4) + 1):
            prev = min((total[i-1, j-1], i-1, j-1), (total[i-1, j], i-1, j),
                       (total[i, j-1], i, j-1))
            total[i, j] = prev[0] + cost[i-1, j-1]
            steps[i, j] = steps[prev[1], prev[2]] + 1
    return total[n, n] / steps[n, n]


class DynamicDB:
    def __init__(self, root):
        self.root = root
        self.takes = {1: [], 2: []}          # n_hands -> [(word, sequence)]
        for n_hands in (1, 2):
            os.makedirs(self.hand_dir(n_hands), exist_ok=True)
            for word in sorted(os.listdir(self.hand_dir(n_hands))):
                folder = os.path.join(self.hand_dir(n_hands), word)
                self._convert_old(folder, n_hands)
                path = os.path.join(folder, "sequences.bin")
                if os.path.exists(path):
                    shape = (-1, DYNAMIC_FRAMES, 22 * n_hands)
                    raw = np.fromfile(path, dtype=np.int8).reshape(shape)
                    self.takes[n_hands] += [(word, q) for q in raw]
        print(f"Loaded {sum(map(len, self.takes.values()))} dynamic takes")

    def hand_dir(self, n_hands):
        return f"{self.root}/{'one_hand' if n_hands == 1 else 'two_hands'}"

    def _convert_old(self, folder, n_hands):
        """Shrinks takes saved by the previous version (sequences.npy)."""
        old_path = os.path.join(folder, "sequences.npy")
        if not os.path.exists(old_path):
            return
        keep = [2 * (p - 1) + xy for p in DYNAMIC_POINTS for xy in (0, 1)]
        columns = [40 * hand + k for hand in range(n_hands) for k in keep]
        tail = 2 if n_hands == 1 else 4             # offset and movement
        with open(os.path.join(folder, "sequences.bin"), "ab") as f:
            for old in np.load(old_path):
                small = old[:, columns + list(range(-tail, 0))]
                wanted = np.linspace(0, len(old) - 1, DYNAMIC_FRAMES)
                new = [np.interp(wanted, np.arange(len(old)), c) for c in small.T]
                f.write(np.round(new).T.astype(np.int8).tobytes())
        os.remove(old_path)

    def add(self, word, n_hands, seq):
        folder = f"{self.hand_dir(n_hands)}/{word}"
        os.makedirs(folder, exist_ok=True)
        with open(f"{folder}/sequences.bin", "ab") as f:
            f.write(seq.tobytes())
        self.takes[n_hands].append((word, seq))

    def predict(self, take):
        """Returns the text to show for a recognition take."""
        n_hands = 2 if sum(len(h) == 2 for _, h, _, _ in take) > len(take) / 2 else 1
        seq = encode_take(take, n_hands)
        if seq is None:
            return "No hands visible"
        if not self.takes[n_hands]:
            return "no dynamic library yet"
        per_word = {}
        for w, q in self.takes[n_hands]:
            per_word[w] = min(sequence_distance(seq, q), per_word.get(w, np.inf))
        word = min(per_word, key=per_word.get)
        best = per_word[word]
        print(f"Closest dynamic sign: {word} (distance {best:.2f})")
        if best > DYNAMIC_UNKNOWN_DISTANCE:
            return "Sign: ?"
        tied = [w for w, d in per_word.items()
                if d <= best + DYNAMIC_TIE_MARGIN and d <= DYNAMIC_UNKNOWN_DISTANCE]
        chosen = break_tie(tied, take_location(take, n_hands),
                           lambda w: f"{self.hand_dir(n_hands)}/{w}")
        if chosen:
            print(f"Gesture tie between {sorted(tied)} - location says {chosen}")
            return f"Sign: {chosen.replace('_', ' ')} (by location)"
        return f"Sign: {word.replace('_', ' ')}"


def knn_vote(X, labels, features, unknown_distance):
    if len(labels) == 0:
        return None, 0.0
    d = np.linalg.norm(X - features, axis=1)
    order = np.argsort(d)[:K_NEIGHBORS]
    if d[order[0]] > unknown_distance:
        return "?", 0.0
    votes = {}
    for i in order:
        votes[labels[i]] = votes.get(labels[i], 0) + 1 / (d[i] + 1e-6)
    best = max(votes, key=votes.get)
    return best, votes[best] / sum(votes.values())


# ----------------------------------------------------------------------
# Gesture database: folders on disk + a copy of all fingerprints in memory
# ----------------------------------------------------------------------
class GestureDB:
    def __init__(self, root, n_features, unknown_distance, kind):
        self.root = root
        self.n_features = n_features
        self.unknown_distance = unknown_distance
        os.makedirs(root, exist_ok=True)
        self.X = np.empty((0, n_features))
        self.labels = []
        self.load()
        print(f"Loaded {len(self.labels)} samples for {kind}: "
              f"{sorted(set(self.labels)) or 'none yet'}")

    def _path(self, name):
        return os.path.join(self.root, name, "vectors.npy")

    def _migrate_old_files(self, name, folder):
        """Older versions saved one .npy + .jpg per sample. Merge the vectors
        into the single compact file; delete the redundant .npy files."""
        old = [f for f in os.listdir(folder)
               if f.endswith(".npy") and f not in ("vectors.npy", "location.npy",
                                           "dynamic_seqs.npy")]
        if not old:
            return
        merged = [np.load(os.path.join(folder, f)) for f in old]
        if os.path.exists(self._path(name)):
            merged = list(np.load(self._path(name)).astype(np.float32)) + merged
        np.save(self._path(name), np.array(merged).astype(np.float16))
        for f in old:
            os.remove(os.path.join(folder, f))
        if DELETE_OLD_IMAGES:
            for f in os.listdir(folder):
                if f.endswith(".jpg"):
                    os.remove(os.path.join(folder, f))

    def load(self):
        feats, labels = [], []
        for name in sorted(os.listdir(self.root)):
            folder = os.path.join(self.root, name)
            if not os.path.isdir(folder):
                continue
            self._migrate_old_files(name, folder)
            if os.path.exists(self._path(name)):
                vecs = np.load(self._path(name)).astype(np.float32)
                feats.extend(vecs)
                labels.extend([name] * len(vecs))
        self.X = np.array(feats) if feats else np.empty((0, self.n_features))
        self.labels = labels

    def add_sample(self, name, features):
        """Append one vector to this letter's / word's single vectors.npy."""
        folder = os.path.join(self.root, name)
        os.makedirs(folder, exist_ok=True)         # new folder per label
        path = self._path(name)
        old = (np.load(path) if os.path.exists(path)
               else np.empty((0, self.n_features)))
        np.save(path, np.vstack([old, features]).astype(np.float16))
        self.X = np.vstack([self.X, features])
        self.labels.append(name)

    def predict(self, features):
        """k-nearest-neighbour vote. Returns (label or '?', confidence)."""
        return knn_vote(self.X, self.labels, features, self.unknown_distance)


# ----------------------------------------------------------------------
# Automatic upload: after a word is recorded, commit and push its folder.
# Runs in the background so the camera does not freeze.
# ----------------------------------------------------------------------
git_lock = threading.Lock()
sync_status = ""


def git(*args):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")   # never wait for typing
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          env=env, timeout=60)


def push_word(folder, word, delete=False):
    """Uploads a recorded word - or, with delete=True, removes it from GitHub."""
    global sync_status
    with git_lock:
        sync_status = f"Uploading '{word}'..."
        try:
            if delete:
                r = git("rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", folder)
            else:
                r = git("add", "-f", "--", folder)
            if r.returncode != 0:
                raise RuntimeError(r.stderr or r.stdout)
            if git("diff", "--cached", "--quiet", "--", folder).returncode == 0:
                sync_status = f"'{word}': nothing to change on GitHub"
                return                 # e.g. deleting a word that was never uploaded
            r = git("commit", "-m", f"{'Delete' if delete else 'Add'} samples for "
                    f"word {word}", "--", folder)
            if r.returncode != 0:
                raise RuntimeError(r.stderr or r.stdout)
            r = git("push")
            if r.returncode != 0:      # someone else pushed first: update, retry
                if git("pull", "--rebase", "--autostash").returncode != 0:
                    git("rebase", "--abort")
                r = git("push")
            if r.returncode != 0:
                raise RuntimeError(r.stderr)
            sync_status = f"'{word}' {'removed from' if delete else 'uploaded to'} GitHub"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            sync_status = (f"'{word}' {'deleted' if delete else 'saved'} locally, "
                           "GitHub FAILED (see terminal)")
            print(f"Upload failed: {e}")
        print(sync_status)


def finish_word():
    """Called when a word recording ends (complete or stopped with ESC)."""
    if rec_count == 0:
        return
    root = WORD_DB_DIR if word_hands == 2 else ONE_HAND_WORD_DB_DIR
    save_location(f"{root}/{rec_label}", median_location(word_locations))
    if AUTO_PUSH:
        threading.Thread(target=push_word,
                         args=(f"{root}/{rec_label}", rec_label)).start()


# ----------------------------------------------------------------------
# Face controls (eyebrows = "?", wink = delete, open mouth = fingerspelling)
# ----------------------------------------------------------------------
def _scores(face_result):
    if not face_result or not face_result.face_blendshapes:
        return None
    return {b.category_name: b.score for b in face_result.face_blendshapes[0]}


def get_eyebrow_raise(face_result):
    sc = _scores(face_result)
    if sc is None:
        return 0.0, False
    brow = (sc.get("browInnerUp", 0.0) + sc.get("browOuterUpLeft", 0.0) +
            sc.get("browOuterUpRight", 0.0)) / 3.0
    return brow, brow > BROW_RAISE_THRESHOLD


def get_wink(face_result):
    sc = _scores(face_result)
    if sc is None:
        return 0.0, False
    left, right = sc.get("eyeBlinkLeft", 0.0), sc.get("eyeBlinkRight", 0.0)
    wink = max(left, right)
    return wink, wink > WINK_THRESHOLD and abs(left - right) > WINK_DIFF_MIN


def get_mouth_open(face_result, currently_open):
    sc = _scores(face_result)
    if sc is None:
        return 0.0, False
    jaw = sc.get("jawOpen", 0.0)
    return jaw, (jaw >= MOUTH_CLOSE_THRESHOLD if currently_open
                 else jaw > MOUTH_OPEN_THRESHOLD)


def get_mood_state(face_result):
    """Classifies the facial expression: HAPPY, SAD, ANGRY, WORRIED or NEUTRAL.
    Angry uses many cues (lowered brows, nose sneer, squint, pressed lips) and
    subtracts your own relaxed-face values when you calibrated with N."""
    s = _scores(face_result)
    if s is None:
        return "NEUTRAL", 0.0

    def cue(*names):                      # average, minus your relaxed face
        return sum(max(0.0, s.get(n, 0.0) - mood_baseline.get(n, 0.0))
                   for n in names) / len(names)

    smile = 0.5 * (s.get("mouthSmileLeft", 0.0) + s.get("mouthSmileRight", 0.0))
    squint = 0.5 * (s.get("eyeSquintLeft", 0.0) + s.get("eyeSquintRight", 0.0))
    frown = 0.5 * (s.get("mouthFrownLeft", 0.0) + s.get("mouthFrownRight", 0.0))
    brow_inner = s.get("browInnerUp", 0.0)
    mouth_stretch = 0.5 * (s.get("mouthStretchLeft", 0.0) + s.get("mouthStretchRight", 0.0))

    brow_down = cue("browDownLeft", "browDownRight")
    sneer = cue("noseSneerLeft", "noseSneerRight")
    a_squint = cue("eyeSquintLeft", "eyeSquintRight")
    a_mouth = max(cue("mouthPressLeft", "mouthPressRight"),
                  cue("mouthFrownLeft", "mouthFrownRight"),
                  cue("mouthShrugUpper"))
    angry = max(0.0, 1.5 * (0.5 * brow_down + 0.2 * sneer + 0.1 * a_squint
                            + 0.2 * a_mouth) - 0.5 * brow_inner - 0.8 * smile)

    worried = 0.55 * brow_inner + 0.25 * max(frown, mouth_stretch) + 0.20 * squint
    cands = {
        "HAPPY": 0.8 * smile + 0.2 * squint,
        "SAD": 0.65 * frown + 0.35 * brow_inner,
        "WORRIED": worried,
    }
    best = max(cands, key=cands.get)
    val = cands[best]
    if best == "SAD" and worried >= val * 0.92 and brow_inner > frown:
        best, val = "WORRIED", worried
    if val < MOOD_THRESHOLD:
        best, val = "NEUTRAL", 0.0
    if angry >= ANGRY_THRESHOLD and angry >= 0.8 * val:
        return "ANGRY", angry
    return best, val


# ----------------------------------------------------------------------
# Moving letters (J, Z) and words trained from videos. Stored in
# asl_database/<LABEL>/dynamic_seqs.npy (same format as the older program).
# ----------------------------------------------------------------------
def build_dynamic_sequence(raw_pts_list, sides_list):
    """List of (21,3) frames -> (DYN_SEQ_LEN, 69): hand shape + wrist
    position relative to the start + wrist step. Returns (sequence, motion)."""
    if len(raw_pts_list) < 2:
        return None, 0.0
    idx = np.linspace(0, len(raw_pts_list) - 1, DYN_SEQ_LEN).astype(int)
    pts_s = [raw_pts_list[i] for i in idx]
    sides_s = [sides_list[i] for i in idx]
    origin = pts_s[0][WRIST].copy()
    avg_scale = float(np.mean([max(np.linalg.norm(p[9] - p[WRIST]), 1e-5)
                               for p in pts_s]))
    wrists, shapes = [], []
    for p, side in zip(pts_s, sides_s):
        rel = (p[WRIST] - origin) / avg_scale
        if side == "Left":
            rel[0] *= -1
        wrists.append(rel)
        shapes.append(make_features(p, side) * 0.35)
    wrists = np.array(wrists, dtype=np.float32)
    deltas = np.vstack([np.zeros((1, 3), dtype=np.float32), np.diff(wrists, axis=0)])
    motion = float(np.sum(np.linalg.norm(np.diff(wrists, axis=0), axis=1)))
    seq = [np.concatenate([shapes[k], wrists[k] * 2.5, deltas[k] * 4.0])
           for k in range(DYN_SEQ_LEN)]
    return np.array(seq, dtype=np.float32), motion


def dtw_distance(a, b):
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).tolist()
    dp = [[np.inf] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = cost[i-1][j-1] + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return dp[n][m] / max(n + m, 1)


def own_labels():
    """Every name that exists in OUR databases. These override the older ones."""
    mine = set(letter_db.labels) | set(one_word_db.labels) | set(word_db.labels)
    for n_hands in (1, 2):
        mine |= {w for w, _ in dynamic_db.takes[n_hands]}
    return mine


class LegacyDynamicDB:
    def __init__(self, root):
        self.root = root
        self.seqs, self.labels = [], []
        for label in sorted(os.listdir(root)):
            path = os.path.join(root, label, "dynamic_seqs.npy")
            if not os.path.exists(path):
                continue
            arr = np.load(path).astype(np.float32)
            if arr.ndim == 3 and arr.shape[1:] == (DYN_SEQ_LEN, 69):
                self.seqs += list(arr)
                self.labels += [label] * len(arr)
            else:
                print(f"Skipping incompatible dynamic_seqs.npy for '{label}'")
        print(f"Loaded {len(self.labels)} moving-letter / video-word sequences: "
              f"{sorted(set(self.labels)) or 'none yet'}")

    def add(self, label, seq):
        folder = os.path.join(self.root, label)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "dynamic_seqs.npy")
        new = seq.astype(np.float16)[None]
        if os.path.exists(path):
            old = np.load(path).astype(np.float16)
            if old.ndim == 3 and old.shape[1:] == new.shape[1:]:
                new = np.concatenate([old, new])
        np.save(path, new)
        self.seqs.append(seq.astype(np.float32))
        self.labels.append(label)

    def predict(self, seq):
        """Returns (label or None, confidence, best distance)."""
        if seq is None or not self.seqs:
            return None, 0.0, np.inf
        mine = own_labels()
        best_lbl, best_dist = None, np.inf
        for lbl, ref in zip(self.labels, self.seqs):
            if lbl in mine:                 # ours wins over the older one
                continue
            d = dtw_distance(seq, ref)
            if d < best_dist:
                best_lbl, best_dist = lbl, d
        if best_lbl is None or best_dist > DYN_MAX_DISTANCE:
            return None, 0.0, best_dist
        return best_lbl, max(0.0, 1.0 - best_dist / DYN_MAX_DISTANCE), best_dist


def train_from_word_videos(video_root, db_obj):
    """Reads <video_root>/<WORD>/*.mp4, extracts hand movement and adds it to
    the database. Words that already exist in our databases are skipped."""
    if not os.path.isdir(video_root):
        os.makedirs(video_root, exist_ok=True)
        print(f"Created '{video_root}'. Put videos in '<WORD>/' folders, press T.")
        return 0
    added = 0
    img_opts = vision.HandLandmarkerOptions(
        base_options=model_options(MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    mine = own_labels()
    with vision.HandLandmarker.create_from_options(img_opts) as vid_landmarker:
        for word_name in sorted(os.listdir(video_root)):
            folder = os.path.join(video_root, word_name)
            label = word_name.strip().upper()
            if not os.path.isdir(folder) or not label:
                continue
            if label in mine:
                print(f"Skipping video word '{label}': it is already in your own "
                      f"database (yours overrides).")
                continue
            if label in db_obj.labels:
                continue                              # already trained
            for fname in sorted(os.listdir(folder)):
                if not fname.lower().endswith(VIDEO_EXTS):
                    continue
                vcap = cv2.VideoCapture(os.path.join(folder, fname))
                raw_pts, raw_sides = [], []
                while vcap.isOpened():
                    ok, vframe = vcap.read()
                    if not ok:
                        break
                    rgb = cv2.cvtColor(vframe, cv2.COLOR_BGR2RGB)
                    res = vid_landmarker.detect(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if res.hand_landmarks:
                        raw_pts.append(np.array([[l.x, l.y, l.z]
                                       for l in res.hand_landmarks[0]], dtype=np.float32))
                        raw_sides.append(res.handedness[0][0].category_name
                                         if res.handedness else "Right")
                vcap.release()
                seq, motion = build_dynamic_sequence(raw_pts, raw_sides)
                if seq is not None and motion >= 0.01:
                    db_obj.add(label, seq)
                    added += 1
                    print(f"Trained word '{label}' from '{fname}' (motion={motion:.2f})")
    print(f"Video training complete. Added {added} sequences.")
    return added


letter_db = GestureDB(DB_DIR, LETTER_FEATURES, UNKNOWN_DISTANCE, "letters")
word_db = GestureDB(WORD_DB_DIR, WORD_FEATURES, WORD_UNKNOWN_DISTANCE, "two-hand words")
one_word_db = GestureDB(ONE_HAND_WORD_DB_DIR, LETTER_FEATURES, UNKNOWN_DISTANCE,
                        "one-hand words")

dynamic_db = DynamicDB(DYNAMIC_DB_DIR)
legacy_db = LegacyDynamicDB(DB_DIR)
if AUTO_TRAIN_VIDEOS:
    train_from_word_videos(WORDS_VIDEO_DIR, legacy_db)

options = vision.HandLandmarkerOptions(
    base_options=model_options(MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

face_options = vision.FaceLandmarkerOptions(
    base_options=model_options(FACE_PATH),
    running_mode=vision.RunningMode.VIDEO,
    output_face_blendshapes=True,
    num_faces=1,
)
pose_options = vision.PoseLandmarkerOptions(
    base_options=model_options(POSE_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1,
)

# Recording states:
#   letters: "idle" -> "await_letter" -> "capturing" -> "idle"
#   words:   "idle" -> "typing_word" -> "await_hands" -> "typing_count"
#            -> "countdown" -> "capturing_word" -> "idle"
#   dynamic: "idle" -> "typing_word" -> "await_hands" -> "dyn_ready"
#            <-> "dyn_recording" (SPACE starts/stops), ESC -> "idle"
#   dynamic recognition: "idle" <-> "dyn_guessing" (SPACE starts/stops)
state = "idle"
rec_label = None
rec_count = 0
adding_more = False        # recording extra vectors for a sign that already exists
rec_kind = "word"          # what typing_count is asking about: "letter" or "word"
letter_samples = SAMPLES_PER_LETTER   # vectors to record for this letter
sign_choice = None         # (kind, name) of the library sign that was clicked
redo_after_delete = False  # confirm_delete: record the sign again afterwards?
typed = ""
word_hands = 2     # hands used by the word being recorded
countdown_end = 0.0
typed_count = ""
word_samples = SAMPLES_PER_WORD
dynamic = False    # is the word being typed a moving sign?
take = []          # (time, hands, aspect) of the take in progress
take_start = 0.0
takes_saved = 0
message = ""       # result of the last dynamic take
anchors = {}       # name -> (x, y) of face points and shoulders
anchor_seen = {}   # name -> when it was last detected
word_locations = []  # locations seen while recording a static word
brow_streak = 0
question_mode = False
brow_was_raised = False
wink_streak = 0
wink_cooldown = 0
wink_armed = True
mouth_open = False
mouth_streak = 0
spelled_text = ""
word_has_letters = False
candidate_letter = None
letter_streak = 0
last_committed_letter = None
word_candidate = None
word_streak = 0
last_word = None
current_mood = "NEUTRAL"
candidate_mood = "NEUTRAL"
mood_streak = 0
last_mood_score = 0.0
pts_history = deque(maxlen=DYN_SEQ_LEN * 2)
sides_history = deque(maxlen=DYN_SEQ_LEN * 2)
rec_pts_buf, rec_sides_buf = [], []
dyn_cooldown = 0
last_motion_mag = 0.0
last_dyn_dist = np.inf
brow_score = wink_score = jaw_score = 0.0
calib_frames, calib_sum, calib_n = 0, {}, 0


history = deque(maxlen=HISTORY_LENGTH)   # (time, "Letter"/"Word"/"Mark", text)
last_added = ("", 0.0)                   # flash "added" in the panel


def voice_mood():
    """The face's mood sets the tone of voice (angry, happy, sad...)."""
    return current_mood if MOOD_VOICE else "NEUTRAL"


def log_added(kind, value):
    """Every letter / word that goes into the text is also added to the list."""
    global last_added
    history.appendleft((time.strftime("%H:%M:%S"), kind, value.replace("_", " ")))
    last_added = (value.replace("_", " "), time.time())
    # Say it out loud, in the voice that matches the face (age + gender)
    if kind == "Word":
        speaker.say_text(value, face_voice.voice, voice_mood())
    elif kind == "Letter" and SPEAK_LETTERS:
        speaker.say(value, face_voice.voice, voice_mood())


def add_word_to_text(name):
    """Types a whole word (followed by a space) into the spelled text."""
    global spelled_text, word_has_letters, last_committed_letter
    sep = "" if (not spelled_text or spelled_text.endswith(" ")) else " "
    spelled_text += f"{sep}{name.replace('_', ' ')} "
    word_has_letters = False
    last_committed_letter = None
    log_added("Word", name)

frame_counter = 0
last_ts = -1

# ----------------------------------------------------------------------
# The screen: ONE window (can be full screen). Camera on the left; on the
# right what is being recognised now, the text (edit it right there) and the
# history / library list. It starts with a menu: Presenting or Training.
# ----------------------------------------------------------------------
CAM_BOX = (20, 20, 1040, 780)           # x, y, w, h of the camera picture
PANEL_X, PANEL_W = 1080, 500            # right panel
KEY_LEFT, KEY_RIGHT = 2424832, 2555904  # special keys (cv2.waitKeyEx, Windows)
KEY_HOME, KEY_END, KEY_DELETE, KEY_F11 = 2359296, 2293760, 3014656, 7995392

app_mode = "menu"        # "menu" -> "present" or "train"
fullscreen = False
editing = False          # keyboard types into the text box
cursor = 0               # where typed characters go in spelled_text
shown_text = ""          # spelled_text when the cursor was last updated
list_tab = "history"     # presenting mode list: "history" or "library"
clicks = []              # mouse clicks waiting to be handled
mouse_pos = (0, 0)
buttons = []             # clickable buttons on the screen right now
painter = Painter()
fps, fps_time = 0.0, time.time()
_library_cache = (None, [])
lib_scroll, lib_scroll_max = 0, 0     # library list scrolled down by (pixels)
voice_picker = False                  # the "choose a voice" window is open
picker_scroll, picker_scroll_max = 0, 0


def on_mouse(event, x, y, flags, param):
    global mouse_pos, lib_scroll, picker_scroll
    if event == cv2.EVENT_MOUSEWHEEL:      # wheel scrolls the open list
        step = -60 if flags > 0 else 60    # flags > 0 = wheel turned up
        if voice_picker:
            picker_scroll = max(0, min(picker_scroll_max, picker_scroll + step))
        else:
            lib_scroll = max(0, min(lib_scroll_max, lib_scroll + step))
        return
    mouse_pos = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x, y))


def set_fullscreen(on):
    global fullscreen
    fullscreen = on
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def start_editing():
    global editing, cursor
    editing, cursor = True, len(spelled_text)


def text_changed_by_user():
    """After typing / deleting in the box, keep the spelling logic in step."""
    global word_has_letters, last_committed_letter, shown_text
    word_has_letters = len(spelled_text.split(" ")[-1]) > 0
    last_committed_letter = None
    shown_text = spelled_text


def follow_text():
    """The program added or removed text: keep the cursor in a sensible place."""
    global cursor, shown_text
    if spelled_text != shown_text:
        cursor = (len(spelled_text) if cursor >= len(shown_text)
                  else min(cursor, len(spelled_text)))
        shown_text = spelled_text


def clear_text():
    global spelled_text, word_has_letters, last_committed_letter, cursor
    spelled_text, cursor = "", 0
    word_has_letters = False
    last_committed_letter = None
    text_changed_by_user()


def edit_key(raw):
    """A key pressed while editing the text. Returns False when editing ends."""
    global spelled_text, cursor
    if raw in (27, 13, 10):                         # ESC / ENTER = done
        return False
    if raw == KEY_LEFT:
        cursor = max(0, cursor - 1)
    elif raw == KEY_RIGHT:
        cursor = min(len(spelled_text), cursor + 1)
    elif raw == KEY_HOME:
        cursor = 0
    elif raw == KEY_END:
        cursor = len(spelled_text)
    elif raw == 8:                                  # BACKSPACE
        if cursor > 0:
            spelled_text = spelled_text[:cursor - 1] + spelled_text[cursor:]
            cursor -= 1
    elif raw == KEY_DELETE:
        spelled_text = spelled_text[:cursor] + spelled_text[cursor + 1:]
    elif raw == 3:                                  # Ctrl+C
        copy_text(spelled_text)
    elif raw == 22:                                 # Ctrl+V
        pasted = paste_text().replace("\r", "")
        spelled_text = spelled_text[:cursor] + pasted + spelled_text[cursor:]
        cursor += len(pasted)
    elif 32 <= raw < 127:                           # a normal character
        spelled_text = spelled_text[:cursor] + chr(raw) + spelled_text[cursor:]
        cursor += 1
    text_changed_by_user()
    return True


def library_rows():
    """Every sign the program knows (updates by itself after each recording).
    Each row: (title, kind, [(raw name, count)]) - kind says how to add more."""
    global _library_cache
    key = (len(letter_db.labels), len(legacy_db.labels), len(one_word_db.labels),
           len(word_db.labels), len(dynamic_db.takes[1]), len(dynamic_db.takes[2]))
    if key != _library_cache[0]:
        rows = []
        for title, kind, labels in (            # words first: new ones stay visible
                ("One-hand words", "still1", one_word_db.labels),
                ("Two-hand words", "still2", word_db.labels),
                ("Moving signs, one hand", "moving1", [w for w, _ in dynamic_db.takes[1]]),
                ("Moving signs, two hands", "moving2", [w for w, _ in dynamic_db.takes[2]]),
                ("Moving letters / video words", None, legacy_db.labels),
                ("Letters", "letter", letter_db.labels)):
            counts = Counter(labels)
            if counts:
                rows.append((f"{title} ({len(counts)})", kind, sorted(counts.items())))
        _library_cache = (key, rows)
    return _library_cache[1]


def find_existing(word):
    """Is this word already learned? Returns (kind, hands, count) or None."""
    for kind, hands, labels in (("still", 1, one_word_db.labels),
                                ("still", 2, word_db.labels),
                                ("moving", 1, [w for w, _ in dynamic_db.takes[1]]),
                                ("moving", 2, [w for w, _ in dynamic_db.takes[2]])):
        count = list(labels).count(word)
        if count:
            return kind, hands, count
    return None


def add_more(name, kind):
    """Record more vectors for a sign that already exists (same folder, appended)."""
    global rec_label, word_hands, dynamic, typed_count, takes_saved, state, message
    global adding_more, rec_kind
    rec_label, adding_more, message = name, True, ""
    typed_count, takes_saved = "", 0
    if kind == "letter":
        rec_kind = "letter"
        state = "typing_count"              # how many vectors? -> then record
        return
    rec_kind = "word"
    dynamic = kind.startswith("moving")
    word_hands = int(kind[-1])
    state = "dyn_ready" if dynamic else "typing_count"


def sign_info(kind, name):
    """(folder, how many samples, description, unit) of a sign in the library."""
    if kind == "letter":
        return f"{DB_DIR}/{name}", list(letter_db.labels).count(name), "letter", "vectors"
    hands = int(kind[-1])
    how = "one-hand" if hands == 1 else "two-hand"
    if kind.startswith("moving"):
        n = sum(w == name for w, _ in dynamic_db.takes[hands])
        return f"{dynamic_db.hand_dir(hands)}/{name}", n, f"{how} moving sign", "takes"
    db, root = (one_word_db, ONE_HAND_WORD_DB_DIR) if hands == 1 else (word_db, WORD_DB_DIR)
    return f"{root}/{name}", list(db.labels).count(name), f"{how} word", "vectors"


def delete_sign(kind, name):
    """Removes a letter / word from the program. Its folder is MOVED to
    asl_deleted/ (not erased), so it can be brought back by hand."""
    global sync_status
    folder, n, _, unit = sign_info(kind, name)
    if os.path.isdir(folder):
        os.makedirs(DELETED_DIR, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        shutil.move(folder, os.path.join(DELETED_DIR, f"{folder.replace('/', '__')}_{stamp}"))
    if kind == "letter":                    # forget it in memory too
        letter_db.load()
    elif kind.startswith("moving"):
        hands = int(kind[-1])
        dynamic_db.takes[hands] = [t for t in dynamic_db.takes[hands] if t[0] != name]
    else:
        (one_word_db if kind.endswith("1") else word_db).load()
    sync_status = f"'{name}' deleted ({n} {unit}) - a copy is in {DELETED_DIR}/"
    print(sync_status)
    if AUTO_PUSH and kind != "letter":      # words are on GitHub: remove there too
        threading.Thread(target=push_word, args=(folder, name, True)).start()


def confirm_delete():
    """'Yes' in the delete / redo question."""
    global state, adding_more
    kind, name = sign_choice
    delete_sign(kind, name)
    if redo_after_delete:                   # record it again from zero
        add_more(name, kind)
        adding_more = False
    else:
        state = "idle"


def draw_library(img, x, y, w, bottom, show_counts):
    rows = library_rows()
    if not rows:
        painter.text((x, y), "Nothing learned yet - use Training mode.", 20, MUTED)
        return
    global lib_scroll, lib_scroll_max
    clickable = show_counts and state == "idle"     # teaching: click = add more
    top = y
    y -= lib_scroll                                 # mouse wheel scrolls the list
    visible = lambda yy, hh: yy >= top and yy + hh <= bottom
    for title, kind, items in rows:
        if visible(y, 22):
            painter.text((x, y), title, 18, MUTED, True)
        y += 30
        cx = x
        for raw, count in items:
            name = raw.replace("_", " ")
            label = f"{name}  {count}" if show_counts else name
            cw = text_width(label, 17) + 22
            if cx + cw > x + w:
                cx, y = x, y + 36
            if visible(y, 30):
                hover = clickable and kind and (cx <= mouse_pos[0] < cx + cw
                                                and y <= mouse_pos[1] < y + 30)
                rounded_rect(img, cx, y, cw, 30,
                                ACCENT if hover else CARD_LIGHT, 15)
                painter.text((cx + cw / 2, y + 15), label, 17, TEXT, False, "mm")
                if clickable and kind:
                    buttons.append(Button(cx, y, cw, 30, "", f"more|{kind}|{raw}"))
            cx += cw + 8
        y += 44
    lib_scroll_max = max(0, y + lib_scroll - bottom)
    lib_scroll = min(lib_scroll, lib_scroll_max)
    if lib_scroll_max:                              # small scroll bar on the right
        h = bottom - top
        bar = max(30, h * h // (h + lib_scroll_max))
        by = top + (h - bar) * lib_scroll // lib_scroll_max
        rounded_rect(img, x + w + 4, by, 5, bar, BORDER, 2)


def draw_history(img, x, y, w, bottom):
    if not history:
        painter.text((x, y), "Letters and words you sign will be listed here.",
                     20, MUTED)
        return
    colors = {"Letter": ACCENT, "Word": GREEN, "Mark": YELLOW}
    for when, kind, value in history:
        if y + 34 > bottom:
            return
        painter.text((x, y + 15), when, 17, MUTED, False, "lm")
        rounded_rect(img, x + 90, y + 2, 76, 26, colors.get(kind, BORDER), 13)
        painter.text((x + 128, y + 15), kind, 15, BG, True, "mm")
        painter.text((x + 182, y + 15), value, 22, TEXT, True, "lm")
        y += 36


def draw_text_box(img, x, y, w, h, size):
    """The translated text, with a blinking cursor while editing."""
    global buttons
    rounded_rect(img, x, y, w, h, CARD, 16)
    rounded_rect(img, x, y, w, h, ACCENT if editing else BORDER, 16,
                    thickness=2 if editing else 1)
    painter.text((x + 18, y + 14), "TEXT", 16, MUTED, True)
    hint = ("EDITING - ENTER / ESC = done" if editing
            else "click here (or E) to edit")
    painter.text((x + w - 18, y + 14), hint, 15,
                 ACCENT if editing else MUTED, False, "ra")
    buttons.append(Button(x, y, w, h, "", "textbox"))

    inner_w, line_h = w - 36, int(size * 1.35)
    lines = wrap(spelled_text, size, inner_w)
    visible = max(1, (h - 56) // line_h)
    cur_line = len(lines) - 1
    for k, (s, e) in enumerate(lines):
        if s <= cursor <= e:
            cur_line = k
            if cursor < e or k == len(lines) - 1:
                break
    first = max(0, min(cur_line - visible + 1, len(lines) - visible)) if editing \
        else max(0, len(lines) - visible)
    ty = y + 46
    if not spelled_text and not editing:
        painter.text((x + 18, ty), "Open your mouth and sign letters, or sign a word...",
                     size - 8, MUTED)
    for k in range(first, min(len(lines), first + visible)):
        s, e = lines[k]
        painter.text((x + 18, ty + (k - first) * line_h), spelled_text[s:e], size, TEXT)
        if editing and k == cur_line and int(time.time() * 2) % 2 == 0:
            cx = int(x + 18 + text_width(spelled_text[s:cursor], size))
            cy = ty + (k - first) * line_h
            cv2.line(img, (cx, cy + 4), (cx, cy + line_h - 4), ACCENT, 2)


MOOD_COLORS = {"HAPPY": GREEN, "SAD": ACCENT, "ANGRY": RED,
               "WORRIED": PURPLE, "NEUTRAL": CARD_LIGHT}
wink_flash = 0.0          # time of the last wink-delete (shown on screen)


def hand_location(hands):
    """Name of the body point closest to the (first) hand, or None."""
    if not hands or not anchors:
        return None, None, None
    center = hands[0][0][:, :2].mean(axis=0)
    name = min(anchors, key=lambda n: np.linalg.norm(anchors[n] - center))
    return name, center, anchors[name]


def draw_body(img, cam, hands):
    """Body tracking on the camera: face points, shoulders, and a line from
    the hand to the closest one (this is what 'location' uses)."""
    ox, oy, nw, nh = cam
    to = lambda p: (int(ox + p[0] * nw), int(oy + p[1] * nh))
    if "shoulder_a" in anchors and "shoulder_b" in anchors:
        cv2.line(img, to(anchors["shoulder_a"]), to(anchors["shoulder_b"]),
                 PURPLE, 2, cv2.LINE_AA)
    if "chin" in anchors and "hairline" in anchors:
        cv2.line(img, to(anchors["hairline"]), to(anchors["chin"]), PURPLE, 1, cv2.LINE_AA)
    near, center, point = hand_location(hands)
    if near:
        a, b = to(center), to(point)
        cv2.line(img, a, b, YELLOW, 2, cv2.LINE_AA)
        cv2.circle(img, a, 7, YELLOW, -1, cv2.LINE_AA)
    for name, p in anchors.items():
        at = to(p)
        cv2.circle(img, at, 8 if name == near else 6, YELLOW if name == near else PURPLE,
                   -1, cv2.LINE_AA)
        cv2.circle(img, at, 9 if name == near else 7, (255, 255, 255), 1, cv2.LINE_AA)
        painter.text((at[0] + 12, at[1]), name.split("_")[0], 15,
                     YELLOW if name == near else (240, 200, 240), True, "lm")
    return near


def mini_bar(img, x, y, w, label, value, threshold, on, color):
    painter.text((x, y), label, 15, TEXT if on else MUTED, True)
    progress_bar(img, x, y + 22, w, 10, value, color if on else BORDER)
    tx = int(x + w * min(threshold, 1))                    # where it triggers
    cv2.line(img, (tx, y + 19), (tx, y + 35), TEXT, 1)


def build_screen(frame, hands, msg):
    """Puts the whole screen together. Returns the picture to show."""
    global buttons
    buttons = []
    img = np.full((SCREEN_H, SCREEN_W, 3), BG, np.uint8)
    training = app_mode == "train"

    # --- camera + body tracking ---
    cx, cy, cw, ch = CAM_BOX
    rounded_rect(img, cx - 2, cy - 2, cw + 4, ch + 4, CARD, 12)
    cam = paste_camera(img, frame, cx, cy, cw, ch)
    near = draw_body(img, cam, hands)
    ox, oy, nw, nh = cam
    if face_voice.enabled and face_voice.box is not None:      # face + voice label
        s = nw / frame.shape[1]
        bx, by_, bw_, bh = (v * s for v in face_voice.box)
        bx, by_ = ox + bx, oy + by_
        rounded_rect(img, bx, by_, bw_, bh, ACCENT, 12, thickness=2)
        v = face_voice.voice
        tag = (f"{speaker.fixed_name} (chosen)" if speaker.fixed_voice else
               f"Analyzing face {len(face_voice.readings)}/6" if v is None else
               VOICES[v][1] + (" (chosen)" if face_voice.manual is not None
                               else f"  ~{face_voice.age:.0f}"))
        tw = text_width(tag, 17, True) + 24
        rounded_rect(img, bx, max(oy, by_ - 38), tw, 32, ACCENT, 16)
        painter.text((bx + tw / 2, max(oy, by_ - 38) + 16), tag, 17, BG, True, "mm")
    if question_mode or (spelled_text.endswith("?") and brow_streak > 0):
        rounded_rect(img, ox + nw - 110, oy + 20, 90, 90, YELLOW, 45)
        painter.text((ox + nw - 65, oy + 62), "?", 64, BG, True, "mm")
    if time.time() - wink_flash < 0.8:
        rounded_rect(img, ox + 20, oy + 20, 200, 50, RED, 25)
        painter.text((ox + 120, oy + 45), "wink: deleted", 20, TEXT, True, "mm")
    if calib_frames > 0:
        rounded_rect(img, ox + nw / 2 - 260, oy + nh - 80, 520, 50, YELLOW, 25)
        painter.text((ox + nw / 2, oy + nh - 55), "Relax your face (neutral) for a second...",
                     20, BG, True, "mm")

    # --- status chips under the camera ---
    sx, sy = cx, cy + ch + 18
    chips = [(("SPELLING LETTERS  (close mouth for words)" if spelling_active
               else "WORDS  (open mouth to spell)"),
              GREEN if spelling_active else CARD_LIGHT,
              BG if spelling_active else TEXT)]
    if question_mode:
        chips.append(("QUESTION ?", YELLOW, BG))
    chips.append((f"Hand near: {near.split('_')[0]}" if near else "Hand near: -",
                  CARD_LIGHT, YELLOW if near else MUTED))
    chips.append(("SPACE = read a moving sign", CARD_LIGHT, MUTED))
    for label, bg, fg in chips:
        wdt = text_width(label, 18, True) + 30
        rounded_rect(img, sx, sy, wdt, 40, bg, 20)
        painter.text((sx + wdt / 2, sy + 20), label, 18, fg, True, "mm")
        sx += wdt + 10
    painter.text((cx + cw, sy + 20), f"{fps:.0f} FPS", 16, MUTED, False, "rm")

    # --- title + mode ---
    px, pw = PANEL_X, PANEL_W
    painter.text((px, 24), "ASL → English", 30, TEXT, True)
    buttons.append(Button(px + pw - 76, 24, 76, 36, "Menu", "menu", size=15))
    buttons.append(Button(px + pw - 76 - 8 - 96, 24, 96, 36,
                             "Exit full" if fullscreen else "Full", "full", size=15))
    badge = "TRAINING" if training else "PRESENTING"
    bw = text_width(badge, 13, True) + 20
    bx = px + pw - 76 - 8 - 96 - 8 - bw
    rounded_rect(img, bx, 30, bw, 24, GREEN if training else ACCENT, 12)
    painter.text((bx + bw / 2, 42), badge, 13, BG, True, "mm")

    # --- what is recognised right now ---
    ny, nh2 = 76, 118
    rounded_rect(img, px, ny, pw, nh2, CARD, 16)
    painter.text((px + 18, ny + 12), "NOW", 16, MUTED, True)
    if now_label:
        big = now_label
    elif message and state in ("idle", "dyn_ready"):
        big = message
    elif state == "dyn_guessing":
        big = "Reading a moving sign..."
    else:
        big = "Show your hand" if not hands else "..."
    size = 36
    while size > 18 and text_width(big, size, True) > pw - 36:
        size -= 2
    painter.text((px + 18, ny + 62), big, size, YELLOW if now_label else TEXT, True, "lm")
    progress_bar(img, px + 18, ny + nh2 - 26, pw - 36, 10, now_progress,
                    GREEN if now_progress >= 1 else ACCENT)
    if last_added[0] and time.time() - last_added[1] < 1.2:
        painter.text((px + pw - 18, ny + 12), f"added: {last_added[0]}", 18, GREEN,
                     True, "ra")

    # --- face & body: mood, eyebrows (?), wink (delete), mouth (spelling) ---
    fy, fh = ny + nh2 + 10, 122
    rounded_rect(img, px, fy, pw, fh, CARD, 16)
    painter.text((px + 18, fy + 12), "FACE & BODY", 16, MUTED, True)
    dot_x = px + pw - 18
    for label, seen in (("shoulders", "shoulder_a" in anchors), ("face", "chin" in anchors)):
        tw = text_width(label, 15, True)
        painter.text((dot_x, fy + 20), label, 15, TEXT if seen else MUTED, True, "rm")
        cv2.circle(img, (int(dot_x - tw - 12), fy + 20), 6,
                   GREEN if seen else BORDER, -1, cv2.LINE_AA)
        dot_x -= tw + 34
    mood = current_mood
    mw = text_width(mood.title(), 20, True) + 30
    rounded_rect(img, px + 18, fy + 40, mw, 34, MOOD_COLORS.get(mood, CARD_LIGHT), 17)
    painter.text((px + 18 + mw / 2, fy + 57), mood.title(), 20,
                 TEXT if mood in ("NEUTRAL", "ANGRY") else BG, True, "mm")
    painter.text((px + 28 + mw, fy + 57), f"{last_mood_score:.2f}", 16, MUTED,
                 False, "lm")
    # voice (from age + gender): click = change it, like V; and sound on / off
    mute_w, voice_w = 84, 186
    vlabel = f"Voice: {voice_label()}"
    while text_width(vlabel, 14, True) > voice_w - 16 and len(vlabel) > 10:
        vlabel = vlabel[:-2] + "…"                     # long names: shorten
    buttons.append(Button(px + pw - 18 - mute_w - 8 - voice_w, fy + 40, voice_w, 34,
                             vlabel, "voice", active=voice_picker or bool(
                                 speaker.fixed_voice) or face_voice.manual is not None,
                             size=14))
    buttons.append(Button(px + pw - 18 - mute_w, fy + 40, mute_w, 34,
                             "Muted" if speaker.muted or not speaker.enabled else "Sound",
                             "mute", active=speaker.enabled and not speaker.muted, size=14))
    bw3 = (pw - 36 - 2 * 16) // 3
    for k, (label, val, thr, on, col) in enumerate((
            ("Eyebrows = ?", brow_score, BROW_RAISE_THRESHOLD, question_mode, YELLOW),
            ("Wink = delete", wink_score, WINK_THRESHOLD, wink_streak > 0, RED),
            ("Mouth = spell", jaw_score, MOUTH_OPEN_THRESHOLD, mouth_open, GREEN))):
        mini_bar(img, px + 18 + k * (bw3 + 16), fy + 82, bw3, label, val, thr, on, col)

    # --- the text + its buttons ---
    ty = fy + fh + 10
    th = 120 if (training or state != "idle") else 190
    draw_text_box(img, px, ty, pw, th, 24 if th < 150 else 28)
    by, bwid = ty + th + 10, (pw - 30) // 4
    for k, (label, action) in enumerate((("Done" if editing else "Edit", "edit"),
                                         ("Copy", "copy"), ("Clear", "clear"),
                                         ("+ Word", "add_word"))):
        buttons.append(Button(px + k * (bwid + 10), by, bwid, 42, label, action,
                                 active=(action == "edit" and editing), size=17))

    # --- bottom card: training / teaching, or history + library ---
    ly = by + 54
    lh = SCREEN_H - 20 - ly
    rounded_rect(img, px, ly, pw, lh, CARD, 16)
    if training or state != "idle":
        painter.text((px + 18, ly + 12), "TEACH THE PROGRAM", 16, MUTED, True)
        bw4 = (pw - 36 - 3 * 8) // 4
        row = {"idle": (("+ Letter", "add_letter"), ("+ Word", "add_word"),
                        ("+ Moving", "add_moving"), ("Videos", "videos")),
               "sign_menu": (("+ Add more", "sm_add"), ("Redo", "sm_redo"),     # clicked
                             ("Delete", "sm_delete"), ("Cancel", "sm_cancel")),  # a sign
               "confirm_delete": (("Yes", "cd_yes"), ("Cancel", "sm_cancel"))}
        if state in row:                            # a row of buttons
            for k, (label, action) in enumerate(row[state]):
                buttons.append(Button(px + 18 + k * (bw4 + 8), ly + 40, bw4, 36,
                                         label, action, size=15))
            yy = ly + 90
        elif state == "typing_word":                # still or moving word?
            for k, (label, dyn) in enumerate((("Still sign", False), ("Moving sign", True))):
                buttons.append(Button(px + 18 + k * 160, ly + 40, 150, 36, label,
                                         "kind_moving" if dyn else "kind_still",
                                         active=dynamic == dyn, size=15))
            yy = ly + 90
        else:
            yy = ly + 40
        lines = wrap(msg, 21, pw - 36, bold=True)
        for k, (s, e) in enumerate(lines[:3]):
            painter.text((px + 18, yy + k * 28), msg[s:e], 21, YELLOW, True)
        yy += 28 * min(3, len(lines)) + 8
        if state in ("capturing", "capturing_word"):
            total = (word_samples if state == "capturing_word" else
                     DYN_SAMPLES_PER_LETTER if rec_label in DYNAMIC_LETTERS
                     else letter_samples)
            progress_bar(img, px + 18, yy, pw - 36, 14, rec_count / max(total, 1), GREEN)
            yy += 26
        if sync_status:
            painter.text((px + 18, yy), sync_status, 16, TEXT)
            yy += 26
        if training:
            dist_str = f"{last_dyn_dist:.2f}" if np.isfinite(last_dyn_dist) else "inf"
            painter.text((px + 18, yy), f"motion {last_motion_mag:.2f}  |  dyn distance "
                         f"{dist_str}", 15, MUTED)
            yy += 26
        painter.text((px + 18, yy + 2), "LIBRARY", 16, MUTED, True)
        draw_library(img, px + 18, yy + 30, pw - 36, ly + lh - 12, show_counts=True)
    else:
        for k, (label, tab) in enumerate((("History", "history"),
                                          ("Signs I know", "library"))):
            buttons.append(Button(px + 14 + k * 160, ly + 12, 150, 36, label,
                                     "tab_" + tab, active=list_tab == tab, size=16))
        if list_tab == "history":
            draw_history(img, px + 18, ly + 62, pw - 36, ly + lh - 12)
        else:
            draw_library(img, px + 18, ly + 62, pw - 36, ly + lh - 12, show_counts=False)

    if voice_picker:
        draw_voice_picker(img)
    for b in buttons:
        if b.label:
            b.draw(img, painter, hover=b.hit(*mouse_pos))
    return painter.render(img)


def voice_label():
    """Short name of the voice in use (for the Voice button / face box)."""
    if speaker.fixed_voice:
        return speaker.fixed_name or "chosen voice"
    v = face_voice.voice
    if v is None:
        return "..."
    return VOICES[v][1]                  # (button is blue when chosen by hand)


def draw_voice_picker(img):
    """The 'choose a voice' window, over the camera picture."""
    global picker_scroll, picker_scroll_max
    cx, cy, cw, ch = CAM_BOX
    x, y, w, h = cx + 30, cy + 20, cw - 60, ch - 40
    painter.jobs = [j for j in painter.jobs               # hide text under the window
                    if not (x <= j[0][0] <= x + w and y <= j[0][1] <= y + h)]
    rounded_rect(img, x, y, w, h, CARD, 18)
    rounded_rect(img, x, y, w, h, BORDER, 18, thickness=2)
    painter.text((x + 24, y + 18), "Choose the voice", 26, TEXT, True)
    painter.text((x + 24, y + 56), "Click a voice to hear it. The mood (angry, happy...) "
                 "is still added to it.", 16, MUTED)
    buttons.append(Button(x + w - 110, y + 16, 90, 38, "Done", "vp_close", size=16))
    top, bottom = y + 90, y + h - 16
    yy = top - picker_scroll
    seen = lambda yy_, hh: yy_ >= top and yy_ + hh <= bottom

    def row(label, sub, action, chosen, hh=46):
        nonlocal yy
        if seen(yy, hh):
            hover = x + 20 <= mouse_pos[0] < x + w - 20 and yy <= mouse_pos[1] < yy + hh
            rounded_rect(img, x + 20, yy, w - 40, hh, ACCENT if chosen else
                         (BORDER if hover else CARD_LIGHT), 12)
            painter.text((x + 38, yy + hh / 2), label, 19, BG if chosen else TEXT, True, "lm")
            if sub:
                painter.text((x + w - 38, yy + hh / 2), sub, 15,
                             BG if chosen else MUTED, False, "rm")
            buttons.append(Button(x + 20, yy, w - 40, hh, "", action))
        yy += hh + 8

    def title(text):
        nonlocal yy
        if seen(yy, 24):
            painter.text((x + 24, yy + 6), text, 16, MUTED, True)
        yy += 32

    auto = not speaker.fixed_voice and face_voice.manual is None
    row("Automatic - by the face", "age + gender, changes with the person",
        "vp_auto", auto)
    title("BY TYPE  (always this type, whoever is signing)")
    tw = (w - 40 - 2 * 8) // 3                         # 3 per line
    for i, (_, name) in enumerate(VOICES):
        tx, ty = x + 20 + (i % 3) * (tw + 8), yy + (i // 3) * 48
        if seen(ty, 40):
            chosen = not speaker.fixed_voice and face_voice.manual == i
            hover = tx <= mouse_pos[0] < tx + tw and ty <= mouse_pos[1] < ty + 40
            rounded_rect(img, tx, ty, tw, 40, ACCENT if chosen else
                         (BORDER if hover else CARD_LIGHT), 12)
            painter.text((tx + tw / 2, ty + 20), name, 18, BG if chosen else TEXT,
                         True, "mm")
            buttons.append(Button(tx, ty, tw, 40, "", f"vp_type|{i}"))
    yy += 2 * 48 + 8
    title("ELEVENLABS VOICES  (always this exact voice)")
    if speaker.voices_status:
        if seen(yy, 24):
            painter.text((x + 24, yy + 4), speaker.voices_status, 17, YELLOW, True)
        yy += 34
    for k, v in enumerate(speaker.voice_list):
        sub = "  ·  ".join(s for s in (v["gender"], v["age"], v["accent"]) if s)
        row(v["name"], sub, f"vp_voice|{k}", speaker.fixed_voice == v["id"])
    picker_scroll_max = max(0, yy + picker_scroll - bottom)
    picker_scroll = min(picker_scroll, picker_scroll_max)
    if picker_scroll_max:
        hh = bottom - top
        bar = max(30, hh * hh // (hh + picker_scroll_max))
        rounded_rect(img, x + w - 12, top + (hh - bar) * picker_scroll // picker_scroll_max,
                     5, bar, BORDER, 2)


def handle_click(x, y):
    """Runs the button under the mouse. Returns the action name (or None)."""
    global editing, list_tab, app_mode, state, dynamic, typed, message
    global sign_choice, redo_after_delete, voice_picker
    for b in reversed(buttons):            # buttons drawn last are on top
        if not b.hit(x, y):
            continue
        a = b.action
        if a in ("textbox", "edit"):
            if a == "edit" and editing:
                editing = False
            else:
                start_editing()
        elif a == "copy":
            copy_text(spelled_text)
        elif a == "clear":
            clear_text()
        elif a == "full":
            set_fullscreen(not fullscreen)
        elif a.startswith("tab_"):
            list_tab = a[4:]
        elif a == "menu" and state == "idle":
            editing = False
            app_mode = "menu"
        elif a in ("present", "train"):
            app_mode = a
        elif a in ("add_word", "add_moving") and state == "idle":
            editing = False                # Maya's flow: name -> 1/2 hands -> record
            dynamic, typed, message = a == "add_moving", "", ""
            state = "typing_word"
        elif a == "add_letter" and state == "idle":
            editing = False
            state = "await_letter"
        elif a == "videos" and state == "idle":
            train_from_word_videos(WORDS_VIDEO_DIR, legacy_db)
        elif a == "voice":                     # open / close the voice picker
            voice_picker = not voice_picker
        elif a == "vp_close":
            voice_picker = False
        elif a == "vp_auto":                   # back to: voice by the face
            face_voice.manual = None
            speaker.choose_voice(None)
        elif a.startswith("vp_type|"):         # always this type of voice
            face_voice.manual = int(a.split("|")[1])
            speaker.choose_voice(None)
            speaker.preview(face_voice.manual)
        elif a.startswith("vp_voice|"):        # always this ElevenLabs voice
            k = int(a.split("|")[1])
            if k < len(speaker.voice_list):
                speaker.choose_voice(speaker.voice_list[k])
        elif a == "mute":
            speaker.toggle_mute()
        elif a in ("kind_still", "kind_moving") and state == "typing_word":
            dynamic = a == "kind_moving"
        elif a.startswith("more|") and state == "idle":    # clicked a library sign
            editing = False
            _, kind, name = a.split("|", 2)
            sign_choice, state = (kind, name), "sign_menu"
        elif a == "sm_add" and state == "sign_menu":
            add_more(sign_choice[1], sign_choice[0])
        elif a in ("sm_redo", "sm_delete") and state == "sign_menu":
            redo_after_delete, state = a == "sm_redo", "confirm_delete"
        elif a == "cd_yes" and state == "confirm_delete":
            confirm_delete()
        elif a == "sm_cancel" and state in ("sign_menu", "confirm_delete"):
            state = "idle"
        return a
    if editing:                             # clicked somewhere else: stop editing
        editing = False
    return None


cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)
cv2.setMouseCallback(WINDOW_NAME, on_mouse)

def open_camera(index=0):              # try 1 if you have multiple cameras
    """DirectShow first: on some Windows laptops the default camera system
    (MSMF) opens the camera but never delivers a picture."""
    for api in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        c = cv2.VideoCapture(index, api)
        if c.isOpened() and c.read()[0]:
            return c
        c.release()
    print("No picture from the camera. Close other apps that use it "
          "(Teams, Discord, browser tabs) and check Windows camera privacy settings.")
    return c


face_voice = FaceVoice()     # age + gender from the face -> which voice
speaker = NaturalSpeaker()          # says letters and words out loud (in the background)
cap = open_camera(0)
with vision.HandLandmarker.create_from_options(options) as landmarker, \
        vision.FaceLandmarker.create_from_options(face_options) as face_tracker, \
        vision.PoseLandmarker.create_from_options(pose_options) as pose_tracker:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # mirror view

        # --- Start menu: choose Presenting or Training ---
        if app_mode == "menu":
            hover = next((b.action for b in buttons if b.hit(*mouse_pos)), None)
            screen, buttons = draw_menu(painter, hover)
            cv2.imshow(WINDOW_NAME, painter.render(screen))
            raw = cv2.waitKeyEx(15)
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break                                    # window closed (X)
            while clicks:
                handle_click(*clicks.pop(0))
            ch = chr(raw).lower() if 0 <= raw < 256 else ""
            if ch == "1":
                app_mode = "present"
            elif ch == "2":
                app_mode = "train"
            elif ch == "f" or raw == KEY_F11:
                set_fullscreen(not fullscreen)
            elif ch == "q":
                break
            if app_mode != "menu":
                buttons = []
                print(f"Mode: {app_mode}")
            continue
        training = app_mode == "train"

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
        ts = max(ts, last_ts + 1)                        # must strictly increase
        last_ts = ts
        result = landmarker.detect_for_video(mp_img, ts)
        frame_counter += 1

        # --- Face and shoulders ---
        now = time.time()
        face_result = face_tracker.detect_for_video(mp_img, ts)   # every frame
        # Age + gender: use the face Maya's tracker already found (no extra
        # face model). Box = the face mesh's outline, in pixels.
        face_box = None
        if face_result.face_landmarks:
            fx = [p.x * w for p in face_result.face_landmarks[0]]
            fy_ = [p.y * h for p in face_result.face_landmarks[0]]
            face_box = (min(fx), min(fy_), max(fx) - min(fx), max(fy_) - min(fy_))
        face_voice.update(frame, mp_img, ts, frame_counter, box=face_box)
        pose_result = (pose_tracker.detect_for_video(mp_img, ts)
                       if frame_counter % BODY_EVERY_N_FRAMES == 0 or not anchors
                       else None)
        for name, point in find_anchors(face_result, pose_result).items():
            anchors[name], anchor_seen[name] = point, now
        anchors = {n: v for n, v in anchors.items()
                   if now - anchor_seen[n] <= BODY_MEMORY_SECONDS}
        for name, point in ():   # (body points are drawn by draw_body)
            at = (int(point[0] * w), int(point[1] * h))
            cv2.circle(frame, at, 4, (255, 0, 255), -1)
            cv2.putText(frame, name.split("_")[0], (at[0] + 6, at[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

        # --- Face: mood, mouth (spelling), eyebrows (?), wink (delete) ---
        if dyn_cooldown > 0:
            dyn_cooldown -= 1
        if calib_frames > 0:                  # measuring your relaxed face
            sc = _scores(face_result)
            if sc is not None:
                for k in ANGRY_CUES:
                    calib_sum[k] = calib_sum.get(k, 0.0) + sc.get(k, 0.0)
                calib_n += 1
            calib_frames -= 1
            if calib_frames == 0 and calib_n:
                mood_baseline = {k: v / calib_n for k, v in calib_sum.items()}
                print("Relaxed face measured.")
        raw_mood, mood_val = get_mood_state(face_result)
        last_mood_score = mood_val
        if raw_mood == candidate_mood:
            mood_streak += 1
            if mood_streak >= MOOD_HOLD_FRAMES:
                current_mood = raw_mood
        else:
            candidate_mood = raw_mood
            mood_streak = 1

        jaw_score, raw_mouth_open = get_mouth_open(face_result, mouth_open)
        if raw_mouth_open != mouth_open:
            mouth_streak += 1
            if mouth_streak >= MOUTH_HOLD_FRAMES:
                mouth_open = raw_mouth_open
                mouth_streak = 0
                if mouth_open:
                    candidate_letter = None
                    letter_streak = 0
                    last_committed_letter = None
                else:
                    word_block_until = now + WORDS_AFTER_SPELLING
                if not mouth_open and word_has_letters and not spelled_text.endswith((" ", "?")):
                    if SPEAK_SPELLED_WORDS and spelled_text.split():
                        speaker.say_text(spelled_text.split()[-1], face_voice.voice, voice_mood())
                    spelled_text += " "
                    word_has_letters = False
                    last_committed_letter = None
        else:
            mouth_streak = 0

        spelling_active = (state == "idle") and mouth_open

        brow_score, brow_raised = get_eyebrow_raise(face_result)
        if spelling_active:
            brow_streak = 0
            brow_was_raised = False
            question_mode = False
        elif brow_raised:
            brow_streak += 1
            if brow_streak >= BROW_HOLD_FRAMES and not brow_was_raised:
                if not spelled_text.endswith("?"):
                    spelled_text += "?"
                    log_added("Mark", "?")
                brow_was_raised = True
            question_mode = brow_streak >= BROW_HOLD_FRAMES
        else:
            brow_streak = 0
            brow_was_raised = False
            question_mode = False

        wink_score, is_winking = get_wink(face_result)
        if wink_score < WINK_RELEASE_THRESHOLD:
            wink_armed = True
        if wink_cooldown > 0:
            wink_cooldown -= 1
        if is_winking:
            wink_streak += 1
            if (wink_streak >= WINK_HOLD_FRAMES and wink_armed
                    and wink_cooldown == 0 and spelled_text):
                spelled_text = spelled_text[:-1]
                last_committed_letter = None
                word_has_letters = len(spelled_text.split(" ")[-1]) > 0
                wink_armed = False
                wink_cooldown = WINK_COOLDOWN_FRAMES
                wink_flash = time.time()
                wink_streak = 0
        else:
            wink_streak = 0

        if state == "countdown" and time.time() >= countdown_end:
            state = "capturing_word"

        hands = []     # (pts, side) for every detected hand
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[l.x, l.y, l.z] for l in lms])
            px = [(int(p[0] * w), int(p[1] * h)) for p in pts]
            side = result.handedness[i][0].category_name
            hands.append((pts, side))

            if not training:                 # presenting: a clean, light skeleton
                for a, b in CONNECTIONS:
                    cv2.line(frame, px[a], px[b], (235, 235, 235), 2, cv2.LINE_AA)
                for p in px:
                    cv2.circle(frame, p, 3, ACCENT, -1, cv2.LINE_AA)
                continue

            # Draw skeleton
            for a, b in CONNECTIONS:
                cv2.line(frame, px[a], px[b], (0, 255, 0), 2)
            for p in px:
                cv2.circle(frame, p, 4, (0, 0, 255), -1)
            for name, j in FINGERS.items():
                cv2.circle(frame, px[j[3]], 9, (255, 0, 0), 2)

            # Palm center + normal
            info = analyze(pts)
            pc = info["palm_center"]
            pc_px = (int(pc[0] * w), int(pc[1] * h))
            cv2.circle(frame, pc_px, 8, (0, 255, 255), -1)
            n = info["palm_normal"]
            end = (int(pc_px[0] + n[0] * 80), int(pc_px[1] + n[1] * 80))
            cv2.arrowedLine(frame, pc_px, end, (0, 255, 255), 3)

            up = [k for k, v in info["extended"].items() if v]
            cv2.putText(frame, f"{side}: {','.join(up)}",
                        (px[0][0], px[0][1] + 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # --- Hand movement history (for moving letters / video words) ---
        if hands:
            pts_history.append(hands[0][0].astype(np.float32))
            sides_history.append(hands[0][1])
        else:
            pts_history.clear()
            sides_history.clear()

        # --- Letters: one hand ---
        if hands:
            features = make_features(*hands[0])
            if state == "capturing" and rec_label in DYNAMIC_LETTERS:
                if frame_counter % DYN_CAPTURE_STEP == 0:     # moving letter
                    rec_pts_buf.append(hands[0][0].astype(np.float32))
                    rec_sides_buf.append(hands[0][1])
                    if len(rec_pts_buf) >= DYN_SEQ_LEN:
                        seq, _ = build_dynamic_sequence(rec_pts_buf, rec_sides_buf)
                        rec_pts_buf.clear()
                        rec_sides_buf.clear()
                        if seq is not None:
                            legacy_db.add(rec_label, seq)
                            rec_count += 1
                            if rec_count >= DYN_SAMPLES_PER_LETTER:
                                print(f"Saved {rec_count} sequences for '{rec_label}'.")
                                state = "idle"
            elif (state == "capturing"
                    and frame_counter % CAPTURE_EVERY_N_FRAMES == 0):
                letter_db.add_sample(rec_label, features)
                rec_count += 1
                if rec_count >= letter_samples:
                    print(f"Saved {rec_count} vectors for '{rec_label}'.")
                    state = "idle"

        # --- Words: both hands ---
        if (state == "capturing_word" and len(hands) == word_hands
                and frame_counter % CAPTURE_EVERY_N_FRAMES == 0):
            if word_hands == 2:
                word_db.add_sample(rec_label, make_word_features(hands))
            else:
                one_word_db.add_sample(rec_label, make_features(*hands[0]))
            word_locations.append(describe_location(hands, anchors, w / h))
            rec_count += 1
            if rec_count >= word_samples:
                print(f"Saved {rec_count} vectors for '{rec_label}'.")
                state = "idle"
                finish_word()

        # --- Dynamic signs: collect frames between two SPACE presses ---
        take_over = False
        if state in ("dyn_recording", "dyn_guessing"):
            take.append((time.time(), hands, w / h, dict(anchors)))
            take_over = time.time() - take_start >= DYNAMIC_MAX_SECONDS
        # (the result of a moving sign, "message", is shown in the NOW card)

        # --- Recognition: one hand -> letter or word, two hands -> word ---
        found = None      # ("Letter" | "Word", name) from OUR static libraries
        found_conf = 0.0
        now_label, now_progress = "", 0.0       # shown in the "Now" card
        if state == "idle" and hands:
            if spelling_active:
                # Spelling mode (mouth open): LETTERS only, never words.
                guess, conf = letter_db.predict(make_features(*hands[0]))
                if guess is None:
                    label = "no letter library yet"
                elif guess == "?":
                    label = "?"
                else:
                    label = f"Letter: {guess} ({conf:.0%})"
                    found, found_conf = ("Letter", guess), conf
            elif len(hands) == 2:
                # Not spelling: WORDS only, never letters.
                guess, conf = word_db.predict(make_word_features(hands))
                label = ("no word library yet" if guess is None
                         else f"Word: {guess.replace('_', ' ')} ({conf:.0%})")
                if guess not in (None, "?"):
                    chosen = break_tie(
                        tied_words(word_db.X, word_db.labels,
                                   make_word_features(hands), WORD_UNKNOWN_DISTANCE),
                        describe_location(hands, anchors, w / h),
                        lambda n: f"{WORD_DB_DIR}/{n}")
                    if chosen:
                        label = f"Word: {chosen.replace('_', ' ')} (by location)"
                    found, found_conf = ("Word", chosen or guess), conf
            else:
                guess, conf = one_word_db.predict(make_features(*hands[0]))
                if guess is None:
                    label = "no one-hand word library yet"
                elif guess == "?":
                    label = "?"
                else:
                    label = f"Word: {guess.replace('_', ' ')} ({conf:.0%})"
                    chosen = break_tie(
                        tied_words(one_word_db.X, one_word_db.labels,
                                   make_features(*hands[0]), UNKNOWN_DISTANCE),
                        describe_location(hands, anchors, w / h),
                        lambda n: f"{ONE_HAND_WORD_DB_DIR}/{n}")
                    if chosen:
                        guess = chosen
                        label = f"Word: {chosen.replace('_', ' ')} (by location)"
                    found, found_conf = ("Word", guess), conf

            # Moving letters (J, Z) and video words: only tried when none of OUR
            # words matched, so our signs always win.
            dyn_name, dyn_conf = None, 0.0
            if (dyn_cooldown == 0 and len(pts_history) >= DYN_SEQ_LEN
                    and (found is None or found[0] == "Letter")):
                cand_seq, motion_mag = build_dynamic_sequence(
                    list(pts_history)[-DYN_SEQ_LEN:],
                    list(sides_history)[-DYN_SEQ_LEN:])
                last_motion_mag = motion_mag
                min_req = DYN_MOTION_MIN if spelling_active else WORD_MOTION_MIN
                if motion_mag >= min_req:
                    dyn_name, dyn_conf, last_dyn_dist = legacy_db.predict(cand_seq)
                    # moving letters only while spelling, moving words only otherwise
                    if dyn_name is not None and (dyn_name in DYNAMIC_LETTERS) != spelling_active:
                        dyn_name = None
            if dyn_name is not None:
                is_letter = dyn_name in DYNAMIC_LETTERS
                label = (f"{'Letter' if is_letter else 'Word'}: "
                         f"{dyn_name.replace('_', ' ')} "
                         f"[{'DYN' if is_letter else 'VIDEO'}] ({dyn_conf:.0%})")
            if question_mode:
                label += " ?"
            now_label = label

            # --- Typing into the spelled text ---
            # A very sure guess is typed after FAST_FRAMES, otherwise after the
            # normal number of steady frames.
            if dyn_name is not None:
                if dyn_name in DYNAMIC_LETTERS:
                    if dyn_name != last_committed_letter:
                        spelled_text += dyn_name
                        word_has_letters = True
                        last_committed_letter = dyn_name
                        candidate_letter = None
                        letter_streak = 0
                        dyn_cooldown = 15
                        log_added("Letter", dyn_name)
                else:
                    add_word_to_text(dyn_name)
                    dyn_cooldown = WORD_COOLDOWN_FRAMES
                word_candidate, word_streak = None, 0
                now_progress = 1.0
            elif found is not None and found[0] == "Letter" and spelling_active:
                need = (FAST_FRAMES if found_conf >= FAST_CONFIDENCE
                        else LETTER_STABLE_FRAMES)
                if found[1] == candidate_letter:
                    letter_streak += 1
                else:
                    candidate_letter = found[1]
                    letter_streak = 1
                if letter_streak >= need and found[1] != last_committed_letter:
                    spelled_text += found[1]
                    word_has_letters = True
                    last_committed_letter = found[1]
                    log_added("Letter", found[1])
                now_progress = (1.0 if found[1] == last_committed_letter
                                else letter_streak / need)
            elif found is not None and found[0] == "Word" and not spelling_active:
                need = (FAST_FRAMES if found_conf >= FAST_CONFIDENCE
                        else WORD_STABLE_FRAMES)
                if found[1] == word_candidate:
                    word_streak += 1
                else:
                    word_candidate, word_streak = found[1], 1
                if (word_streak >= need and found[1] != last_word
                        and now >= word_block_until):
                    add_word_to_text(found[1])
                    last_word = found[1]
                now_progress = 1.0 if found[1] == last_word else word_streak / need
            else:
                word_candidate, word_streak = None, 0

        if not (spelling_active and hands):
            candidate_letter = None
            letter_streak = 0
        if not hands:                       # lowering the hands allows repeats
            word_candidate, word_streak, last_word = None, 0, None

        # --- Debug info on the camera picture (training mode only) ---
        if training:
            dist_str = f"{last_dyn_dist:.2f}" if np.isfinite(last_dyn_dist) else "inf"
            cv2.putText(frame,
                        f"Mot: {last_motion_mag:.2f} | Dist: {dist_str} | Brow: {brow_score:.2f} | Wink: {wink_score:.2f} | Jaw: {jaw_score:.2f} | Mood: {last_mood_score:.2f}",
                        (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 255), 2)

        # --- Instructions (shown in the TRAINING card) ---
        more = ""
        if state == "idle":
            adding_more = False
        elif adding_more:
            old = None if rec_kind == "letter" else find_existing(rec_label)
            n = old[2] if old else list(letter_db.labels).count(rec_label)
            more = f"ADDING MORE to '{rec_label.replace('_', ' ')}' (has {n})  ·  "
        if state in ("sign_menu", "confirm_delete"):
            _, n, what, units = sign_info(*sign_choice)
            shown = sign_choice[1].replace("_", " ")
        if state == "idle":
            msg = ("Click a sign below to add more, redo or delete it"
                   " (scroll with the wheel)")
        elif state == "sign_menu":
            msg = (f"'{shown}' ({what}, {n} {units}):  A = add more  ·  R = redo"
                   "  ·  D = delete  ·  ESC = cancel")
        elif state == "confirm_delete":
            msg = (f"{'REDO' if redo_after_delete else 'DELETE'} '{shown}'? Its {n} {units}"
                   f" go to {DELETED_DIR}/{' and you record it again' if redo_after_delete else ''}."
                   "  Y = yes  ·  ESC = no")
        elif state == "await_letter":
            msg = "Press the LETTER key (A-Z) to record | ESC = cancel"
        elif state == "typing_word":
            msg = f"Type word, ENTER = ok, ESC = cancel: {typed}_"
        elif state == "await_hands":
            msg = f"'{rec_label}': press 1 (one hand) or 2 (two hands) | ESC = cancel"
        elif state == "dyn_ready":
            msg = f"'{rec_label}' ({takes_saved} takes): SPACE = start | ESC = done"
        elif state == "dyn_recording":
            msg = f"RECORDING '{rec_label}' - SPACE = stop"
        elif state == "dyn_guessing":
            msg = "Sign now - SPACE = stop"
        elif state == "typing_count":
            default = SAMPLES_PER_LETTER if rec_kind == "letter" else SAMPLES_PER_WORD
            msg = (f"'{rec_label.replace('_', ' ')}': how many vectors? Type a number,"
                   f" ENTER = {typed_count or default}: {typed_count}_")
        elif state == "countdown":
            left_s = max(1, int(np.ceil(countdown_end - time.time())))
            msg = f"Get ready for '{rec_label}': {left_s}"
        elif state == "capturing":
            total = (DYN_SAMPLES_PER_LETTER if rec_label in DYNAMIC_LETTERS
                     else letter_samples)
            msg = f"Recording '{rec_label}': {rec_count}/{total} - hold / move the gesture"
        else:
            msg = f"Recording '{rec_label}': {rec_count}/{word_samples}"
            if len(hands) != word_hands:
                msg += (" - SHOW BOTH HANDS" if word_hands == 2
                        else " - SHOW ONE HAND")
        msg = more + msg

        # --- Draw the whole screen ---
        if now - fps_time > 0:
            fps = 0.9 * fps + 0.1 / max(now - fps_time, 1e-3)
        fps_time = now
        follow_text()
        cv2.imshow(WINDOW_NAME, build_screen(frame, hands, msg))
        raw = cv2.waitKeyEx(1)
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break                                        # window closed (X)
        while clicks:
            handle_click(*clicks.pop(0))
        if take_over:
            raw = ord(" ")
        if raw == -1 or app_mode == "menu":
            continue
        if raw == KEY_F11:
            set_fullscreen(not fullscreen)
            continue
        if editing:                         # the keyboard types into the text
            editing = edit_key(raw)
            continue
        key = raw if raw < 256 else 0
        ch = chr(key).lower()               # works with Caps Lock on too
        if voice_picker:                    # voice window open: V / ESC closes it
            if ch == "v" or key in (27, 10, 13):
                voice_picker = False
            continue
        if state == "idle":
            if ch == "q":
                break
            if ch == "r":
                state = "await_letter"
            elif ch in ("w", "d"):
                dynamic = ch == "d"
                typed = ""
                message = ""
                state = "typing_word"
            elif key == ord(" "):
                if mouth_open:
                    message = "Spelling mode is on (mouth open): close your mouth to read words"
                else:
                    take, take_start, message = [], time.time(), ""
                    state = "dyn_guessing"
            elif ch == "t":
                train_from_word_videos(WORDS_VIDEO_DIR, legacy_db)
            elif ch == "n":
                calib_frames, calib_sum, calib_n = 30, {}, 0      # relax your face
            elif ch == "e" or key in (10, 13):
                start_editing()
            elif ch == "c":
                clear_text()
            elif ch == "f":
                set_fullscreen(not fullscreen)
            elif ch == "m":
                app_mode = "menu"
            elif ch == "v":
                voice_picker = True                 # choose the voice by hand
            elif ch == "s":
                speaker.toggle_mute()
            elif key in (8, 127) and spelled_text:
                spelled_text = spelled_text[:-1]
                last_committed_letter = None
                word_has_letters = len(spelled_text.split(" ")[-1]) > 0
        elif state == "dyn_guessing":
            if key == ord(" "):
                message = dynamic_db.predict(take)
                if message.startswith("Sign: ") and message != "Sign: ?":
                    add_word_to_text(message[6:].replace(" (by location)", ""))
                state = "idle"
            elif key == 27:
                state = "idle"
        elif state == "dyn_ready":
            if key == ord(" "):
                take, take_start, message = [], time.time(), ""
                state = "dyn_recording"
            elif key == 27:
                if AUTO_PUSH and takes_saved:
                    folder = f"{dynamic_db.hand_dir(word_hands)}/{rec_label}"
                    threading.Thread(target=push_word,
                                     args=(folder, rec_label)).start()
                message = ""
                state = "idle"
        elif state == "dyn_recording":
            if key == ord(" "):
                seq = encode_take(take, word_hands)
                if seq is None:
                    message = "NOT saved: no hands visible"
                else:
                    dynamic_db.add(rec_label, word_hands, seq)
                    save_location(f"{dynamic_db.hand_dir(word_hands)}/{rec_label}",
                                  take_location(take, word_hands))
                    takes_saved += 1
                    message = f"Take saved ({seq.nbytes} bytes)"
                state = "dyn_ready"
            elif key == 27:                    # discard this take
                state = "dyn_ready"
        elif state == "await_letter":
            if key == 27:                                 # ESC
                state = "idle"
            elif chr(key).isascii() and chr(key).isalpha():
                rec_label = chr(key).upper()
                rec_count = 0
                rec_pts_buf.clear()
                rec_sides_buf.clear()
                if rec_label in DYNAMIC_LETTERS:          # moving letter: no count
                    state = "capturing"
                else:                                     # ask how many vectors
                    rec_kind, typed_count = "letter", ""
                    state = "typing_count"
        elif state == "sign_menu":                        # clicked a library sign
            if key == 27:
                state = "idle"
            elif chr(key).lower() == "a":
                add_more(sign_choice[1], sign_choice[0])
            elif chr(key).lower() in "rd":
                redo_after_delete = chr(key).lower() == "r"
                state = "confirm_delete"
        elif state == "confirm_delete":
            if key in (27,) or chr(key).lower() == "n":
                state = "idle"
            elif key in (10, 13) or chr(key).lower() == "y":
                confirm_delete()
        elif state == "typing_word":
            if key == 27:
                state = "idle"
            elif key in (10, 13):                         # ENTER
                word = typed.strip().replace(" ", "_")
                old = find_existing(word) if word else None
                if old:                                   # already learned: add more
                    add_more(word, f"{old[0]}{old[1]}")
                elif word:
                    rec_label = word
                    state = "await_hands"
            elif key in (8, 127):                         # BACKSPACE
                typed = typed[:-1]
            else:
                c = chr(key)
                if (c.isascii() and (c.isalnum() or c in " -")
                        and len(typed) < MAX_WORD_LENGTH):
                    typed += c.upper()
        elif state == "await_hands":
            if key == 27:
                state = "idle"
            elif key in (ord("1"), ord("2")):
                word_hands = int(chr(key))
                rec_kind, typed_count = "word", ""
                takes_saved = 0
                state = "dyn_ready" if dynamic else "typing_count"
        elif state == "typing_count":
            if key == 27:
                state = "idle"
            elif key in (10, 13) and rec_kind == "letter":   # ENTER: record letter
                wanted = int(typed_count) if typed_count else SAMPLES_PER_LETTER
                if wanted > 0:
                    letter_samples = min(wanted, MAX_SAMPLES_PER_WORD)
                    rec_count = 0
                    state = "capturing"
            elif key in (10, 13):                         # ENTER: record word
                wanted = int(typed_count) if typed_count else SAMPLES_PER_WORD
                if wanted > 0:
                    word_samples = min(wanted, MAX_SAMPLES_PER_WORD)
                    rec_count = 0
                    word_locations = []
                    countdown_end = time.time() + WORD_COUNTDOWN_SECONDS
                    state = "countdown"
            elif key in (8, 127):                         # BACKSPACE
                typed_count = typed_count[:-1]
            elif chr(key) in "0123456789" and len(typed_count) < 4:
                typed_count += chr(key)
        elif key == 27:          # ESC cancels countdown / stops recording early
            if state == "capturing_word":
                finish_word()
            rec_pts_buf.clear()
            rec_sides_buf.clear()
            state = "idle"

cap.release()
cv2.destroyAllWindows()
close_clipboard()
face_voice.close()
speaker.close()
