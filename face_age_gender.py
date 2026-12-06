"""
Face -> age group + gender, used to choose the speaking voice.

1. MediaPipe finds the face in the camera picture.
2. The face is cropped to 96x96 and given to InsightFace's "genderage" model,
   which returns an estimated age and gender.
3. The last few seconds of readings are averaged, so the result is steady but
   still follows whoever is in front of the camera; when a different person
   appears it starts again. V changes it by hand if the guess is wrong.

Nothing is saved: no face pictures, no numbers - everything stays in memory.
Note: InsightFace's pretrained models are licensed for non-commercial
research use only (fine for a hackathon).
"""
import os, tempfile, time, zipfile, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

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
