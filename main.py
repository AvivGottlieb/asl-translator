import os, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
DB_DIR = "asl_database"        # the "database": one sub-folder per letter
SAMPLES_PER_LETTER = 15        # vectors saved each time you record a letter
CAPTURE_EVERY_N_FRAMES = 6     # spacing between saved samples (variety)
DELETE_OLD_IMAGES = False      # True = also delete .jpg files from older versions
                               # when they are converted to vectors
K_NEIGHBORS = 5                # how many closest stored samples vote
UNKNOWN_DISTANCE = 0.8         # larger distance than this -> show "?"

BROW_RAISE_THRESHOLD = 0.45    # average brow blendshape score to trigger "?"
BROW_HOLD_FRAMES = 3           # consecutive frames needed to confirm eyebrow raise

WINK_THRESHOLD = 0.45          # closed eye score above this -> wink candidate
WINK_DIFF_MIN = 0.22           # min difference between left and right eye blink
WINK_RELEASE_THRESHOLD = 0.20  # must drop below this before another wink delete
WINK_HOLD_FRAMES = 2           # consecutive frames needed to confirm wink
WINK_COOLDOWN_FRAMES = 12      # cooldown frames between wink deletions

MOUTH_OPEN_THRESHOLD = 0.25    # jawOpen score above this -> fingerspelling active
MOUTH_CLOSE_THRESHOLD = 0.12   # jawOpen score below this -> mouth closed (add space)
MOUTH_HOLD_FRAMES = 3          # consecutive frames to confirm mouth state change
LETTER_STABLE_FRAMES = 8       # consecutive frames of same letter to append word

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
HAND_MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(HAND_MODEL_PATH):
    print("Downloading hand model...")
    urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)

FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
FACE_MODEL_PATH = "face_landmarker.task"
if not os.path.exists(FACE_MODEL_PATH):
    print("Downloading face model...")
    urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)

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


def get_eyebrow_raise(face_result):
    """Returns (brow_score, is_raised) from FaceLandmarker blendshapes."""
    if not face_result or not face_result.face_blendshapes:
        return 0.0, False
    scores = {b.category_name: b.score for b in face_result.face_blendshapes[0]}
    brow_score = (
        scores.get("browInnerUp", 0.0) +
        scores.get("browOuterUpLeft", 0.0) +
        scores.get("browOuterUpRight", 0.0)
    ) / 3.0
    return brow_score, brow_score > BROW_RAISE_THRESHOLD


def get_wink(face_result):
    """Returns (wink_score, is_winking) using blink strength and eye asymmetry."""
    if not face_result or not face_result.face_blendshapes:
        return 0.0, False
    scores = {b.category_name: b.score for b in face_result.face_blendshapes[0]}
    left_blink = scores.get("eyeBlinkLeft", 0.0)
    right_blink = scores.get("eyeBlinkRight", 0.0)
    wink_score = max(left_blink, right_blink)
    eye_diff = abs(left_blink - right_blink)

    is_winking = wink_score > WINK_THRESHOLD and eye_diff > WINK_DIFF_MIN
    return wink_score, is_winking


def get_mouth_open(face_result, currently_open):
    """Returns (jaw_score, is_open) with hysteresis between open and closed."""
    if not face_result or not face_result.face_blendshapes:
        return 0.0, False
    scores = {b.category_name: b.score for b in face_result.face_blendshapes[0]}
    jaw_score = scores.get("jawOpen", 0.0)
    if currently_open:
        is_open = jaw_score >= MOUTH_CLOSE_THRESHOLD
    else:
        is_open = jaw_score > MOUTH_OPEN_THRESHOLD
    return jaw_score, is_open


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


# ----------------------------------------------------------------------
# Gesture database: folders on disk + a copy of all fingerprints in memory
# ----------------------------------------------------------------------
class GestureDB:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.X = np.empty((0, 63))
        self.labels = []
        self.load()

    def _path(self, letter):
        return os.path.join(self.root, letter, "vectors.npy")

    def _migrate_old_files(self, letter, folder):
        """Older versions saved one .npy + .jpg per sample. Merge the vectors
        into the single compact file; delete the redundant .npy files."""
        old = [f for f in os.listdir(folder)
               if f.endswith(".npy") and f != "vectors.npy"]
        if not old:
            return
        merged = [np.load(os.path.join(folder, f)) for f in old]
        if os.path.exists(self._path(letter)):
            merged.insert(0, np.load(self._path(letter)).astype(np.float32))
        np.save(self._path(letter), np.array(merged).astype(np.float16))
        for f in old:
            os.remove(os.path.join(folder, f))
        if DELETE_OLD_IMAGES:
            for f in os.listdir(folder):
                if f.endswith(".jpg"):
                    os.remove(os.path.join(folder, f))

    def load(self):
        feats, labels = [], []
        for letter in sorted(os.listdir(self.root)):
            folder = os.path.join(self.root, letter)
            if not os.path.isdir(folder):
                continue
            self._migrate_old_files(letter, folder)
            if os.path.exists(self._path(letter)):
                vecs = np.load(self._path(letter)).astype(np.float32)
                feats.extend(vecs)
                labels.extend([letter] * len(vecs))
        if feats:
            self.X = np.array(feats)
        self.labels = labels
        print(f"Loaded {len(labels)} samples for letters: "
              f"{sorted(set(labels)) or 'none yet'}")

    def add_sample(self, letter, features):
        """Append one 63-number vector to the letter's single vectors.npy."""
        folder = os.path.join(self.root, letter)
        os.makedirs(folder, exist_ok=True)         # new folder per letter
        path = self._path(letter)
        old = np.load(path) if os.path.exists(path) else np.empty((0, 63))
        np.save(path, np.vstack([old, features]).astype(np.float16))
        self.X = np.vstack([self.X, features])
        self.labels.append(letter)

    def predict(self, features):
        """k-nearest-neighbour vote. Returns (letter or '?', confidence)."""
        if len(self.labels) == 0:
            return None, 0.0
        d = np.linalg.norm(self.X - features, axis=1)
        order = np.argsort(d)[:K_NEIGHBORS]
        if d[order[0]] > UNKNOWN_DISTANCE:
            return "?", 0.0
        votes = {}
        for i in order:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + 1 / (d[i] + 1e-6)
        best = max(votes, key=votes.get)
        return best, votes[best] / sum(votes.values())


db = GestureDB(DB_DIR)

hand_options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

face_options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    output_face_blendshapes=True,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Recording state: "idle" -> "await_letter" -> "capturing" -> "idle"
state = "idle"
rec_letter = None
rec_count = 0
frame_counter = 0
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
last_ts = -1

cap = cv2.VideoCapture(0)   # try 1 if you have multiple cameras
with (
    vision.HandLandmarker.create_from_options(hand_options) as landmarker,
    vision.FaceLandmarker.create_from_options(face_options) as face_landmarker,
):
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)                       # mirror view
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
        ts = max(ts, last_ts + 1)                        # must strictly increase
        last_ts = ts

        result = landmarker.detect_for_video(mp_img, ts)
        face_result = face_landmarker.detect_for_video(mp_img, ts)
        frame_counter += 1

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
                elif word_has_letters and not spelled_text.endswith((" ", "?")):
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
            if (wink_streak >= WINK_HOLD_FRAMES
                    and wink_armed
                    and wink_cooldown == 0
                    and spelled_text):
                spelled_text = spelled_text[:-1]
                last_committed_letter = None
                current_word = spelled_text.split(" ")[-1]
                word_has_letters = len(current_word) > 0
                wink_armed = False
                wink_cooldown = WINK_COOLDOWN_FRAMES
                wink_streak = 0
        else:
            wink_streak = 0

        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[l.x, l.y, l.z] for l in lms])
            px = [(int(p[0] * w), int(p[1] * h)) for p in pts]
            side = result.handedness[i][0].category_name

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

            features = make_features(pts, side)

            # --- Recording: save image + fingerprint (first hand only) ---
            if (state == "capturing" and i == 0
                    and frame_counter % CAPTURE_EVERY_N_FRAMES == 0):
                db.add_sample(rec_letter, features)
                rec_count += 1
                if rec_count >= SAMPLES_PER_LETTER:
                    print(f"Saved {rec_count} vectors for '{rec_letter}'.")
                    state = "idle"

            # --- Recognition: compare to the stored library ---
            if state == "idle":
                letter, conf = db.predict(features)
                if letter is None:
                    label = "no library yet"
                elif question_mode:
                    label = f"{letter} ? ({conf:.0%})"
                else:
                    label = f"{letter} ({conf:.0%})"
                cv2.putText(frame, label, (px[0][0], px[0][1] + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

                if spelling_active and i == 0 and letter not in (None, "?"):
                    if letter == candidate_letter:
                        letter_streak += 1
                        if (letter_streak >= LETTER_STABLE_FRAMES
                                and letter != last_committed_letter):
                            spelled_text += letter
                            word_has_letters = True
                            last_committed_letter = letter
                    else:
                        candidate_letter = letter
                        letter_streak = 1

            up = [k for k, v in info["extended"].items() if v]
            cv2.putText(frame, f"{side}: {','.join(up)}",
                        (px[0][0], px[0][1] + 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if not (spelling_active and len(result.hand_landmarks) > 0):
            candidate_letter = None
            letter_streak = 0

        # --- Question mark indicator from raised eyebrows ---
        if spelled_text.endswith("?"):
            cv2.putText(frame, "?", (w - 60, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)

        cv2.putText(frame, f"Spell [{'ON' if spelling_active else 'OFF'}]: {spelled_text}",
                    (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 255, 0) if spelling_active else (255, 255, 255), 2)
        cv2.putText(frame,
                    f"Brow: {brow_score:.2f} | Wink: {wink_score:.2f} | Jaw: {jaw_score:.2f} | Q: {'ON' if question_mode else 'OFF'}",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255) if question_mode else (200, 200, 200), 2)

        # --- On-screen instructions ---
        if state == "idle":
            msg = "R = record | C = clear text | BS = backspace | Q = quit"
        elif state == "await_letter":
            msg = "Press the LETTER key (A-Z) to record | ESC = cancel"
        else:
            msg = f"Recording '{rec_letter}': {rec_count}/{SAMPLES_PER_LETTER} - hold the gesture"
        cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 200, 255), 2)

        cv2.imshow("ASL learner", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            continue
        if state == "idle":
            if key == ord("q"):
                break
            if key == ord("r"):
                state = "await_letter"
            elif key in (ord("c"), ord("C")):
                spelled_text = ""
                word_has_letters = False
                last_committed_letter = None
            elif key in (8, 127):
                if spelled_text:
                    spelled_text = spelled_text[:-1]
                    last_committed_letter = None
                    current_word = spelled_text.split(" ")[-1]
                    word_has_letters = len(current_word) > 0
        elif state == "await_letter":
            if key == 27:                                 # ESC
                state = "idle"
            elif chr(key).isalpha():
                rec_letter = chr(key).upper()
                rec_count = 0
                state = "capturing"
        elif state == "capturing" and key == 27:         # ESC stops early
            state = "idle"

cap.release()
cv2.destroyAllWindows()