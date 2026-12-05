import os, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
DB_DIR = "asl_database"        # letters (one hand): one sub-folder per letter
WORD_DB_DIR = "asl_word_database"  # words (two hands): one sub-folder per word
SAMPLES_PER_LETTER = 200      # vectors saved each time you record a letter
SAMPLES_PER_WORD = 200        # vectors saved each time you record a word
CAPTURE_EVERY_N_FRAMES = 3     # spacing between saved samples (variety)
DELETE_OLD_IMAGES = False      # True = also delete .jpg files from older versions
                               # when they are converted to vectors
K_NEIGHBORS = 5                # how many closest stored samples vote
UNKNOWN_DISTANCE = 0.8         # larger distance than this -> show "?" (letters)
WORD_UNKNOWN_DISTANCE = 1.2    # same for words (two hands = longer vector)
HAND_OFFSET_WEIGHT = 0.5       # how much the distance between hands matters
WORD_COUNTDOWN_SECONDS = 3     # time to get both hands in place
MAX_WORD_LENGTH = 30

LETTER_FEATURES = 63           # 21 landmarks * (x, y, z)
WORD_FEATURES = 63 * 2 + 2     # both hand shapes + offset between the wrists

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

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
               if f.endswith(".npy") and f != "vectors.npy"]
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
        if feats:
            self.X = np.array(feats)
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
        if len(self.labels) == 0:
            return None, 0.0
        d = np.linalg.norm(self.X - features, axis=1)
        order = np.argsort(d)[:K_NEIGHBORS]
        if d[order[0]] > self.unknown_distance:
            return "?", 0.0
        votes = {}
        for i in order:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + 1 / (d[i] + 1e-6)
        best = max(votes, key=votes.get)
        return best, votes[best] / sum(votes.values())


letter_db = GestureDB(DB_DIR, LETTER_FEATURES, UNKNOWN_DISTANCE, "letters")
word_db = GestureDB(WORD_DB_DIR, WORD_FEATURES, WORD_UNKNOWN_DISTANCE, "words")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Recording states:
#   letters: "idle" -> "await_letter" -> "capturing" -> "idle"
#   words:   "idle" -> "typing_word" -> "countdown" -> "capturing_word" -> "idle"
state = "idle"
rec_label = None
rec_count = 0
typed = ""
countdown_end = 0.0
frame_counter = 0
last_ts = -1

cap = cv2.VideoCapture(0)   # try 1 if you have multiple cameras
with vision.HandLandmarker.create_from_options(options) as landmarker:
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
        frame_counter += 1

        if state == "countdown" and time.time() >= countdown_end:
            state = "capturing_word"

        hands = []     # (pts, side) for every detected hand
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[l.x, l.y, l.z] for l in lms])
            px = [(int(p[0] * w), int(p[1] * h)) for p in pts]
            side = result.handedness[i][0].category_name
            hands.append((pts, side))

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

        # --- Letters: one hand ---
        if hands:
            features = make_features(*hands[0])
            if (state == "capturing"
                    and frame_counter % CAPTURE_EVERY_N_FRAMES == 0):
                letter_db.add_sample(rec_label, features)
                rec_count += 1
                if rec_count >= SAMPLES_PER_LETTER:
                    print(f"Saved {rec_count} vectors for '{rec_label}'.")
                    state = "idle"

        # --- Words: both hands ---
        if (state == "capturing_word" and len(hands) == 2
                and frame_counter % CAPTURE_EVERY_N_FRAMES == 0):
            word_db.add_sample(rec_label, make_word_features(hands))
            rec_count += 1
            if rec_count >= SAMPLES_PER_WORD:
                print(f"Saved {rec_count} vectors for '{rec_label}'.")
                state = "idle"

        # --- Recognition: one hand -> letter, two hands -> word ---
        if state == "idle" and hands:
            if len(hands) == 2:
                guess, conf = word_db.predict(make_word_features(hands))
                label = ("no word library yet" if guess is None
                         else f"Word: {guess.replace('_', ' ')} ({conf:.0%})")
            else:
                guess, conf = letter_db.predict(make_features(*hands[0]))
                label = ("no letter library yet" if guess is None
                         else f"Letter: {guess} ({conf:.0%})")
            cv2.putText(frame, label, (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

        # --- On-screen instructions ---
        if state == "idle":
            msg = "R = record letter | W = record word | Q = quit"
        elif state == "await_letter":
            msg = "Press the LETTER key (A-Z) to record | ESC = cancel"
        elif state == "typing_word":
            msg = f"Type word, ENTER = ok, ESC = cancel: {typed}_"
        elif state == "countdown":
            left_s = max(1, int(np.ceil(countdown_end - time.time())))
            msg = f"Get ready for '{rec_label}': {left_s}"
        elif state == "capturing":
            msg = f"Recording '{rec_label}': {rec_count}/{SAMPLES_PER_LETTER} - hold the gesture"
        else:
            msg = f"Recording '{rec_label}': {rec_count}/{SAMPLES_PER_WORD}"
            if len(hands) < 2:
                msg += " - SHOW BOTH HANDS"
        cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 200, 255), 2)

        cv2.imshow("ASL learner", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 255:
            continue
        if state == "idle":
            if key == ord("q"):
                break
            if key == ord("r"):
                state = "await_letter"
            elif key == ord("w"):
                typed = ""
                state = "typing_word"
        elif state == "await_letter":
            if key == 27:                                 # ESC
                state = "idle"
            elif chr(key).isascii() and chr(key).isalpha():
                rec_label = chr(key).upper()
                rec_count = 0
                state = "capturing"
        elif state == "typing_word":
            if key == 27:
                state = "idle"
            elif key in (10, 13):                         # ENTER
                word = typed.strip().replace(" ", "_")
                if word:
                    rec_label = word
                    rec_count = 0
                    countdown_end = time.time() + WORD_COUNTDOWN_SECONDS
                    state = "countdown"
            elif key in (8, 127):                         # BACKSPACE
                typed = typed[:-1]
            else:
                c = chr(key)
                if (c.isascii() and (c.isalnum() or c in " -")
                        and len(typed) < MAX_WORD_LENGTH):
                    typed += c.upper()
        elif key == 27:          # ESC cancels countdown / stops recording early
            state = "idle"

cap.release()
cv2.destroyAllWindows()
