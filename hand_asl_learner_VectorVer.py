import os, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))   # folder of this script
DB_DIR = os.path.join(HERE, "asl_database")  # the "database": one sub-folder per letter
SAMPLES_PER_LETTER = 200      # vectors saved each time you record a letter
CAPTURE_EVERY_N_FRAMES = 3     # spacing between saved samples (variety)
DELETE_OLD_IMAGES = False      # True = also delete .jpg files from older versions
                               # when they are converted to vectors
K_NEIGHBORS = 5                # how many closest stored samples vote
UNKNOWN_DISTANCE = 0.8         # larger distance than this -> show "?"

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")
if not os.path.exists(MODEL_PATH):
    print("Downloading model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# MediaPipe can't open files whose path has Hebrew (non-English) characters
# on Windows, so Python reads the model and hands MediaPipe the bytes.
with open(MODEL_PATH, "rb") as f:
    MODEL_BYTES = f.read()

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

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_buffer=MODEL_BYTES),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# Recording state: "idle" -> "await_letter" -> "capturing" -> "idle"
state = "idle"
rec_letter = None
rec_count = 0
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
                label = "no library yet" if letter is None else f"{letter} ({conf:.0%})"
                cv2.putText(frame, label, (px[0][0], px[0][1] + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

            up = [k for k, v in info["extended"].items() if v]
            cv2.putText(frame, f"{side}: {','.join(up)}",
                        (px[0][0], px[0][1] + 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # --- On-screen instructions ---
        if state == "idle":
            msg = "R = record a new letter | Q = quit"
        elif state == "await_letter":
            msg = "Press the LETTER key (A-Z) to record | ESC = cancel"
        else:
            msg = f"Recording '{rec_letter}': {rec_count}/{SAMPLES_PER_LETTER} - hold the gesture"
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
