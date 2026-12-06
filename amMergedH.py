from collections import deque
import os, subprocess, threading, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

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
SAMPLES_PER_LETTER = 200      # vectors saved each time you record a letter
SAMPLES_PER_WORD = 200        # default for words (you can type another number)
MAX_SAMPLES_PER_WORD = 2000    # upper limit for one recording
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
WORD_STABLE_FRAMES = 10        # frames a static word must be held to be typed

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
MOUTH_HOLD_FRAMES = 3          # consecutive frames to confirm mouth state change
LETTER_STABLE_FRAMES = 8       # consecutive frames of same letter to append it
MOOD_THRESHOLD = 0.35          # minimum score to classify an emotion
ANGRY_THRESHOLD = 0.25         # angry has its own, lower threshold (cues are weak)
ANGRY_CUES = ("browDownLeft", "browDownRight", "noseSneerLeft", "noseSneerRight",
              "eyeSquintLeft", "eyeSquintRight", "mouthPressLeft", "mouthPressRight",
              "mouthFrownLeft", "mouthFrownRight", "mouthShrugUpper")
mood_baseline = {}             # your relaxed face (press N to measure it)
MOOD_HOLD_FRAMES = 4           # consecutive frames needed to confirm mood change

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


def push_word(folder, word):
    global sync_status
    with git_lock:
        sync_status = f"Uploading '{word}'..."
        try:
            steps = [("add", "-f", "--", folder)]
            steps.append(("commit", "-m", f"Add samples for word {word}",
                          "--", folder))
            for step in steps:
                r = git(*step)
                if r.returncode != 0:
                    raise RuntimeError(r.stderr or r.stdout)
            r = git("push")
            if r.returncode != 0:      # someone else pushed first: update, retry
                if git("pull", "--rebase", "--autostash").returncode != 0:
                    git("rebase", "--abort")
                r = git("push")
            if r.returncode != 0:
                raise RuntimeError(r.stderr)
            sync_status = f"'{word}' uploaded to GitHub"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            sync_status = f"'{word}' saved locally, upload FAILED (see terminal)"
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
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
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
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

face_options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=FACE_PATH),
    running_mode=vision.RunningMode.VIDEO,
    output_face_blendshapes=True,
    num_faces=1,
)
pose_options = vision.PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=POSE_PATH),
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


def add_word_to_text(name):
    """Types a whole word (followed by a space) into the spelled text."""
    global spelled_text, word_has_letters, last_committed_letter
    sep = "" if (not spelled_text or spelled_text.endswith(" ")) else " "
    spelled_text += f"{sep}{name.replace('_', ' ')} "
    word_has_letters = False
    last_committed_letter = None

frame_counter = 0
last_ts = -1

# ----------------------------------------------------------------------
# Live text window: what you sign appears here and you can edit it by hand.
# (Runs in the same loop as the camera - no threads - so it works everywhere.)
# ----------------------------------------------------------------------
editor_root = None
editor_box = None
editor_text = ""       # what the window held after the last sync


def close_editor():
    global editor_root, editor_box
    try:
        editor_root.destroy()
    except Exception:
        pass
    editor_root = editor_box = None


def make_editor():
    global editor_root, editor_box, editor_text
    if editor_root is not None:
        return
    try:
        import tkinter as tk
        root = tk.Tk()
        root.title("ASL -> English (you can edit this text)")
        root.geometry("560x260+40+40")
        box = tk.Text(root, wrap="word", font=("Segoe UI", 20), undo=True)
        bar = tk.Frame(root)

        def copy_all():
            root.clipboard_clear()
            root.clipboard_append(box.get("1.0", "end-1c"))

        tk.Button(bar, text="Copy", command=copy_all).pack(side="left", padx=4, pady=4)
        tk.Button(bar, text="Clear",
                  command=lambda: box.delete("1.0", "end")).pack(side="left", padx=4, pady=4)
        bar.pack(side="bottom", fill="x")
        box.pack(side="top", fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", close_editor)
    except Exception as e:
        print(f"Text window unavailable ({e}); the text is shown on the video only.")
        return
    editor_root, editor_box = root, box
    box.insert("end", spelled_text)
    editor_text = spelled_text


def sync_editor():
    """Two-way sync between spelled_text (the program) and the window (you)."""
    global spelled_text, editor_text, word_has_letters, last_committed_letter
    if editor_root is None:
        return
    try:
        editor_root.update()
        mine = editor_box.get("1.0", "end-1c")
        user_changed = mine != editor_text
        program_changed = spelled_text != editor_text
        if user_changed:                       # you typed: your text wins
            new = mine
            if program_changed and spelled_text.startswith(editor_text):
                added = spelled_text[len(editor_text):]     # keep what was just signed
                editor_box.insert("end", added)
                new = mine + added
            spelled_text = new
            word_has_letters = len(spelled_text.split(" ")[-1]) > 0
            last_committed_letter = None
        elif program_changed:                  # the program typed or deleted
            if spelled_text.startswith(editor_text):
                editor_box.insert("end", spelled_text[len(editor_text):])
            elif editor_text.startswith(spelled_text):
                n = len(editor_text) - len(spelled_text)
                editor_box.delete(f"end-{n + 1}c", "end-1c")
            else:
                editor_box.delete("1.0", "end")
                editor_box.insert("end", spelled_text)
            editor_box.see("end")
        editor_text = spelled_text
    except Exception:                          # window closed or broken
        close_editor()


make_editor()

cap = cv2.VideoCapture(0)   # try 1 if you have multiple cameras
with vision.HandLandmarker.create_from_options(options) as landmarker, \
        vision.FaceLandmarker.create_from_options(face_options) as face_tracker, \
        vision.PoseLandmarker.create_from_options(pose_options) as pose_tracker:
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

        # --- Face and shoulders ---
        now = time.time()
        face_result = face_tracker.detect_for_video(mp_img, ts)   # every frame
        pose_result = (pose_tracker.detect_for_video(mp_img, ts)
                       if frame_counter % BODY_EVERY_N_FRAMES == 0 or not anchors
                       else None)
        for name, point in find_anchors(face_result, pose_result).items():
            anchors[name], anchor_seen[name] = point, now
        anchors = {n: v for n, v in anchors.items()
                   if now - anchor_seen[n] <= BODY_MEMORY_SECONDS}
        for name, point in anchors.items():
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
            if (wink_streak >= WINK_HOLD_FRAMES and wink_armed
                    and wink_cooldown == 0 and spelled_text):
                spelled_text = spelled_text[:-1]
                last_committed_letter = None
                word_has_letters = len(spelled_text.split(" ")[-1]) > 0
                wink_armed = False
                wink_cooldown = WINK_COOLDOWN_FRAMES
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
                if rec_count >= SAMPLES_PER_LETTER:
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
        if message and state in ("idle", "dyn_ready"):
            cv2.putText(frame, message, (10, h - 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # --- Recognition: one hand -> letter or word, two hands -> word ---
        found = None      # ("Letter" | "Word", name) from OUR static libraries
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
                    found = ("Letter", guess)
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
                    found = ("Word", chosen or guess)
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
                    found = ("Word", guess)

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
            cv2.putText(frame, label, (10, h - 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)

            # --- Typing into the spelled text ---
            if dyn_name is not None:
                if dyn_name in DYNAMIC_LETTERS:
                    if dyn_name != last_committed_letter:
                        spelled_text += dyn_name
                        word_has_letters = True
                        last_committed_letter = dyn_name
                        candidate_letter = None
                        letter_streak = 0
                        dyn_cooldown = 15
                else:
                    add_word_to_text(dyn_name)
                    dyn_cooldown = WORD_COOLDOWN_FRAMES
                word_candidate, word_streak = None, 0
            elif found is not None and found[0] == "Letter" and spelling_active:
                if found[1] == candidate_letter:
                    letter_streak += 1
                    if (letter_streak >= LETTER_STABLE_FRAMES
                            and found[1] != last_committed_letter):
                        spelled_text += found[1]
                        word_has_letters = True
                        last_committed_letter = found[1]
                else:
                    candidate_letter = found[1]
                    letter_streak = 1
            elif found is not None and found[0] == "Word" and not spelling_active:
                if found[1] == word_candidate:
                    word_streak += 1
                    if word_streak >= WORD_STABLE_FRAMES and found[1] != last_word:
                        add_word_to_text(found[1])
                        last_word = found[1]
                else:
                    word_candidate, word_streak = found[1], 1
            else:
                word_candidate, word_streak = None, 0

        if not (spelling_active and hands):
            candidate_letter = None
            letter_streak = 0
        if not hands:                       # lowering the hands allows repeats
            word_candidate, word_streak, last_word = None, 0, None

        # --- Text, mood and debug info ---
        if spelled_text.endswith("?"):
            cv2.putText(frame, "?", (w - 60, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 255), 4)
        if calib_frames > 0:
            cv2.putText(frame, "Relax your face (neutral) for a second...", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Mood: {current_mood} ({last_mood_score:.2f})",
                    (w - 290, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 120), 2)
        cv2.putText(frame, f"Spell [{'ON' if spelling_active else 'OFF'}]: {spelled_text}",
                    (10, h - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 255, 0) if spelling_active else (255, 255, 255), 2)
        dist_str = f"{last_dyn_dist:.2f}" if np.isfinite(last_dyn_dist) else "inf"
        cv2.putText(frame,
                    f"Mot: {last_motion_mag:.2f} | Dist: {dist_str} | Brow: {brow_score:.2f} | Wink: {wink_score:.2f} | Jaw: {jaw_score:.2f}",
                    (10, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 230, 255), 2)
        cv2.putText(frame,
                    f"Q: {'ON' if question_mode else 'OFF'} | Moving letters: {','.join(sorted(DYNAMIC_LETTERS))} | Videos: {WORDS_VIDEO_DIR}",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255) if question_mode else (200, 200, 200), 2)

        # --- On-screen instructions ---
        if state == "idle":
            msg = "R letter W word D moving SPACE read T videos C clear N calibrate E text Q quit"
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
            msg = f"How many vectors? ENTER = {SAMPLES_PER_WORD}: {typed_count}_"
        elif state == "countdown":
            left_s = max(1, int(np.ceil(countdown_end - time.time())))
            msg = f"Get ready for '{rec_label}': {left_s}"
        elif state == "capturing":
            total = (DYN_SAMPLES_PER_LETTER if rec_label in DYNAMIC_LETTERS
                     else SAMPLES_PER_LETTER)
            msg = f"Recording '{rec_label}': {rec_count}/{total} - hold / move the gesture"
        else:
            msg = f"Recording '{rec_label}': {rec_count}/{word_samples}"
            if len(hands) != word_hands:
                msg += (" - SHOW BOTH HANDS" if word_hands == 2
                        else " - SHOW ONE HAND")
        cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 200, 255), 2)

        if sync_status:
            cv2.putText(frame, sync_status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)

        sync_editor()
        cv2.imshow("ASL learner", frame)
        key = cv2.waitKey(1) & 0xFF
        if take_over:
            key = ord(" ")
        if key == 255:
            continue
        if state == "idle":
            if key == ord("q"):
                break
            if key == ord("r"):
                state = "await_letter"
            elif key in (ord("w"), ord("d")):
                dynamic = key == ord("d")
                typed = ""
                message = ""
                state = "typing_word"
            elif key == ord(" "):
                if mouth_open:
                    message = "Spelling mode is on (mouth open): close your mouth to read words"
                else:
                    take, take_start, message = [], time.time(), ""
                    state = "dyn_guessing"
            elif key in (ord("t"), ord("T")):
                train_from_word_videos(WORDS_VIDEO_DIR, legacy_db)
            elif key in (ord("n"), ord("N")):
                calib_frames, calib_sum, calib_n = 30, {}, 0      # relax your face
            elif key in (ord("e"), ord("E")):
                make_editor()
            elif key in (ord("c"), ord("C")):
                spelled_text = ""
                word_has_letters = False
                last_committed_letter = None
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
                state = "capturing"
        elif state == "typing_word":
            if key == 27:
                state = "idle"
            elif key in (10, 13):                         # ENTER
                word = typed.strip().replace(" ", "_")
                if word:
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
                typed_count = ""
                takes_saved = 0
                state = "dyn_ready" if dynamic else "typing_count"
        elif state == "typing_count":
            if key == 27:
                state = "idle"
            elif key in (10, 13):                         # ENTER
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
close_editor()