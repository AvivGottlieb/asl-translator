from collections import Counter, deque
import os, shutil, subprocess, threading, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import asl_ui as ui                # the screen: start menu, panels, text box
from face_age_gender import FaceVoice, VOICES   # face -> age group + gender
from voice_speaker import Speaker               # says the text in that voice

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
painter = ui.Painter()
fps, fps_time = 0.0, time.time()
_library_cache = (None, [])
lib_scroll, lib_scroll_max = 0, 0     # library list scrolled down by (pixels)


def on_mouse(event, x, y, flags, param):
    global mouse_pos, lib_scroll
    if event == cv2.EVENT_MOUSEWHEEL:      # wheel scrolls the library list
        step = -60 if flags > 0 else 60    # flags > 0 = wheel turned up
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
        ui.copy_text(spelled_text)
    elif raw == 22:                                 # Ctrl+V
        pasted = ui.paste_text().replace("\r", "")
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
    global rec_count, adding_more, rec_kind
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
        painter.text((x, y), "Nothing learned yet - use Training mode.", 20, ui.MUTED)
        return
    global lib_scroll, lib_scroll_max
    clickable = show_counts and state == "idle"     # teaching: click = add more
    top = y
    y -= lib_scroll                                 # mouse wheel scrolls the list
    visible = lambda yy, hh: yy >= top and yy + hh <= bottom
    for title, kind, items in rows:
        if visible(y, 22):
            painter.text((x, y), title, 18, ui.MUTED, True)
        y += 30
        cx = x
        for raw, count in items:
            name = raw.replace("_", " ")
            label = f"{name}  {count}" if show_counts else name
            cw = ui.text_width(label, 17) + 22
            if cx + cw > x + w:
                cx, y = x, y + 36
            if visible(y, 30):
                hover = clickable and kind and (cx <= mouse_pos[0] < cx + cw
                                                and y <= mouse_pos[1] < y + 30)
                ui.rounded_rect(img, cx, y, cw, 30,
                                ui.ACCENT if hover else ui.CARD_LIGHT, 15)
                painter.text((cx + cw / 2, y + 15), label, 17, ui.TEXT, False, "mm")
                if clickable and kind:
                    buttons.append(ui.Button(cx, y, cw, 30, "", f"more|{kind}|{raw}"))
            cx += cw + 8
        y += 44
    lib_scroll_max = max(0, y + lib_scroll - bottom)
    lib_scroll = min(lib_scroll, lib_scroll_max)
    if lib_scroll_max:                              # small scroll bar on the right
        h = bottom - top
        bar = max(30, h * h // (h + lib_scroll_max))
        by = top + (h - bar) * lib_scroll // lib_scroll_max
        ui.rounded_rect(img, x + w + 4, by, 5, bar, ui.BORDER, 2)


def draw_history(img, x, y, w, bottom):
    if not history:
        painter.text((x, y), "Letters and words you sign will be listed here.",
                     20, ui.MUTED)
        return
    colors = {"Letter": ui.ACCENT, "Word": ui.GREEN, "Mark": ui.YELLOW}
    for when, kind, value in history:
        if y + 34 > bottom:
            return
        painter.text((x, y + 15), when, 17, ui.MUTED, False, "lm")
        ui.rounded_rect(img, x + 90, y + 2, 76, 26, colors.get(kind, ui.BORDER), 13)
        painter.text((x + 128, y + 15), kind, 15, ui.BG, True, "mm")
        painter.text((x + 182, y + 15), value, 22, ui.TEXT, True, "lm")
        y += 36


def draw_text_box(img, x, y, w, h, size):
    """The translated text, with a blinking cursor while editing."""
    global buttons
    ui.rounded_rect(img, x, y, w, h, ui.CARD, 16)
    ui.rounded_rect(img, x, y, w, h, ui.ACCENT if editing else ui.BORDER, 16,
                    thickness=2 if editing else 1)
    painter.text((x + 18, y + 14), "TEXT", 16, ui.MUTED, True)
    hint = ("EDITING - ENTER / ESC = done" if editing
            else "click here (or E) to edit")
    painter.text((x + w - 18, y + 14), hint, 15,
                 ui.ACCENT if editing else ui.MUTED, False, "ra")
    buttons.append(ui.Button(x, y, w, h, "", "textbox"))

    inner_w, line_h = w - 36, int(size * 1.35)
    lines = ui.wrap(spelled_text, size, inner_w)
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
                     size - 8, ui.MUTED)
    for k in range(first, min(len(lines), first + visible)):
        s, e = lines[k]
        painter.text((x + 18, ty + (k - first) * line_h), spelled_text[s:e], size, ui.TEXT)
        if editing and k == cur_line and int(time.time() * 2) % 2 == 0:
            cx = int(x + 18 + ui.text_width(spelled_text[s:cursor], size))
            cy = ty + (k - first) * line_h
            cv2.line(img, (cx, cy + 4), (cx, cy + line_h - 4), ui.ACCENT, 2)


MOOD_COLORS = {"HAPPY": ui.GREEN, "SAD": ui.ACCENT, "ANGRY": ui.RED,
               "WORRIED": ui.PURPLE, "NEUTRAL": ui.CARD_LIGHT}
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
                 ui.PURPLE, 2, cv2.LINE_AA)
    if "chin" in anchors and "hairline" in anchors:
        cv2.line(img, to(anchors["hairline"]), to(anchors["chin"]), ui.PURPLE, 1, cv2.LINE_AA)
    near, center, point = hand_location(hands)
    if near:
        a, b = to(center), to(point)
        cv2.line(img, a, b, ui.YELLOW, 2, cv2.LINE_AA)
        cv2.circle(img, a, 7, ui.YELLOW, -1, cv2.LINE_AA)
    for name, p in anchors.items():
        at = to(p)
        cv2.circle(img, at, 8 if name == near else 6, ui.YELLOW if name == near else ui.PURPLE,
                   -1, cv2.LINE_AA)
        cv2.circle(img, at, 9 if name == near else 7, (255, 255, 255), 1, cv2.LINE_AA)
        painter.text((at[0] + 12, at[1]), name.split("_")[0], 15,
                     ui.YELLOW if name == near else (240, 200, 240), True, "lm")
    return near


def mini_bar(img, x, y, w, label, value, threshold, on, color):
    painter.text((x, y), label, 15, ui.TEXT if on else ui.MUTED, True)
    ui.progress_bar(img, x, y + 22, w, 10, value, color if on else ui.BORDER)
    tx = int(x + w * min(threshold, 1))                    # where it triggers
    cv2.line(img, (tx, y + 19), (tx, y + 35), ui.TEXT, 1)


def build_screen(frame, hands, msg):
    """Puts the whole screen together. Returns the picture to show."""
    global buttons
    buttons = []
    img = np.full((ui.SCREEN_H, ui.SCREEN_W, 3), ui.BG, np.uint8)
    training = app_mode == "train"

    # --- camera + body tracking ---
    cx, cy, cw, ch = CAM_BOX
    ui.rounded_rect(img, cx - 2, cy - 2, cw + 4, ch + 4, ui.CARD, 12)
    cam = ui.paste_camera(img, frame, cx, cy, cw, ch)
    near = draw_body(img, cam, hands)
    ox, oy, nw, nh = cam
    if face_voice.enabled and face_voice.box is not None:      # face + voice label
        s = nw / frame.shape[1]
        bx, by_, bw_, bh = (v * s for v in face_voice.box)
        bx, by_ = ox + bx, oy + by_
        ui.rounded_rect(img, bx, by_, bw_, bh, ui.ACCENT, 12, thickness=2)
        v = face_voice.voice
        tag = (f"Analyzing face {len(face_voice.readings)}/6" if v is None else
               VOICES[v][1] + (" (manual)" if face_voice.manual is not None
                               else f"  ~{face_voice.age:.0f}"))
        tw = ui.text_width(tag, 17, True) + 24
        ui.rounded_rect(img, bx, max(oy, by_ - 38), tw, 32, ui.ACCENT, 16)
        painter.text((bx + tw / 2, max(oy, by_ - 38) + 16), tag, 17, ui.BG, True, "mm")
    if question_mode or (spelled_text.endswith("?") and brow_streak > 0):
        ui.rounded_rect(img, ox + nw - 110, oy + 20, 90, 90, ui.YELLOW, 45)
        painter.text((ox + nw - 65, oy + 62), "?", 64, ui.BG, True, "mm")
    if time.time() - wink_flash < 0.8:
        ui.rounded_rect(img, ox + 20, oy + 20, 200, 50, ui.RED, 25)
        painter.text((ox + 120, oy + 45), "wink: deleted", 20, ui.TEXT, True, "mm")
    if calib_frames > 0:
        ui.rounded_rect(img, ox + nw / 2 - 260, oy + nh - 80, 520, 50, ui.YELLOW, 25)
        painter.text((ox + nw / 2, oy + nh - 55), "Relax your face (neutral) for a second...",
                     20, ui.BG, True, "mm")

    # --- status chips under the camera ---
    sx, sy = cx, cy + ch + 18
    chips = [(("SPELLING LETTERS  (close mouth for words)" if spelling_active
               else "WORDS  (open mouth to spell)"),
              ui.GREEN if spelling_active else ui.CARD_LIGHT,
              ui.BG if spelling_active else ui.TEXT)]
    if question_mode:
        chips.append(("QUESTION ?", ui.YELLOW, ui.BG))
    chips.append((f"Hand near: {near.split('_')[0]}" if near else "Hand near: -",
                  ui.CARD_LIGHT, ui.YELLOW if near else ui.MUTED))
    chips.append(("SPACE = read a moving sign", ui.CARD_LIGHT, ui.MUTED))
    for label, bg, fg in chips:
        wdt = ui.text_width(label, 18, True) + 30
        ui.rounded_rect(img, sx, sy, wdt, 40, bg, 20)
        painter.text((sx + wdt / 2, sy + 20), label, 18, fg, True, "mm")
        sx += wdt + 10
    painter.text((cx + cw, sy + 20), f"{fps:.0f} FPS", 16, ui.MUTED, False, "rm")

    # --- title + mode ---
    px, pw = PANEL_X, PANEL_W
    painter.text((px, 24), "ASL → English", 30, ui.TEXT, True)
    buttons.append(ui.Button(px + pw - 76, 24, 76, 36, "Menu", "menu", size=15))
    buttons.append(ui.Button(px + pw - 76 - 8 - 96, 24, 96, 36,
                             "Exit full" if fullscreen else "Full", "full", size=15))
    badge = "TRAINING" if training else "PRESENTING"
    bw = ui.text_width(badge, 13, True) + 20
    bx = px + pw - 76 - 8 - 96 - 8 - bw
    ui.rounded_rect(img, bx, 30, bw, 24, ui.GREEN if training else ui.ACCENT, 12)
    painter.text((bx + bw / 2, 42), badge, 13, ui.BG, True, "mm")

    # --- what is recognised right now ---
    ny, nh2 = 76, 118
    ui.rounded_rect(img, px, ny, pw, nh2, ui.CARD, 16)
    painter.text((px + 18, ny + 12), "NOW", 16, ui.MUTED, True)
    if now_label:
        big = now_label
    elif message and state in ("idle", "dyn_ready"):
        big = message
    elif state == "dyn_guessing":
        big = "Reading a moving sign..."
    else:
        big = "Show your hand" if not hands else "..."
    size = 36
    while size > 18 and ui.text_width(big, size, True) > pw - 36:
        size -= 2
    painter.text((px + 18, ny + 62), big, size, ui.YELLOW if now_label else ui.TEXT, True, "lm")
    ui.progress_bar(img, px + 18, ny + nh2 - 26, pw - 36, 10, now_progress,
                    ui.GREEN if now_progress >= 1 else ui.ACCENT)
    if last_added[0] and time.time() - last_added[1] < 1.2:
        painter.text((px + pw - 18, ny + 12), f"added: {last_added[0]}", 18, ui.GREEN,
                     True, "ra")

    # --- face & body: mood, eyebrows (?), wink (delete), mouth (spelling) ---
    fy, fh = ny + nh2 + 10, 122
    ui.rounded_rect(img, px, fy, pw, fh, ui.CARD, 16)
    painter.text((px + 18, fy + 12), "FACE & BODY", 16, ui.MUTED, True)
    dot_x = px + pw - 18
    for label, seen in (("shoulders", "shoulder_a" in anchors), ("face", "chin" in anchors)):
        tw = ui.text_width(label, 15, True)
        painter.text((dot_x, fy + 20), label, 15, ui.TEXT if seen else ui.MUTED, True, "rm")
        cv2.circle(img, (int(dot_x - tw - 12), fy + 20), 6,
                   ui.GREEN if seen else ui.BORDER, -1, cv2.LINE_AA)
        dot_x -= tw + 34
    mood = current_mood
    mw = ui.text_width(mood.title(), 20, True) + 30
    ui.rounded_rect(img, px + 18, fy + 40, mw, 34, MOOD_COLORS.get(mood, ui.CARD_LIGHT), 17)
    painter.text((px + 18 + mw / 2, fy + 57), mood.title(), 20,
                 ui.TEXT if mood in ("NEUTRAL", "ANGRY") else ui.BG, True, "mm")
    painter.text((px + 28 + mw, fy + 57), f"{last_mood_score:.2f}", 16, ui.MUTED,
                 False, "lm")
    # voice (from age + gender): click = change it, like V; and sound on / off
    mute_w, voice_w = 84, 186
    v = face_voice.voice
    vlabel = ("Voice: off" if not face_voice.enabled else
              "Voice: ..." if v is None else f"Voice: {VOICES[v][1]}")
    buttons.append(ui.Button(px + pw - 18 - mute_w - 8 - voice_w, fy + 40, voice_w, 34,
                             vlabel, "voice", active=face_voice.manual is not None,
                             size=14))
    buttons.append(ui.Button(px + pw - 18 - mute_w, fy + 40, mute_w, 34,
                             "Muted" if speaker.muted or not speaker.enabled else "Sound",
                             "mute", active=speaker.enabled and not speaker.muted, size=14))
    bw3 = (pw - 36 - 2 * 16) // 3
    for k, (label, val, thr, on, col) in enumerate((
            ("Eyebrows = ?", brow_score, BROW_RAISE_THRESHOLD, question_mode, ui.YELLOW),
            ("Wink = delete", wink_score, WINK_THRESHOLD, wink_streak > 0, ui.RED),
            ("Mouth = spell", jaw_score, MOUTH_OPEN_THRESHOLD, mouth_open, ui.GREEN))):
        mini_bar(img, px + 18 + k * (bw3 + 16), fy + 82, bw3, label, val, thr, on, col)

    # --- the text + its buttons ---
    ty = fy + fh + 10
    th = 120 if (training or state != "idle") else 190
    draw_text_box(img, px, ty, pw, th, 24 if th < 150 else 28)
    by, bwid = ty + th + 10, (pw - 30) // 4
    for k, (label, action) in enumerate((("Done" if editing else "Edit", "edit"),
                                         ("Copy", "copy"), ("Clear", "clear"),
                                         ("+ Word", "add_word"))):
        buttons.append(ui.Button(px + k * (bwid + 10), by, bwid, 42, label, action,
                                 active=(action == "edit" and editing), size=17))

    # --- bottom card: training / teaching, or history + library ---
    ly = by + 54
    lh = ui.SCREEN_H - 20 - ly
    ui.rounded_rect(img, px, ly, pw, lh, ui.CARD, 16)
    if training or state != "idle":
        painter.text((px + 18, ly + 12), "TEACH THE PROGRAM", 16, ui.MUTED, True)
        bw4 = (pw - 36 - 3 * 8) // 4
        row = {"idle": (("+ Letter", "add_letter"), ("+ Word", "add_word"),
                        ("+ Moving", "add_moving"), ("Videos", "videos")),
               "sign_menu": (("+ Add more", "sm_add"), ("Redo", "sm_redo"),     # clicked
                             ("Delete", "sm_delete"), ("Cancel", "sm_cancel")),  # a sign
               "confirm_delete": (("Yes", "cd_yes"), ("Cancel", "sm_cancel"))}
        if state in row:                            # a row of buttons
            for k, (label, action) in enumerate(row[state]):
                buttons.append(ui.Button(px + 18 + k * (bw4 + 8), ly + 40, bw4, 36,
                                         label, action, size=15))
            yy = ly + 90
        elif state == "typing_word":                # still or moving word?
            for k, (label, dyn) in enumerate((("Still sign", False), ("Moving sign", True))):
                buttons.append(ui.Button(px + 18 + k * 160, ly + 40, 150, 36, label,
                                         "kind_moving" if dyn else "kind_still",
                                         active=dynamic == dyn, size=15))
            yy = ly + 90
        else:
            yy = ly + 40
        lines = ui.wrap(msg, 21, pw - 36, bold=True)
        for k, (s, e) in enumerate(lines[:3]):
            painter.text((px + 18, yy + k * 28), msg[s:e], 21, ui.YELLOW, True)
        yy += 28 * min(3, len(lines)) + 8
        if state in ("capturing", "capturing_word"):
            total = (word_samples if state == "capturing_word" else
                     DYN_SAMPLES_PER_LETTER if rec_label in DYNAMIC_LETTERS
                     else letter_samples)
            ui.progress_bar(img, px + 18, yy, pw - 36, 14, rec_count / max(total, 1), ui.GREEN)
            yy += 26
        if sync_status:
            painter.text((px + 18, yy), sync_status, 16, ui.TEXT)
            yy += 26
        if training:
            dist_str = f"{last_dyn_dist:.2f}" if np.isfinite(last_dyn_dist) else "inf"
            painter.text((px + 18, yy), f"motion {last_motion_mag:.2f}  |  dyn distance "
                         f"{dist_str}", 15, ui.MUTED)
            yy += 26
        painter.text((px + 18, yy + 2), "LIBRARY", 16, ui.MUTED, True)
        draw_library(img, px + 18, yy + 30, pw - 36, ly + lh - 12, show_counts=True)
    else:
        for k, (label, tab) in enumerate((("History", "history"),
                                          ("Signs I know", "library"))):
            buttons.append(ui.Button(px + 14 + k * 160, ly + 12, 150, 36, label,
                                     "tab_" + tab, active=list_tab == tab, size=16))
        if list_tab == "history":
            draw_history(img, px + 18, ly + 62, pw - 36, ly + lh - 12)
        else:
            draw_library(img, px + 18, ly + 62, pw - 36, ly + lh - 12, show_counts=False)

    for b in buttons:
        if b.label:
            b.draw(img, painter, hover=b.hit(*mouse_pos))
    return painter.render(img)


def handle_click(x, y):
    """Runs the button under the mouse. Returns the action name (or None)."""
    global editing, list_tab, app_mode, state, dynamic, typed, message
    global sign_choice, redo_after_delete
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
            ui.copy_text(spelled_text)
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
        elif a == "voice":
            face_voice.cycle()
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
speaker = Speaker()          # says letters and words out loud (in the background)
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
            screen, buttons = ui.draw_menu(painter, hover)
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
                    cv2.circle(frame, p, 3, ui.ACCENT, -1, cv2.LINE_AA)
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
                face_voice.cycle()                  # change the voice by hand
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
ui.close_clipboard()
face_voice.close()
speaker.close()