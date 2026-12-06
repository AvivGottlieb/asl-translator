import os, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from face_age_gender import FaceVoice     # face -> age group + gender (voice)
from voice_speaker import Speaker         # says the letters in that voice

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))   # folder of this script
DB_DIR = os.path.join(HERE, "asl_database")  # static letters: one sub-folder per letter
MOTION_DB_DIR = os.path.join(HERE, "asl_motion_database")  # dynamic letters (J, Z)
SAMPLES_PER_LETTER = 200      # vectors saved each time you record a letter
CAPTURE_EVERY_N_FRAMES = 3     # spacing between saved samples (variety)
DELETE_OLD_IMAGES = False      # True = also delete .jpg files from older versions
                               # when they are converted to vectors
K_NEIGHBORS = 5                # how many closest stored samples vote
UNKNOWN_DISTANCE = 0.8         # larger distance than this -> show "?"

# --- Dynamic letters (a movement, not a still pose) ---
MOTION_ENABLED = False         # moving letters (J, Z) are switched OFF for now.
                               # The code and the recordings are kept - set this
                               # to True to bring them back.
# Only the PATH of two fingertips is saved (no video): 16 points each,
# plus the average hand shape during the movement.
SAMPLES_PER_MOTION = 30        # movements to record each time (M + letter);
                               # press M + the letter again to add 30 more
MOTION_TIPS = (8, 20)          # index tip (draws Z) and pinky tip (draws J)
MOTION_POINTS = 16             # each path is resampled to this many points
SHAPE_WEIGHT = 0.5             # how much the hand shape matters vs. the path
MOTION_UNKNOWN_DISTANCE = 2.5  # larger distance than this -> not a known movement
MOTION_START_SPEED = 0.06      # fingertip speed (palm sizes / frame) that starts a movement
MOTION_STOP_SPEED = 0.03       # below this the hand counts as "still"
MOTION_STILL_FRAMES = 6        # still frames in a row that end a movement
SPEED_SMOOTH_FRAMES = 5        # speed is averaged over this many frames
                               # (more = less sensitive to camera jitter)
MOTION_MIN_FRAMES = 8          # shorter movements are ignored
MOTION_MAX_FRAMES = 90         # a movement is cut after this many frames
MOTION_MIN_EXTENT = 0.6        # smaller movements (in palm sizes) are ignored and
                               # not drawn - raise it if still letters draw a trail
MOTION_READY_FRAMES = 6        # hand must be calm this long before a movement
                               # counts (so raising the hand into place is ignored)
MOTION_MIN_CURVINESS = 1.2     # path length / start-to-end distance; a straight
                               # line (e.g. lifting the hand) is about 1.0 -> ignored
RESULT_SHOW_SECONDS = 2.0      # how long a recognised movement stays on screen

# --- Speaking ---
SPEAK_STABLE_FRAMES = 12       # a still letter must stay the same this many frames
                               # (~0.4 s) before it is said out loud
SPEAK_RESET_FRAMES = 15        # hand gone this many frames -> the same letter
                               # may be said again (for double letters, e.g. "LL")

LETTER_FEATURES = 63           # 21 landmarks * (x, y, z)
MOTION_FEATURES = MOTION_POINTS * 2 * len(MOTION_TIPS) + LETTER_FEATURES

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
TRAIL_COLORS = [(255, 0, 255), (255, 255, 0)]   # index = magenta, pinky = cyan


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


def resample(path, n):
    """Stretch/squeeze a (T, 2) path to exactly n points (speed-independent)."""
    path = np.asarray(path, dtype=np.float32)
    t_old = np.linspace(0, 1, len(path))
    t_new = np.linspace(0, 1, n)
    return np.stack([np.interp(t_new, t_old, path[:, k])
                     for k in range(path.shape[1])], axis=1)


def make_motion_features(frames, side):
    """Turns one movement into a fixed-size vector:
    the path of each fingertip in MOTION_TIPS (start = 0,0, scaled to the
    size of the movement, resampled to MOTION_POINTS) + the average hand shape."""
    tips = np.array([f["tips"] for f in frames], dtype=np.float32)   # (T, tips, 2)
    tips = tips - tips[0]                      # 1) every path starts at (0, 0)
    # 2) The path is NOT mirrored for left hands: MediaPipe sometimes mixes up
    #    left/right for a pointing hand, and flipping then turned Z backwards.
    extent = max(np.ptp(tips[..., 0]), np.ptp(tips[..., 1]))
    if extent > 0:                             # 3) big or small Z look the same
        tips /= extent
    paths = [resample(tips[:, k], MOTION_POINTS).flatten()
             for k in range(tips.shape[1])]
    shape = np.mean([f["shape"] for f in frames], axis=0) * SHAPE_WEIGHT
    return np.concatenate(paths + [shape])


# ----------------------------------------------------------------------
# Motion tracker: notices when the hand starts moving and when it stops,
# and hands back the frames of one complete movement.
# ----------------------------------------------------------------------
class MotionTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = []
        self.active = False
        self.still = 0
        self.recent_tips = []     # last few fingertip positions (to smooth jitter)
        self.ready = 0            # how many frames the hand has been calm
        self.reject = None        # why the last movement was ignored (for the user)
        self.prev_frame = None
        self.side = None
        self.palm = 1.0

    def _tip_extents(self):
        """How far each fingertip has travelled in the current movement
        (biggest of width/height of its path, in palm sizes)."""
        path = np.array([f["tips"] for f in self.frames])          # (T, tips, 2)
        return np.maximum(np.ptp(path[..., 0], axis=0),
                          np.ptp(path[..., 1], axis=0)) / self.palm

    @property
    def significant(self):
        """True only when the current movement looks like a moving letter:
        long and big enough AND bending (Z and J always bend; shifting the
        hand while showing a still letter is a straight line) - so still
        letters don't draw a trail."""
        if not (self.active and len(self.frames) >= MOTION_MIN_FRAMES):
            return False
        ext = self._tip_extents()
        if float(ext.max()) < MOTION_MIN_EXTENT:
            return False
        p = np.array([f["tips"][int(np.argmax(ext))] for f in self.frames],
                     dtype=np.float32)
        length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        direct = float(np.linalg.norm(p[-1] - p[0])) or 1e-6
        return length / direct >= MOTION_MIN_CURVINESS

    def main_tip(self):
        """Index (in MOTION_TIPS) of the fingertip that is doing the drawing."""
        return int(np.argmax(self._tip_extents()))

    def update(self, px, side, shape):
        """Call once per frame with the first hand. Returns (frames, side) when
        a movement has just finished, otherwise None."""
        tips = np.array([px[t] for t in MOTION_TIPS], dtype=np.float32)
        palm = float(np.linalg.norm(np.subtract(px[9], px[WRIST]))) or 1.0
        self.palm = palm
        # Speed = average movement per frame over the last few frames, so the
        # camera's small jitter doesn't look like movement.
        self.recent_tips = (self.recent_tips + [tips])[-SPEED_SMOOTH_FRAMES - 1:]
        span = len(self.recent_tips) - 1
        speed = (0.0 if span == 0 else
                 float(np.max(np.linalg.norm(tips - self.recent_tips[0], axis=1)))
                 / span / palm)
        frame = {"tips": tips, "shape": shape}

        if not self.active:
            if speed <= MOTION_START_SPEED:
                self.ready += 1                # hand is calm
            else:
                if self.ready >= MOTION_READY_FRAMES:
                    self.active = True         # hand started moving after a pause
                    self.side = side
                    self.still = 0
                    self.frames = ([self.prev_frame, frame] if self.prev_frame
                                   else [frame])
                else:
                    self.reject = "ignored: hold your hand still a moment first"
                self.ready = 0
            self.prev_frame = frame
            return None

        self.frames.append(frame)
        self.still = self.still + 1 if speed < MOTION_STOP_SPEED else 0
        if self.still < MOTION_STILL_FRAMES and len(self.frames) < MOTION_MAX_FRAMES:
            return None

        # Movement finished: drop the still frames at the end
        frames = self.frames[:-self.still] if self.still else self.frames
        side = self.side
        self.ready = self.still        # the pause at the end counts as "ready"
        self.active = False
        self.frames = []
        self.still = 0
        self.prev_frame = frame

        path = np.array([f["tips"] for f in frames], dtype=np.float32)
        extent = max(np.ptp(path[..., 0]), np.ptp(path[..., 1])) / palm
        if len(frames) < MOTION_MIN_FRAMES:
            self.reject = (f"ignored: too short ({len(frames)} frames, "
                           f"need {MOTION_MIN_FRAMES}) - move a bit slower")
            return None
        if extent < MOTION_MIN_EXTENT:
            self.reject = (f"ignored: too small ({extent:.2f} palm sizes, "
                           f"need {MOTION_MIN_EXTENT}) - make it bigger")
            return None
        # A (nearly) straight line - like lifting the hand - is not a letter
        tip = int(np.argmax(np.maximum(np.ptp(path[..., 0], axis=0),
                                       np.ptp(path[..., 1], axis=0))))
        p = path[:, tip]
        length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
        direct = float(np.linalg.norm(p[-1] - p[0])) or 1e-6
        if length / direct < MOTION_MIN_CURVINESS:
            self.reject = "ignored: almost a straight line"
            return None
        return frames, side


# ----------------------------------------------------------------------
# Gesture database: folders on disk + a copy of all fingerprints in memory
# ----------------------------------------------------------------------
class GestureDB:
    def __init__(self, root, n_features, unknown_distance, kind):
        self.root = root
        self.n_features = n_features
        self.unknown_distance = unknown_distance
        self.last_distance = None
        os.makedirs(root, exist_ok=True)
        self.X = np.empty((0, n_features))
        self.labels = []
        self.load()
        print(f"Loaded {len(self.labels)} samples for {kind}: "
              f"{sorted(set(self.labels)) or 'none yet'}")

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
            merged = list(np.load(self._path(letter)).astype(np.float32)) + merged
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

    def add_sample(self, letter, features):
        """Append one vector to the letter's single vectors.npy."""
        folder = os.path.join(self.root, letter)
        os.makedirs(folder, exist_ok=True)         # new folder per letter
        path = self._path(letter)
        old = (np.load(path) if os.path.exists(path)
               else np.empty((0, self.n_features)))
        np.save(path, np.vstack([old, features]).astype(np.float16))
        self.X = np.vstack([self.X, features])
        self.labels.append(letter)

    def predict(self, features):
        """k-nearest-neighbour vote. Returns (letter or '?', confidence)."""
        if len(self.labels) == 0:
            return None, 0.0
        d = np.linalg.norm(self.X - features, axis=1)
        order = np.argsort(d)[:K_NEIGHBORS]
        self.last_distance = float(d[order[0]])
        if d[order[0]] > self.unknown_distance:
            return "?", 0.0
        votes = {}
        for i in order:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + 1 / (d[i] + 1e-6)
        best = max(votes, key=votes.get)
        return best, votes[best] / sum(votes.values())


def run():
    letter_db = GestureDB(DB_DIR, LETTER_FEATURES, UNKNOWN_DISTANCE, "letters")
    motion_db = (GestureDB(MOTION_DB_DIR, MOTION_FEATURES,
                           MOTION_UNKNOWN_DISTANCE, "moving letters")
                 if MOTION_ENABLED else None)
    tracker = MotionTracker()
    face_voice = FaceVoice()
    speaker = Speaker()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=MODEL_BYTES),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Recording states:
    #   still letters:  "idle" -> "await_letter" -> "capturing" -> "idle"
    #   moving letters: "idle" -> "await_motion" -> "capturing_motion" -> "idle"
    state = "idle"
    rec_letter = None
    rec_count = 0
    frame_counter = 0
    last_ts = -1
    motion_result = None      # (text, until_time) of the last recognised movement
    motion_note = None        # (text, until_time): why a movement was ignored
    quiet_until = 0.0         # don't show those notes until this time
    stable_letter, stable_count = None, 0   # still letter seen in recent frames
    last_spoken = None        # letter said last (not repeated while held)
    no_hand_frames = 0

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
            face_voice.update(frame, mp_img, ts, frame_counter)
            now = time.time()
            first_hand = None                                # (px, side, features)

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
                if i == 0:
                    first_hand = (px, side, features)

                # --- Recording a still letter (first hand only) ---
                if (state == "capturing" and i == 0
                        and frame_counter % CAPTURE_EVERY_N_FRAMES == 0):
                    letter_db.add_sample(rec_letter, features)
                    rec_count += 1
                    if rec_count >= SAMPLES_PER_LETTER:
                        print(f"Saved {rec_count} vectors for '{rec_letter}'.")
                        state = "idle"

                # --- Recognition of still letters ---
                if state == "idle":
                    if i == 0 and tracker.significant:
                        label = "moving..."
                        stable_letter, stable_count = None, 0
                    else:
                        letter, conf = letter_db.predict(features)
                        label = ("no library yet" if letter is None
                                 else f"{letter} ({conf:.0%})")
                        # Say the letter once it has been steady for a moment
                        if i == 0:
                            if letter == stable_letter:
                                stable_count += 1
                            else:
                                stable_letter, stable_count = letter, 1
                            if (stable_count == SPEAK_STABLE_FRAMES
                                    and letter not in (None, "?")
                                    and letter != last_spoken):
                                speaker.say(letter, face_voice.voice)
                                last_spoken = letter
                    cv2.putText(frame, label, (px[0][0], px[0][1] + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)

                up = [k for k, v in info["extended"].items() if v]
                cv2.putText(frame, f"{side}: {','.join(up)}",
                            (px[0][0], px[0][1] + 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # --- Moving letters: follow the first hand over time ---
            if first_hand is None:
                tracker.reset()
                no_hand_frames += 1
                stable_letter, stable_count = None, 0
                if no_hand_frames >= SPEAK_RESET_FRAMES:
                    last_spoken = None          # hand was lowered
            else:
                no_hand_frames = 0
                # (switched off: the tracker never runs, so no trail,
                #  no "moving..." label and no moving-letter results)
                done = tracker.update(*first_hand) if MOTION_ENABLED else None
                if tracker.reject:                  # tell the user why, while recording
                    if state == "capturing_motion" and now >= quiet_until:
                        print(tracker.reject)
                        motion_note = (tracker.reject, now + 2.5)
                    tracker.reject = None
                if done is not None:
                    motion_note = None
                    quiet_until = now + 1.0         # no notes right after a success
                    motion_vec = make_motion_features(*done)
                    if state == "capturing_motion":
                        motion_db.add_sample(rec_letter, motion_vec)
                        rec_count += 1
                        print(f"Saved movement {rec_count}/{SAMPLES_PER_MOTION} "
                              f"for '{rec_letter}'.")
                        if rec_count >= SAMPLES_PER_MOTION:
                            state = "idle"
                    elif state == "idle":
                        guess, conf = motion_db.predict(motion_vec)
                        if motion_db.last_distance is not None:
                            print(f"Movement -> {guess} (distance "
                                  f"{motion_db.last_distance:.2f}, limit "
                                  f"{MOTION_UNKNOWN_DISTANCE})")
                        if guess not in (None, "?"):
                            motion_result = (f"{guess} ({conf:.0%})",
                                             now + RESULT_SHOW_SECONDS)
                            speaker.say(guess, face_voice.voice)
                            last_spoken = guess
                            stable_letter, stable_count = None, 0

            # Draw the path only for a real moving letter (not for small
            # adjustments of a still letter), and only for the fingertip
            # that is doing the drawing.
            if tracker.significant:
                k = tracker.main_tip()
                path = np.array([f["tips"][k] for f in tracker.frames], dtype=np.int32)
                cv2.polylines(frame, [path.reshape(-1, 1, 2)], False,
                              TRAIL_COLORS[k], 3)

            # While recording a moving letter, show why a try didn't count
            if state == "capturing_motion" and motion_note and now < motion_note[1]:
                cv2.putText(frame, motion_note[0], (10, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

            # Show the last recognised moving letter
            if motion_result and now < motion_result[1]:
                cv2.putText(frame, f"Moving letter: {motion_result[0]}",
                            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (255, 0, 255), 3)

            # --- On-screen instructions ---
            if state == "idle":
                msg = ("R = record letter"
                       + (" | M = moving letter" if MOTION_ENABLED else "")
                       + " | V = voice"
                       f" | S = sound {'off' if speaker.muted else 'on'} | Q = quit")
            elif state == "await_letter":
                msg = "Press the LETTER key (A-Z) to record | ESC = cancel"
            elif state == "await_motion":
                msg = "Press the MOVING LETTER key (e.g. J, Z) | ESC = cancel"
            elif state == "capturing":
                msg = (f"Recording '{rec_letter}': {rec_count}/{SAMPLES_PER_LETTER}"
                       " - hold the gesture")
            else:
                msg = (f"Recording moving '{rec_letter}': {rec_count}/"
                       f"{SAMPLES_PER_MOTION} - pause, do it, pause | ESC = stop")
            cv2.putText(frame, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 200, 255), 2)

            frame = face_voice.draw(frame)
            cv2.imshow("ASL learner", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            is_letter = chr(key).isascii() and chr(key).isalpha()
            ch = chr(key).lower()          # works with Caps Lock on too
            if state == "idle":
                if ch == "q" or key == 27:    # Q or ESC = quit
                    break
                if ch == "r":
                    state = "await_letter"
                elif ch == "m" and MOTION_ENABLED:
                    state = "await_motion"
                elif ch == "v":
                    face_voice.cycle()
                elif ch == "s":
                    speaker.toggle_mute()
            elif state in ("await_letter", "await_motion"):
                if key == 27:                                 # ESC
                    state = "idle"
                elif is_letter:
                    rec_letter = chr(key).upper()
                    rec_count = 0
                    if state == "await_letter":
                        state = "capturing"
                    else:
                        tracker.reset()
                        state = "capturing_motion"
            elif key == 27:                  # ESC stops a recording early
                state = "idle"
            elif ch == "q":                  # Q during a recording: stop and quit
                break

    cap.release()
    face_voice.close()
    speaker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
