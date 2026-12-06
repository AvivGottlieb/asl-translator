"""
Speaks recognised letters in a voice that matches the person (face_age_gender).

Uses the voices that come with Windows (David = male, Zira = female), so it
works offline and needs nothing extra installed except sounddevice.
Windows can only change a voice's pitch a little, so the sound is made here:
  1. Windows "says" the letter into a short sound clip (in memory, cached).
  2. Python raises the pitch (younger) or lowers it (older) by stretching the
     clip, and the speaking speed is corrected so it isn't a chipmunk.
  3. The clip is played in a background thread - the camera never waits.
"""
import math, os, queue, subprocess, tempfile, threading, wave
import numpy as np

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
