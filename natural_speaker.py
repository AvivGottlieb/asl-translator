"""
Natural human voices for the translator (ElevenLabs), with real emotion:
an angry woman really shouts, a sad voice sounds sad - not a robot with effects.

Same job as voice_speaker.Speaker (and a drop-in replacement for it):
  * the voice matches the face: teen / adult / elderly, man / woman
  * the tone matches the face's mood (happy / sad / angry / worried)
  * every clip is saved in audio_cache/, so a word costs credits only once
  * no key, no internet or no credits left -> the old Windows voice is used

You need a free ElevenLabs API key (https://elevenlabs.io -> profile ->
API keys). Put it in an environment variable, once, in PowerShell:
    setx ELEVENLABS_API_KEY "your-key"
then close and reopen VS Code / the terminal.
"""
import hashlib, json, os, re, time, urllib.error, urllib.request
import numpy as np

from voice_speaker import (Speaker, DEFAULT_VOICE, LEAD_SILENCE, LETTER_SOUNDS,
                           MOOD_TONES)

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


class NaturalSpeaker(Speaker):
    def __init__(self):
        super().__init__()            # the Windows voice stays as a backup
        self.key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        self.online = bool(self.key) and self.enabled
        self.voice_ids = None         # chosen on the first word (background)
        self.model = None
        self.offline_until = 0.0      # no internet: try again after a while
        os.makedirs(CACHE_DIR, exist_ok=True)
        if not self.enabled:
            return
        if self.online:
            print("Natural voices: ElevenLabs (clips are saved in audio_cache/).")
        else:
            print("Natural voices are OFF: no ELEVENLABS_API_KEY - using the Windows "
                  "voice. See natural_speaker.py for how to add the key.")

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
        if is_letter:
            text = LETTER_SOUNDS.get(text[0], text[0])
        else:
            text += MOOD_TONES[mood][-1]
        return super()._clip(voice, text, mood)

    def _natural(self, voice, text, mood, is_letter):
        if self.voice_ids is None:
            self.voice_ids = self._choose_voices()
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

    def _choose_voices(self):
        """Picks 6 different voices from the account by gender + age labels."""
        req = urllib.request.Request(API + "/v2/voices?page_size=100",
                                     headers={"xi-api-key": self.key})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                voices = json.load(r).get("voices", [])
        except urllib.error.HTTPError as e:
            _raise_for(e)
        norm = lambda s: str(s or "").lower().replace(" ", "_").replace("-", "_")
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
