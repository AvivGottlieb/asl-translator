# asl-translator
Translating ASL to English with a camera.

The program recognises American Sign Language (ASL) through the webcam and writes it as English text: letters, words, a question mark when you raise your eyebrows, and delete with a wink.
It also estimates the signer's age and gender from their face and **reads the text out loud live** in a matching voice (teen / adult / elderly, man / woman).
The tone of voice follows the facial expression: happy, sad, angry or worried (`MOOD_VOICE` in `amMergedH.py`).
A Hanukkah Hackathon project.

## Setup (once)
You need **Python 3.12** (mediapipe does not support 3.13 / 3.14 yet).

```
py -3.12 -m pip install -r requirements.txt
```

On the first run the program downloads the hand, face and body models by itself (about 17 MB).

## Running
```
py -3.12 amMergedH.py
```
Or in VS Code: open `amMergedH.py`, check that the bottom-right corner says **Python 3.12**, and press ▶.

At the start screen choose a mode:
- **1 - Presenting** – translate: sign, and the text is written.
- **2 - Training** – teach the program letters, words and moving signs (shows technical info).

## How to sign
| What you do | What happens |
|---|---|
| Mouth **open** + hand | spell **letters** |
| Mouth **closed** + one / two hands | **words** |
| Close your mouth after spelling | a space |
| Raise your eyebrows | `?` |
| Wink one eye | delete the last character |
| SPACE, moving sign, SPACE | read a moving sign |

## Keys
| Key | Action |
|---|---|
| `E` / click the text box | edit the text (ENTER / ESC when done) |
| `C` | clear all the text |
| `R` | teach a **letter** (letter key → number of samples) |
| `W` / **+ Word** button | teach a **word** (name → one / two hands → number of samples). Typing a word that already exists adds samples to it |
| click a sign in the **library** (Training) | **Add more** samples, **Redo** it from zero, or **Delete** it (scroll the library with the mouse wheel) |
| `D` | teach a **moving sign** |
| `T` | learn words from videos in `asl_word_videos/<WORD>/` |
| `N` | calibrate your relaxed face (for mood detection) |
| `V` / **Voice** button | change the voice by hand (it is chosen from the face's age + gender) |
| `S` / **Sound** button | sound on / off |
| `F` / `F11` | full screen |
| `M` | back to the menu |
| `Q` | quit |

## Where the data is
Only **vectors** (numbers) are saved – no pictures, no videos:

| Folder | Contents |
|---|---|
| `asl_database/` | letters |
| `asl_one_hand_word_database/` | one-hand words |
| `asl_word_database/` | two-hand words |
| `asl_dynamic_database/` | moving signs |

A deleted (or redone) letter / word is not erased: its folder is moved to `asl_deleted/` (not uploaded). To undo, move it back and rename it.

Every word you record is uploaded to GitHub automatically, and a deleted word is removed from GitHub (`AUTO_PUSH = True` in `amMergedH.py`). Letters are not – commit them yourself.

## Files
| File | What it is |
|---|---|
| `amMergedH.py` | **the main program** |
| `asl_ui.py` | the screen design (menu, cards, text box) |
| `hand_asl_learner_VectorVer.py` | older version: letters + age/gender detection + voice |
| `face_age_gender.py` | age and gender from the face (to choose a voice) |
| `voice_speaker.py` | says the letters in a voice that matches the age and gender |
| `main.py` | early version of letter training |

## Common problems
- **`No module named 'mediapipe'`** – VS Code is using a different Python. Select Python 3.12, or run with `py -3.12`.
- **The program closes right away / no picture** – another app is using the camera (Teams, Discord, a browser tab). Close it and try again.
