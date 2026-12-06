"""
The translator with NATURAL voices - exactly the same program as amMergedH.py
(same screen, signs, face, moods), the only change is how it sounds:
real human voices from ElevenLabs, with real emotion (angry = shouting).

Needs ELEVENLABS_API_KEY - see natural_speaker.py. Without it (or without
internet / credits) it falls back to the Windows voice of amMergedH.py.

Run:  py -3.12 amNatural.py
"""
import os, runpy

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import voice_speaker
import natural_speaker
voice_speaker.Speaker = natural_speaker.NaturalSpeaker   # swap only the voice
runpy.run_path("amMergedH.py", run_name="__main__")
