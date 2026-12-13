"""Record reference clips (about 10 s of NATURAL talking per mood), check them, confirm the transcript."""
from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from . import audio, transcribe
from .profiles import MOODS
from .voices import VoiceStore

TOPICS = [
    "Tell me what you did today.", "Describe the last meal you cooked or ate.",
    "Tell me about something that annoyed you this week.", "What are you working on right now, and why?",
    "Describe the room you are sitting in.", "Tell me about a trip you want to take.",
]
FEEL = {"calm": "in a calm, even voice", "warm": "warmly, like talking to a friend", "tired": "tired, a bit slow and low",
        "serious": "seriously", "excited": "with real excitement", "funny": "playfully, like telling a joke"}


def list_mics() -> List[str]:
    import sounddevice as sd
    return ["%d: %s%s" % (i, d["name"], "  (default)" if i == sd.default.device[0] else "")
            for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def record_seconds(seconds: float, device: Optional[int]):
    import numpy as np
    import sounddevice as sd
    info = sd.query_devices(device if device is not None else sd.default.device[0], "input")
    sr = int(info["default_samplerate"])
    data = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    return np.asarray(data).reshape(-1), sr


def confirm_transcript(auto: str, ask=input) -> str:
    """The transcript must be word for word. Show the auto transcript; Enter accepts, or type the fixed text."""
    print("\nAuto transcript (must be word for word, including uhs):\n  > " + auto)
    fixed = ask("Press Enter if exact, or type the correct text: ").strip()
    return fixed or auto


def save_clip(voice: VoiceStore, mood: str, x, sr: int, text: str) -> Path:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "clip.wav"
        audio.write_wav(p, x, sr)
        return voice.add_clip(mood, p, text)


def record_flow(voice: VoiceStore, moods: List[str], prof: dict, device: Optional[int], seconds: float) -> None:
    if not sys.stdin.isatty():
        raise SystemExit("`record` needs a terminal. On a headless box use `ui` (browser mic) or `record --import DIR`.")
    mics = list_mics()
    if device is None:
        print("Microphones:\n  " + "\n  ".join(mics))
        pick = input("Mic number [Enter = default]: ").strip()
        device = int(pick) if pick.isdigit() else None
    for mood in moods:
        while True:
            topic = random.choice(TOPICS)
            print("\n=== %s ===\nTalk NATURALLY %s for about %d seconds. Do not read; 'uh's are fine.\nTopic: %s"
                  % (mood.upper(), FEEL.get(mood, ""), seconds, topic))
            input("Press Enter, then start talking... ")
            x, sr = record_seconds(seconds, device)
            rep = audio.analyze_clip(x, sr)
            print("Length %.1fs, peak %.1f dB, noise floor %.0f dB" % (rep["duration"], rep["peak_db"], rep["noise_floor_db"]))
            for w in rep["warnings"]:
                print("  WARNING: " + w)
            if rep["warnings"] and input("Record again? [Y/n] ").strip().lower() != "n":
                continue
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "c.wav"
                audio.write_wav(p, x, sr)
                auto, _ = transcribe.transcribe(p, prof)
            text = confirm_transcript(auto)
            dst = save_clip(voice, mood, x, sr, text)
            print("Saved " + str(dst))
            break
    print("\nBorrowing for missing moods:\n  " + "\n  ".join(voice.status()))
