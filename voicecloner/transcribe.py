"""faster-whisper wrapper. medium.en on cuda float16, small.en int8 on cpu (set by the profile)."""
from __future__ import annotations

import os
import sys
from typing import List, Tuple

_MODEL = {}


def _add_windows_dll_dirs() -> None:
    if sys.platform != "win32":
        return
    import importlib.util
    spec = importlib.util.find_spec("nvidia")
    if not spec or not spec.submodule_search_locations:
        return
    for base in spec.submodule_search_locations:
        for sub in os.listdir(base):
            d = os.path.join(base, sub, "bin")
            if os.path.isdir(d):
                os.add_dll_directory(d)


def get_model(prof: dict):
    key = tuple(prof["whisper"])
    if key not in _MODEL:
        _add_windows_dll_dirs()
        from faster_whisper import WhisperModel
        name, device, ctype = prof["whisper"]
        kw = {"cpu_threads": prof["threads"]} if device == "cpu" and "threads" in prof else {}
        _MODEL[key] = WhisperModel(name, device=device, compute_type=ctype, **kw)
    return _MODEL[key]


def transcribe(path, prof: dict, words: bool = False) -> Tuple[str, List[Tuple[str, float, float]]]:
    """Returns (text, [(word, start, end)]). Word times only when words=True."""
    model = get_model(prof)
    segs, _ = model.transcribe(str(path), language="en", beam_size=5, word_timestamps=words,
                               condition_on_previous_text=False)
    text, ws = [], []
    for s in segs:
        text.append(s.text.strip())
        if words and s.words:
            ws += [(w.word.strip(), float(w.start), float(w.end)) for w in s.words]
    return " ".join(text).strip(), ws
