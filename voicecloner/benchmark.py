"""`voicecloner benchmark`: one fixed sentence; records seconds, audio seconds, peak memory."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

from . import audio, paths, runtime, scoring, transcribe
from .engine_qwen import QwenEngine

SENTENCE = ("Testing the voice cloner on this machine. The quick brown fox jumps over the lazy dog, "
            "and then it goes home for the night.")


def run(prof: Dict, ref_wav: str, ref_text: str, profile_name: str) -> Dict:
    eng = QwenEngine(prof)
    t0 = time.time()
    eng.load()
    load_s = time.time() - t0
    n = scoring.max_new_tokens(len(SENTENCE.split()))
    t1 = time.time()
    x, sr = eng.generate(SENTENCE, ref_wav, ref_text, 7, n)
    gen_s = time.time() - t1
    audio_s = len(x) / sr
    peak = runtime.peak_memory_mb()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "b.wav"
        audio.write_wav(p, x, sr)
        heard, _ = transcribe.transcribe(p, prof)
    sc = scoring.score(SENTENCE, heard)
    res = {
        "profile": profile_name, "model": prof["model"], "device": prof["device"], "dtype": prof["dtype"],
        "load_seconds": round(load_s, 1), "generation_seconds": round(gen_s, 1), "audio_seconds": round(audio_s, 2),
        "realtime_factor": round(gen_s / max(audio_s, 0.01), 2),
        "peak_memory_mb": round(peak) if peak else None, "transcript_score": round(sc, 3), "heard": heard,
        "passed": bool(audio_s > 1.5 and sc >= 0.85), "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    f = paths.benchmark_json()
    allb = json.loads(f.read_text()) if f.exists() else {}
    allb[profile_name] = res
    f.write_text(json.dumps(allb, indent=2))
    return res


def show(res: Dict) -> str:
    return ("Benchmark %(profile)s: model load %(load_seconds)ss, generated %(audio_seconds)ss of audio in "
            "%(generation_seconds)ss (%(realtime_factor)sx real time), peak memory %(peak_memory_mb)s MB, "
            "transcript score %(transcript_score)s -> %(passed)s" % res)
