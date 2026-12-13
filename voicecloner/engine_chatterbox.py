"""Optional Chatterbox engine, run as a subprocess in its own venv (never merged with the Qwen venv)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import soundfile as sf

from . import paths
from .profiles import CHATTERBOX_MOODS


class ChatterboxEngine:
    name = "chatterbox"

    def __init__(self, prof: Dict, mood: str):
        self.prof = prof
        self.mood = mood
        py = paths.venv_python("venv-chatterbox")
        if not py.exists():
            raise RuntimeError("Chatterbox venv missing. Run `python vc.py setup --engine chatterbox` (only if you want it).")
        self.py = py

    def generate(self, text: str, ref_wav: str, ref_text: str, seed: int, max_new_tokens: int) -> Tuple[np.ndarray, int]:
        exag, cfg = CHATTERBOX_MOODS.get(self.mood, CHATTERBOX_MOODS["calm"])
        work = paths.home() / "tmp"
        work.mkdir(exist_ok=True)
        out = work / ("cb_%d.wav" % seed)
        job = work / ("cb_%d.json" % seed)
        job.write_text(json.dumps({"text": text, "ref_wav": ref_wav, "seed": seed, "exaggeration": exag, "cfg": cfg,
                                   "out": str(out), "device": self.prof["device"]}))
        env = {"PYTHONPATH": str(paths.ROOT)}
        import os
        r = subprocess.run([str(self.py), "-m", "voicecloner.chatterbox_runner", str(job)],
                           env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if r.returncode != 0:
            raise RuntimeError("chatterbox failed: " + r.stderr[-500:])
        x, sr = sf.read(str(out), dtype="float32", always_2d=True)
        return x.mean(axis=1), sr
