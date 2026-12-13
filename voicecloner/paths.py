"""Where things live. Everything the tool writes goes under home() (git-ignored data/)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def home() -> Path:
    """Data folder. Override with VOICECLONER_HOME (e.g. a big HDD)."""
    p = Path(os.environ.get("VOICECLONER_HOME") or (ROOT / "data")).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def venv_dir(name: str = "venv") -> Path:
    return home() / name


def venv_python(name: str = "venv") -> Path:
    v = venv_dir(name)
    return v / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def inside_venv(name: str = "venv") -> bool:
    return Path(sys.prefix).resolve() == venv_dir(name).resolve()


def hardware_json() -> Path:
    return home() / "hardware.json"


def consent_json() -> Path:
    return home() / "consent.json"


def benchmark_json() -> Path:
    return home() / "benchmark.json"


def voices_dir() -> Path:
    d = home() / "voices"
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir() -> Path:
    d = home() / "out"
    d.mkdir(parents=True, exist_ok=True)
    return d


def hf_home() -> Path:
    """Hugging Face cache. Reuse the user's existing cache if the model is already there."""
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"])
    default = Path.home() / ".cache" / "huggingface"
    if any((default / "hub").glob("models--Qwen--Qwen3-TTS*")):
        return default
    return home() / "hf_cache"
