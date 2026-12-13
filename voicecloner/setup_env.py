"""`setup`: create the venv for the detected profile and fetch the model. Python 3.8+ stdlib only.

Installs nothing system-wide. Uses `uv` to fetch its own Python 3.12 (no root needed).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from . import paths

TORCH = ["torch==2.6.0", "torchaudio==2.6.0"]
COMMON = ["qwen-tts==0.1.1", "transformers==4.57.3", "soundfile", "numpy", "faster-whisper==1.2.1", "av>=14,<16",
          "gradio>=4.44", "fastapi", "uvicorn", "python-multipart", "sounddevice", "imageio-ffmpeg"]
WIN_GPU_EXTRA = ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"]


def _env() -> Dict[str, str]:
    h = paths.home()
    e = dict(os.environ)
    e["UV_CACHE_DIR"] = str(h / "uv-cache")
    e["UV_PYTHON_INSTALL_DIR"] = str(h / "uv-python")
    e["HF_HOME"] = str(paths.hf_home())
    e["PIP_CACHE_DIR"] = str(h / "pip-cache")
    e["TMPDIR"] = str(h / "tmp")
    (h / "tmp").mkdir(exist_ok=True)
    return e


def _run(cmd: List[str], env: Dict[str, str]) -> None:
    print("$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit("Command failed (exit %d): %s" % (r.returncode, " ".join(cmd)))


def ensure_uv(env: Dict[str, str]) -> str:
    uv = shutil.which("uv")
    if uv:
        return uv
    boot = paths.home() / "bootstrap"
    py = boot / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not py.exists():
        _run([sys.executable, "-m", "venv", str(boot)], env)
    uvbin = boot / ("Scripts/uv.exe" if sys.platform == "win32" else "bin/uv")
    if not uvbin.exists():
        _run([str(py), "-m", "pip", "install", "--quiet", "uv"], env)
    return str(uvbin)


def setup(profile_name: str, prof: Dict, engine: str = "qwen", assume_yes: bool = False, hw: Dict = None) -> None:
    env = _env()
    disk = (hw or {}).get("disk", {})
    print("Profile      : %s  (%s on %s)" % (profile_name, prof["model"], prof["device"]))
    print("Install into : %s" % paths.home())
    if disk.get("rotational"):
        print("Note         : that disk is an HDD. Installing works, the first model load is just slow.")
    if engine == "chatterbox":
        print("Chatterbox   : separate Python 3.11 venv, torch 2.6.0, chatterbox-tts 0.1.7 (UNTESTED, model downloads on first use)")
    else:
        print("Download     : about %.1f GB of model weights (%s), plus ~2-4 GB of Python packages" % (prof["download_gb"], prof["model"]))
    if not assume_yes:
        if not sys.stdin.isatty() or input("Go ahead and download? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Stopped. Re-run with --yes to approve the download.")
    uv = ensure_uv(env)
    index = "https://download.pytorch.org/whl/" + prof["torch_index"].replace("cu124", "cu124")
    if engine == "chatterbox":
        v = paths.venv_dir("venv-chatterbox")
        _run([uv, "venv", "--python", "3.11", str(v)], env)
        py = str(paths.venv_python("venv-chatterbox"))
        _run([uv, "pip", "install", "--python", py, "torch==2.6.0", "torchaudio==2.6.0", "--index-url", index], env)
        _run([uv, "pip", "install", "--python", py, "chatterbox-tts==0.1.7", "transformers==5.2.0", "setuptools<81", "soundfile"], env)
        print("Chatterbox venv ready.")
        return
    v = paths.venv_dir("venv")
    _run([uv, "venv", "--python", "3.12", str(v)], env)
    py = str(paths.venv_python("venv"))
    _run([uv, "pip", "install", "--python", py] + TORCH + ["--index-url", index], env)
    pkgs = COMMON + (WIN_GPU_EXTRA if (prof["device"] == "cuda" and sys.platform == "win32") else [])
    _run([uv, "pip", "install", "--python", py] + pkgs, env)
    code = ("from huggingface_hub import snapshot_download as s; "
            "print(s(%r)); from faster_whisper.utils import download_model as d; print(d(%r))" % (prof["model"], prof["whisper"][0]))
    _run([py, "-c", code], env)
    print("\nSetup complete. Next: python vc.py record   (or: python vc.py ui)")
