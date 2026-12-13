"""Audio helpers: ffmpeg processing, clip checks, pause capping, levelling. Needs numpy + soundfile."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf

AI_TAG = "AI voice"
CHAIN = "highpass=f=70,acompressor=threshold=-22dB:ratio=2"


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ffmpeg not found. Run `python vc.py setup` (installs a bundled copy).") from e


def _ff(args: List[str]) -> None:
    r = subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error"] + args,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr.strip()[-400:])


def to_wav(src, dst, sr: int = 24000) -> None:
    """Convert any audio file (mp3, m4a, webm...) to mono 16-bit WAV."""
    _ff(["-i", str(src), "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)])


def read_wav(path) -> Tuple[np.ndarray, int]:
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def write_wav(path, x: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def tag_ai_voice(src, dst, extra_filters: str = "") -> None:
    """Rewrite as 48 kHz mono 16-bit WAV with 'AI voice' in the file metadata."""
    args = ["-i", str(src)]
    if extra_filters:
        args += ["-af", extra_filters]
    args += ["-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", "-metadata", "comment=" + AI_TAG,
             "-metadata", "title=" + AI_TAG, str(dst)]
    _ff(args)


def process_take(raw_wav, out_wav, silence_cap: float = 0.16) -> None:
    """ffmpeg chain -> 48 kHz mono -> trim ends -> cap pauses -> tag as AI voice."""
    tmp = Path(str(out_wav) + ".tmp.wav")
    _ff(["-i", str(raw_wav), "-af", CHAIN, "-ar", "48000", "-ac", "1", str(tmp)])
    x, sr = read_wav(tmp)
    x = trim_and_cap(x, sr, silence_cap)
    write_wav(tmp, x, sr)
    tag_ai_voice(tmp, out_wav)
    tmp.unlink(missing_ok=True)


def frame_rms(x: np.ndarray, sr: int, ms: int = 10) -> np.ndarray:
    n = max(1, int(sr * ms / 1000))
    k = len(x) // n
    if k == 0:
        return np.array([float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0])
    f = x[: k * n].reshape(k, n)
    return np.sqrt((f ** 2).mean(axis=1))


def silence_threshold(rms: np.ndarray) -> float:
    return max(0.008, 0.06 * float(np.percentile(rms, 95)))


def trim_and_cap(x: np.ndarray, sr: int, cap: float = 0.16, pad_ms: int = 20) -> np.ndarray:
    """Trim leading/trailing silence and cap every internal pause at `cap` seconds."""
    ms = 10
    n = int(sr * ms / 1000)
    rms = frame_rms(x, sr, ms)
    quiet = rms < silence_threshold(rms)
    if quiet.all():
        return x
    loud_idx = np.where(~quiet)[0]
    a, b = loud_idx[0], loud_idx[-1]
    pad = pad_ms // ms
    a, b = max(0, a - pad), min(len(rms) - 1, b + pad)
    cap_frames = max(1, int(round(cap * 1000 / ms)))
    keep: List[Tuple[int, int]] = []
    i = a
    while i <= b:
        j = i
        if quiet[i]:
            while j <= b and quiet[j]:
                j += 1
            keep.append((i, min(j, i + cap_frames)))
        else:
            while j <= b and not quiet[j]:
                j += 1
            keep.append((i, j))
        i = j
    parts = [x[s * n: e * n] for s, e in keep]
    return np.concatenate(parts) if parts else x


def peak_db(x: np.ndarray) -> float:
    p = float(np.max(np.abs(x))) if len(x) else 0.0
    return -120.0 if p <= 1e-9 else 20 * np.log10(p)


def analyze_clip(x: np.ndarray, sr: int) -> Dict:
    """Quality check for a reference clip. Returns metrics + human warnings."""
    dur = len(x) / sr
    pk = peak_db(x)
    rms = frame_rms(x, sr)
    floor = 20 * np.log10(max(float(np.percentile(rms, 10)), 1e-6))
    warns: List[str] = []
    if dur < 6:
        warns.append("TOO SHORT (%.1f s): aim for about 10 s of natural talking" % dur)
    if pk < -18:
        warns.append("TOO QUIET (peak %.1f dB, want above -18 dB): move closer or raise mic gain" % pk)
    if pk > -0.5:
        warns.append("CLIPPING (peak %.1f dB): lower the mic gain and record again" % pk)
    if floor > -45:
        warns.append("NOISY (background around %.0f dB): record somewhere quieter" % floor)
    return {"duration": round(dur, 2), "peak_db": round(pk, 1), "noise_floor_db": round(float(floor), 1), "warnings": warns}


def level_voice(x: np.ndarray, target_rms_db: float = -20.0, peak_limit_db: float = -1.0) -> np.ndarray:
    """Even out the voice: gain so the speech RMS hits the target, never past the peak limit."""
    rms = frame_rms(x, 48000)
    speech = rms[rms > silence_threshold(rms)]
    if len(speech) == 0:
        return x
    cur = 20 * np.log10(float(np.sqrt(np.mean(speech ** 2))) + 1e-9)
    y = x * (10 ** ((target_rms_db - cur) / 20))
    pk = peak_db(y)
    if pk > peak_limit_db:
        y = y * (10 ** ((peak_limit_db - pk) / 20))
    return y


def finalize(x: np.ndarray, sr: int, out_wav, lufs: float = None) -> None:
    """Level, optionally loudness-normalise to `lufs`, tag as AI voice, write 48 kHz mono WAV."""
    tmp = Path(str(out_wav) + ".tmp.wav")
    write_wav(tmp, level_voice(x), sr)
    flt = "loudnorm=I=%g:TP=-1.0:LRA=11" % lufs if lufs is not None else ""
    tag_ai_voice(tmp, out_wav, flt)
    tmp.unlink(missing_ok=True)


def join(parts: List[np.ndarray], sr: int, fade_ms: int = 8) -> np.ndarray:
    """Concatenate with a tiny crossfade: no gaps."""
    if not parts:
        return np.zeros(0, dtype="float32")
    out = parts[0]
    f = int(sr * fade_ms / 1000)
    for p in parts[1:]:
        k = min(f, len(out), len(p))
        if k > 0:
            ramp = np.linspace(0, 1, k, dtype="float32")
            out = np.concatenate([out[:-k], out[-k:] * (1 - ramp) + p[:k] * ramp, p[k:]])
        else:
            out = np.concatenate([out, p])
    return out
