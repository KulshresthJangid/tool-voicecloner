"""Hardware profiles and the logic that picks one. Standard library only, no I/O.

Only `gpu-full` has been tested (RTX 3060 12 GB). Every other threshold is an ESTIMATE until
`voicecloner benchmark` has passed on that machine.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

GPU_FULL_MIN_FREE_VRAM_GB = 6.0
GPU_SMALL_MIN_FREE_VRAM_GB = 2.6  # measured on a GTX 1050: peak 2.46 GB for x-vector generation
CPU_MIN_FREE_RAM_GB = 6.0
CPU_MIN_FREE_DISK_GB = 8.0
GPU_MIN_FREE_DISK_GB = 15.0  # CUDA torch + model + whisper

MODEL_17B = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
MODEL_06B = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

PROFILES: Dict[str, Dict[str, Any]] = {
    "gpu-full": dict(
        model=MODEL_17B, device="cuda", dtype="bfloat16", attn="sdpa", download_gb=4.3,
        whisper=("medium.en", "cuda", "float16"), torch_index="cu124", tested=True,
    ),
    "gpu-small": dict(
        model=MODEL_06B, device="cuda", dtype="bfloat16", attn="sdpa", download_gb=2.5,
        whisper=("small.en", "cpu", "int8"), torch_index="cu124", tested=False,  # VRAM is for the TTS model
    ),
    "cpu": dict(
        model=MODEL_06B, device="cpu", dtype="float32", attn="sdpa", download_gb=2.5,
        whisper=("small.en", "cpu", "int8"), torch_index="cpu", tested=False,
    ),
}

ORDER = ["gpu-full", "gpu-small", "cpu"]

# Chatterbox (optional engine): exaggeration / cfg_weight per mood.
CHATTERBOX_MOODS = {
    "calm": (0.35, 0.5), "warm": (0.5, 0.45), "excited": (0.8, 0.3),
    "serious": (0.55, 0.35), "tired": (0.4, 0.4), "funny": (0.65, 0.35),
}

MOODS = ["calm", "warm", "tired", "serious", "excited", "funny"]
# Qwen takes no emotion instruction: a missing mood borrows another mood's clip.
MOOD_BORROW = {"serious": "calm", "excited": "warm", "funny": "warm"}


class ProfileError(RuntimeError):
    pass


def _nvidia(hw: dict) -> Optional[dict]:
    g = hw.get("gpu")
    return g if g and g.get("vendor") == "nvidia" and g.get("usable", True) else None


def problems(profile: str, hw: dict) -> List[str]:
    """Why `profile` cannot run on `hw`. Empty list means it can."""
    out: List[str] = []
    ram = (hw.get("ram") or {}).get("available_gb", 0)
    disk = (hw.get("disk") or {}).get("free_gb", 0)
    g = _nvidia(hw)
    if profile in ("gpu-full", "gpu-small"):
        if g is None:
            other = hw.get("gpu")
            out.append("no usable NVIDIA GPU" + (" (found %s %s: not supported)" % (other.get("vendor"), other.get("name")) if other else ""))
        else:
            free = g.get("vram_free_mb", 0) / 1024.0
            need = GPU_FULL_MIN_FREE_VRAM_GB if profile == "gpu-full" else GPU_SMALL_MIN_FREE_VRAM_GB
            if free < need:
                out.append("free VRAM %.1f GB < %.1f GB needed" % (free, need))
            if profile == "gpu-full" and not g.get("bf16"):
                out.append("GPU has no bfloat16 support (needs compute capability 8.0+)")
        if disk < GPU_MIN_FREE_DISK_GB:
            out.append("free disk %.1f GB < %.0f GB needed" % (disk, GPU_MIN_FREE_DISK_GB))
    elif profile == "cpu":
        if ram < CPU_MIN_FREE_RAM_GB:
            out.append("available RAM %.1f GB < %.0f GB needed" % (ram, CPU_MIN_FREE_RAM_GB))
        if disk < CPU_MIN_FREE_DISK_GB:
            out.append("free disk %.1f GB < %.0f GB needed" % (disk, CPU_MIN_FREE_DISK_GB))
    else:
        out.append("unknown profile %r" % profile)
    return out


def choose_profile(hw: dict) -> Tuple[str, List[str]]:
    """Pick the best profile that fits. Returns (name, human-readable reasons)."""
    reasons: List[str] = []
    for name in ORDER:
        p = problems(name, hw)
        if not p:
            reasons.append("%s fits: %s" % (name, _fit_note(name, hw)))
            if name == "cpu" and hw.get("gpu"):
                reasons.append("CPU is chosen because the GPU is unusable here; pass --profile to override")
            return name, reasons
        reasons.append("%s dropped: %s" % (name, "; ".join(p)))
    reasons.append("unsupported: not enough memory or disk for any profile")
    return "unsupported", reasons


def _fit_note(name: str, hw: dict) -> str:
    g = _nvidia(hw)
    if name.startswith("gpu") and g:
        return "%.1f GB VRAM free" % (g["vram_free_mb"] / 1024.0)
    return "%.1f GB RAM available, %.1f GB disk free" % (hw["ram"]["available_gb"], hw["disk"]["free_gb"])


def profile_settings(name: str, hw: dict) -> Dict[str, Any]:
    """Concrete settings for a profile on this machine."""
    if name not in PROFILES:
        raise ProfileError("no settings for profile %r" % name)
    s = dict(PROFILES[name])
    s["name"] = name
    g = _nvidia(hw)
    # Measured on a GTX 1050 (no native bf16): float16 gives NaN probabilities, bfloat16 works (emulated).
    if name == "cpu":
        cores = (hw.get("cpu") or {}).get("physical_cores") or 2
        s["threads"] = max(1, cores - 1)
    return s


def resolve_runtime(saved_profile: str, override: Optional[str], live_hw: dict) -> Tuple[str, List[str]]:
    """Re-check live memory at command start. Never run out of memory, never fall back to CPU silently.

    - `override` (--profile) is honoured, or refused with the reason. No fallback.
    - gpu-full that no longer fits drops to gpu-small, with a message.
    - Anything else that no longer fits is refused; the user must pass --profile explicitly.
    """
    msgs: List[str] = []
    if override:
        p = problems(override, live_hw)
        if p:
            raise ProfileError("--profile %s cannot run now: %s" % (override, "; ".join(p)))
        return override, ["profile forced to %s by --profile" % override]
    if saved_profile == "unsupported":
        raise ProfileError("this machine is unsupported: " + "; ".join(choose_profile(live_hw)[1]))
    p = problems(saved_profile, live_hw)
    if not p:
        return saved_profile, msgs
    if saved_profile == "gpu-full" and not problems("gpu-small", live_hw):
        msgs.append("DROPPED gpu-full -> gpu-small (0.6B): %s" % "; ".join(p))
        return "gpu-small", msgs
    raise ProfileError(
        "profile %s no longer fits right now: %s. Nothing was stopped or changed. "
        "Free the memory yourself, or choose explicitly with --profile (e.g. --profile cpu)."
        % (saved_profile, "; ".join(p))
    )
