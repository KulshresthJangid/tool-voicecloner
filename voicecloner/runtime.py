"""Start-of-command guards: consent, live memory re-check, politeness, peak memory."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from . import doctor, paths, profiles


def ensure_consent(confirmed_flag: bool = False) -> None:
    f = paths.consent_json()
    if f.exists():
        return
    if not confirmed_flag:
        if not sys.stdin.isatty():
            raise SystemExit("First run: confirm the reference voice is yours (or you have the speaker's permission) "
                             "by re-running with --i-confirm-voice-is-mine")
        print("Voice cloning rule: use ONLY your own voice, or a voice whose owner gave you permission.")
        if input("Is the reference voice yours / do you have permission? [yes/no] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("Not confirmed. Stopping.")
    f.write_text(json.dumps({"confirmed": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}))


def load_profile(override: Optional[str] = None, quiet: bool = False) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Load hardware.json (create if missing), re-check FREE memory now, return (name, settings, live_hw)."""
    hwf = paths.hardware_json()
    if hwf.exists():
        saved = json.loads(hwf.read_text())
    else:
        saved = doctor.run(save=True)
    live = doctor.snapshot()
    try:
        name, msgs = profiles.resolve_runtime(saved.get("profile", "unsupported"), override, live)
    except profiles.ProfileError as e:
        raise SystemExit("REFUSED: %s" % e)
    for m in msgs:
        print("[profile] " + m)
    prof = profiles.profile_settings(name, live)
    if not quiet:
        tag = "tested" if prof["tested"] else benchmark_label(name)
        print("[profile] %s -> %s on %s (%s)" % (name, prof["model"], prof["device"], tag))
    return name, prof, live


def benchmark_label(name: str) -> str:
    bf = paths.benchmark_json()
    if bf.exists():
        try:
            if json.loads(bf.read_text()).get(name, {}).get("passed"):
                return "benchmark passed on this machine"
        except ValueError:
            pass
    return "UNTESTED: no benchmark yet, run `voicecloner benchmark`"


def be_polite(prof: Dict[str, Any]) -> None:
    """CPU profile on a shared box: lowest CPU priority so other services keep running. VC_NICE=0 disables."""
    if prof["device"] == "cpu" and os.environ.get("VC_NICE", "1") != "0" and hasattr(os, "nice"):
        try:
            os.nice(19)
        except OSError:
            pass


def peak_memory_mb() -> Optional[float]:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1024 ** 2
    except Exception:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 ** 2 if sys.platform == "darwin" else r / 1024.0
    except Exception:
        pass
    try:  # Windows
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 1024 ** 2
    except Exception:
        pass
    return None
