"""Hardware check. Standard library only, so it runs on a bare machine (Python 3.8+).

Detects, never crashes: no NVIDIA GPU, AMD, Apple Silicon, missing tools all become report lines.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import paths, profiles

GB = 1024.0 ** 3


def _run(cmd: List[str], timeout: int = 20) -> Optional[str]:
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _ps(script: str) -> Optional[str]:
    return _run(["powershell", "-NoProfile", "-Command", script], timeout=30)


def _read(path: str) -> str:
    try:
        with open(path, "r", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


# ---------- CPU / RAM ----------

def cpu_info() -> Dict[str, Any]:
    threads = os.cpu_count() or 1
    model, cores, avx2 = platform.processor() or "unknown", None, None
    if sys.platform.startswith("linux"):
        txt = _read("/proc/cpuinfo")
        m = re.search(r"model name\s*:\s*(.+)", txt)
        model = m.group(1).strip() if m else model
        pairs = set(re.findall(r"physical id\s*:\s*(\d+)\s*\n(?:.*\n)*?core id\s*:\s*(\d+)", txt))
        cores = len(pairs) or None
        avx2 = bool(re.search(r"\bavx2\b", txt))
    elif sys.platform == "darwin":
        model = (_run(["sysctl", "-n", "machdep.cpu.brand_string"]) or model).strip()
        c = _run(["sysctl", "-n", "hw.physicalcpu"])
        cores = int(c) if c and c.strip().isdigit() else None
    elif sys.platform == "win32":
        out = _ps("Get-CimInstance Win32_Processor | ForEach-Object { $_.Name + '|' + $_.NumberOfCores }")
        if out:
            names, total = [], 0
            for line in out.strip().splitlines():
                if "|" in line:
                    n, c = line.rsplit("|", 1)
                    names.append(n.strip())
                    total += int(c) if c.strip().isdigit() else 0
            model = names[0] if names else model
            cores = total or None
    if not cores:
        cores = max(1, threads // 2)
    return {"model": model, "physical_cores": cores, "threads": threads, "avx2": avx2}


def ram_info() -> Dict[str, float]:
    total = avail = 0.0
    if sys.platform.startswith("linux"):
        mi = _read("/proc/meminfo")
        t = re.search(r"MemTotal:\s+(\d+) kB", mi)
        a = re.search(r"MemAvailable:\s+(\d+) kB", mi)
        total = int(t.group(1)) * 1024 / GB if t else 0.0
        avail = int(a.group(1)) * 1024 / GB if a else 0.0
    elif sys.platform == "darwin":
        t = _run(["sysctl", "-n", "hw.memsize"])
        total = int(t) / GB if t and t.strip().isdigit() else 0.0
        vm = _run(["vm_stat"]) or ""
        ps = re.search(r"page size of (\d+) bytes", vm)
        page = int(ps.group(1)) if ps else 4096
        pages = 0
        for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
            m = re.search(key + r":\s+(\d+)", vm)
            pages += int(m.group(1)) if m else 0
        avail = pages * page / GB
    elif sys.platform == "win32":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            total, avail = ms.ullTotalPhys / GB, ms.ullAvailPhys / GB
    swap_used = 0.0
    if sys.platform.startswith("linux"):
        mi = _read("/proc/meminfo")
        st = re.search(r"SwapTotal:\s+(\d+) kB", mi)
        sf = re.search(r"SwapFree:\s+(\d+) kB", mi)
        if st and sf:
            swap_used = (int(st.group(1)) - int(sf.group(1))) * 1024 / GB
    return {"total_gb": round(total, 2), "available_gb": round(avail, 2), "swap_used_gb": round(swap_used, 2)}


# ---------- disk ----------

def _is_rotational(path: Path) -> Optional[bool]:
    """True for HDD, False for SSD/NVMe, None if unknown (Linux only)."""
    if not sys.platform.startswith("linux"):
        return None
    src = (_run(["findmnt", "-n", "-o", "SOURCE", "--target", str(path)]) or "").strip()
    if not src:
        return None
    out = _run(["lsblk", "-s", "-n", "-o", "ROTA", src])
    flags = [x.strip() for x in (out or "").split() if x.strip() in ("0", "1")]
    if not flags:
        return None
    return "1" in flags


def disk_info(target: Path) -> Dict[str, Any]:
    p = Path(target)
    while not p.exists() and p != p.parent:
        p = p.parent
    u = shutil.disk_usage(str(p))
    return {"path": str(target), "free_gb": round(u.free / GB, 2), "total_gb": round(u.total / GB, 2),
            "rotational": _is_rotational(p)}


# ---------- GPU ----------

def _nvidia_gpus() -> List[Dict[str, Any]]:
    fields = "name,memory.total,memory.free,memory.used,driver_version,compute_cap"
    out = _run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"])
    has_cc = True
    if out is None:  # older drivers have no compute_cap
        has_cc = False
        out = _run(["nvidia-smi", "--query-gpu=" + fields.replace(",compute_cap", ""), "--format=csv,noheader,nounits"])
    gpus = []
    for line in (out or "").strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        cc = None
        if has_cc and len(parts) >= 6:
            try:
                cc = float(parts[5])
            except ValueError:
                cc = None
        gpus.append({"vendor": "nvidia", "usable": True, "name": parts[0], "vram_total_mb": int(float(parts[1])),
                     "vram_free_mb": int(float(parts[2])), "vram_used_mb": int(float(parts[3])),
                     "driver": parts[4], "compute_cap": cc, "bf16": bool(cc and cc >= 8.0)})
    return gpus


def _other_gpus() -> List[Dict[str, Any]]:
    names: List[str] = []
    if sys.platform.startswith("linux"):
        for line in (_run(["lspci"]) or "").splitlines():
            if re.search(r"VGA|3D controller|Display controller", line):
                names.append(line.split(": ", 1)[-1].strip())
    elif sys.platform == "win32":
        out = _ps("Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }")
        names = [x.strip() for x in (out or "").splitlines() if x.strip()]
    elif sys.platform == "darwin":
        if platform.machine() == "arm64":
            names.append("Apple Silicon GPU (Metal/MPS)")
        else:
            names += re.findall(r"Chipset Model:\s*(.+)", _run(["system_profiler", "SPDisplaysDataType"]) or "")
    res = []
    for n in names:
        low = n.lower()
        vendor = "amd" if ("amd" in low or "radeon" in low or "ati " in low) else "apple" if "apple" in low else \
            "intel" if "intel" in low else "nvidia" if "nvidia" in low else "unknown"
        res.append({"vendor": vendor, "usable": False, "name": n})
    return res


def gpu_processes() -> List[str]:
    out = _run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    return [l.strip() for l in (out or "").splitlines() if l.strip()]


# ---------- misc ----------

def python_versions() -> List[str]:
    found = []
    for minor in range(8, 15):
        exe = shutil.which("python3.%d" % minor)
        if exe:
            found.append("3.%d (%s)" % (minor, exe))
    cur = "%d.%d.%d" % sys.version_info[:3]
    found.append("running: " + cur)
    if shutil.which("uv"):
        found.append("uv present (can fetch Python 3.12 without root)")
    return found


def ffmpeg_path() -> Optional[str]:
    return shutil.which("ffmpeg")


def microphones() -> List[str]:
    if sys.platform.startswith("linux"):
        out = _run(["arecord", "-l"])
        return [l.strip() for l in (out or "").splitlines() if l.startswith("card")]
    if sys.platform == "darwin":
        out = _run(["system_profiler", "SPAudioDataType"]) or ""
        return re.findall(r"^\s{8}\s*(\S.*?):\s*$", out, flags=re.M)
    if sys.platform == "win32":
        out = _ps("Get-CimInstance Win32_SoundDevice | ForEach-Object { $_.Name }")
        return [x.strip() for x in (out or "").splitlines() if x.strip()]
    return []


def heavy_processes(n: int = 5) -> List[str]:
    rows = []
    if os.name == "posix":
        for line in (_run(["ps", "-axo", "rss=,comm="]) or "").splitlines():
            m = re.match(r"\s*(\d+)\s+(.+)", line)
            if m:
                rows.append((int(m.group(1)) / 1024.0, os.path.basename(m.group(2).strip())))
    elif sys.platform == "win32":
        out = _ps("Get-Process | Sort-Object WS -Descending | Select-Object -First 8 | ForEach-Object { [string][int]($_.WS/1MB) + '|' + $_.Name }")
        for line in (out or "").splitlines():
            if "|" in line:
                a, b = line.strip().split("|", 1)
                if a.isdigit():
                    rows.append((float(a), b))
    rows.sort(reverse=True)
    return ["%s  %.0f MB" % (name, mb) for mb, name in rows[:n]]


def snapshot(target: Optional[Path] = None) -> Dict[str, Any]:
    """Full hardware snapshot. `target` is the folder the tool installs/writes into (disk is checked there)."""
    target = Path(target) if target else paths.home()
    nv = _nvidia_gpus()
    others = _other_gpus()
    gpu = None
    if nv:
        gpu = max(nv, key=lambda g: g["vram_free_mb"])
    elif others:
        gpu = others[0]
    return {
        "collected": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
               "version": platform.platform()},
        "cpu": cpu_info(), "ram": ram_info(), "disk": disk_info(target),
        "gpu": gpu, "all_gpus": nv + others, "gpu_processes": gpu_processes(),
        "python": python_versions(), "ffmpeg": ffmpeg_path(), "mics": microphones(),
        "heavy_processes": heavy_processes(),
    }


def report(hw: Dict[str, Any], profile: str, reasons: List[str]) -> str:
    L: List[str] = []
    cpu, ram, disk, g = hw["cpu"], hw["ram"], hw["disk"], hw["gpu"]
    L.append("== voicecloner doctor ==")
    L.append("OS      : %s" % hw["os"]["version"])
    L.append("CPU     : %s  (%d cores / %d threads%s)" % (cpu["model"], cpu["physical_cores"], cpu["threads"],
                                                          ", AVX2" if cpu.get("avx2") else ""))
    L.append("RAM     : %.1f GB total, %.1f GB available now%s" % (
        ram["total_gb"], ram["available_gb"], (", swap in use %.1f GB" % ram["swap_used_gb"]) if ram.get("swap_used_gb") else ""))
    kind = {True: "HDD (slow first load)", False: "SSD/NVMe", None: "type unknown"}[disk["rotational"]]
    L.append("Disk    : %.1f GB free of %.1f GB at %s  [%s]" % (disk["free_gb"], disk["total_gb"], disk["path"], kind))
    if g and g["vendor"] == "nvidia":
        L.append("GPU     : %s  %d MB total, %d MB FREE, driver %s, compute %s, bfloat16: %s" % (
            g["name"], g["vram_total_mb"], g["vram_free_mb"], g["driver"], g["compute_cap"] or "unknown",
            "yes" if g["bf16"] else "no"))
    elif g:
        L.append("GPU     : %s %s  (not supported by this tool; CPU profile applies)" % (g["vendor"].upper(), g["name"]))
    else:
        L.append("GPU     : none found")
    for p in hw["gpu_processes"]:
        L.append("  on GPU: %s" % p)
    L.append("Python  : " + "; ".join(hw["python"]))
    L.append("ffmpeg  : %s" % (hw["ffmpeg"] or "not found (setup installs a bundled copy)"))
    L.append("Mics    : %s" % ("; ".join(hw["mics"]) if hw["mics"] else "none detected"))
    L.append("Heavy   : " + ("; ".join(hw["heavy_processes"]) if hw["heavy_processes"] else "n/a"))
    L.append("")
    L.append("-- profile --")
    for r in reasons:
        L.append("  " + r)
    if profile == "unsupported":
        L.append("PROFILE : unsupported (see reasons above)")
    else:
        s = profiles.profile_settings(profile, hw)
        tested = "TESTED" if s["tested"] else "UNTESTED until `voicecloner benchmark` passes"
        L.append("PROFILE : %s  -> %s on %s (%s, attn=%s%s)  [%s]" % (
            profile, s["model"], s["device"], s["dtype"], s["attn"],
            ", threads=%d" % s["threads"] if "threads" in s else "", tested))
        L.append("Download: about %.1f GB model weights" % s["download_gb"])
    L.append("Nothing was stopped, killed or reconfigured.")
    return "\n".join(L)


def run(save: bool = True, as_json: bool = False) -> Dict[str, Any]:
    hw = snapshot()
    profile, reasons = profiles.choose_profile(hw)
    hw["profile"], hw["reasons"] = profile, reasons
    if save:
        paths.hardware_json().write_text(json.dumps(hw, indent=2))
    print(json.dumps(hw, indent=2) if as_json else report(hw, profile, reasons))
    if save and not as_json:
        print("Saved %s" % paths.hardware_json())
    return hw
