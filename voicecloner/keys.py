"""API keys for the web server. Only SHA-256 hashes are stored; the key is shown once. Stdlib only."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from typing import Dict, List, Optional

from . import paths


def _file():
    return paths.home() / "keys.json"


def _load() -> Dict[str, dict]:
    f = _file()
    return json.loads(f.read_text()) if f.exists() else {}


def _save(d: Dict[str, dict]) -> None:
    f = _file()
    f.write_text(json.dumps(d, indent=2))
    try:
        f.chmod(0o600)
    except OSError:
        pass


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def add(name: str) -> str:
    """Create a key for a user. Each user gets their own voice folder (their name)."""
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", name.strip())
    if not slug:
        raise ValueError("name required")
    d = _load()
    if any(v["name"] == slug and not v.get("revoked") for v in d.values()):
        raise ValueError("an active key for %r already exists (revoke it first)" % slug)
    key = "vc_" + secrets.token_urlsafe(24)
    d[_hash(key)] = {"name": slug, "voice": slug, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "revoked": False}
    _save(d)
    return key


def verify(key: Optional[str]) -> Optional[dict]:
    if not key:
        return None
    rec = _load().get(_hash(key.strip()))
    return rec if rec and not rec.get("revoked") else None


def revoke(name: str) -> int:
    """Disable a user's key. Their voice files are kept."""
    d, n = _load(), 0
    for v in d.values():
        if v["name"] == name and not v.get("revoked"):
            v["revoked"] = True
            n += 1
    _save(d)
    return n


def listing() -> List[str]:
    return ["%-16s %s  %s" % (v["name"], v["created"], "REVOKED" if v.get("revoked") else "active") for v in _load().values()]
