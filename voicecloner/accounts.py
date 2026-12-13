"""Accounts: username + password, signed session tokens, invite codes. Standard library only.

Passwords are stored as scrypt hashes (never the password). Session tokens are HMAC-signed and stop working
if the password changes. Each account's voice folder is named after its username.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from typing import Dict, List, Optional

from . import keys, paths

_LOCK = threading.Lock()
USER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,23}$")
RESERVED = {"me", "admin", "root", "local", "api", "system", "null", "none"}
SESSION_DAYS = 30
MIN_PASSWORD = 8


class AccountError(ValueError):
    """Message is safe to show to the user."""


def _users_file():
    return paths.home() / "users.json"


def _load() -> Dict[str, dict]:
    f = _users_file()
    return json.loads(f.read_text()) if f.exists() else {}


def _save(d: Dict[str, dict]) -> None:
    f = _users_file()
    f.write_text(json.dumps(d, indent=2))
    try:
        f.chmod(0o600)
    except OSError:
        pass


def _secret() -> bytes:
    f = paths.home() / "secret.key"
    if not f.exists():
        f.write_bytes(secrets.token_bytes(32))
        try:
            f.chmod(0o600)
        except OSError:
            pass
    return f.read_bytes()


def _hash(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return salt.hex() + ":" + h.hex()


def _check(password: str, stored: str) -> bool:
    salt_hex, h_hex = stored.split(":")
    cand = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), n=2 ** 14, r=8, p=1, dklen=32)
    return hmac.compare_digest(cand.hex(), h_hex)


_DUMMY = _hash("not-a-real-password")


def normalize(username: str) -> str:
    return (username or "").strip().lower()


def validate(username: str, password: str) -> None:
    if not USER_RE.match(username):
        raise AccountError("Username: 3 to 24 letters, numbers, - or _ (start with a letter or number).")
    if username in RESERVED:
        raise AccountError("That username is reserved. Please pick another.")
    if len(password) < MIN_PASSWORD:
        raise AccountError("Password must be at least %d characters." % MIN_PASSWORD)
    if len(password) > 200:
        raise AccountError("Password is too long.")


def _voice_exists(username: str) -> bool:
    return (paths.voices_dir() / username / "voice.json").exists()


def _key_exists(username: str) -> bool:
    return any(v["name"] == username and not v.get("revoked") for v in keys._load().values())


def create(username: str, password: str, claim_existing: bool = False) -> str:
    """Create an account. Refuses a name whose voice data or API key already belongs to someone,
    unless `claim_existing` (owner via CLI)."""
    username = normalize(username)
    validate(username, password)
    with _LOCK:
        users = _load()
        if username in users:
            raise AccountError("That username is taken.")
        if not claim_existing and (_voice_exists(username) or _key_exists(username)):
            raise AccountError("That username is taken.")
        users[username] = {"pw": _hash(password), "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "disabled": False}
        _save(users)
    return username


def authenticate(username: str, password: str) -> Optional[str]:
    username = normalize(username)
    u = _load().get(username)
    if not u:
        _check(password, _DUMMY)  # same work either way: no username probing by timing
        return None
    ok = _check(password, u["pw"])
    return username if ok and not u.get("disabled") else None


def set_password(username: str, password: str) -> None:
    username = normalize(username)
    if len(password) < MIN_PASSWORD:
        raise AccountError("Password must be at least %d characters." % MIN_PASSWORD)
    with _LOCK:
        users = _load()
        if username not in users:
            raise AccountError("No such account.")
        users[username]["pw"] = _hash(password)
        _save(users)


def disable(username: str) -> bool:
    with _LOCK:
        users = _load()
        if normalize(username) not in users:
            return False
        users[normalize(username)]["disabled"] = True
        _save(users)
    return True


def active_count() -> int:
    return sum(1 for u in _load().values() if not u.get("disabled"))


def listing() -> List[str]:
    return ["%-24s %s  %s" % (n, u["created"], "DISABLED" if u.get("disabled") else "active") for n, u in _load().items()]


# ---------- sessions ----------

def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(username: str) -> str:
    u = _load()[username]
    payload = "%s|%d|%s" % (username, int(time.time()) + SESSION_DAYS * 86400, u["pw"][-12:])
    sig = hmac.new(_secret(), payload.encode(), hashlib.sha256).digest()
    return _b64(payload.encode()) + "." + _b64(sig)


def verify_token(token: str) -> Optional[str]:
    try:
        p64, s64 = token.split(".")
        payload = _unb64(p64).decode()
        want = hmac.new(_secret(), payload.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(want, _unb64(s64)):
            return None
        username, exp, pwtag = payload.split("|")
        u = _load().get(username)
        if not u or u.get("disabled") or int(exp) < time.time() or u["pw"][-12:] != pwtag:
            return None
        return username
    except Exception:
        return None


# ---------- invites ----------

def _invite_file():
    return paths.home() / "invite.txt"


def invite_code(create_new: bool = False) -> Optional[str]:
    f = _invite_file()
    if create_new:
        code = "voice-" + secrets.token_urlsafe(6).lower().replace("_", "x").replace("-", "y")
        f.write_text(code)
        try:
            f.chmod(0o600)
        except OSError:
            pass
        return code
    return f.read_text().strip() if f.exists() else None


def check_invite(code: str) -> bool:
    cur = invite_code()
    return bool(cur) and hmac.compare_digest((code or "").strip().lower(), cur.lower())
