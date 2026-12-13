"""Client for the existing "Hinglish Transcriptor" service (account login, chunked upload, queued job).

Optional transcription backend for the word-for-word step of a reference clip. Standard library only.
Configure with environment variables:
  VC_TRANSCRIPTOR_URL       default http://127.0.0.1:8000
  VC_TRANSCRIPTOR_EMAIL     a service account on that transcriptor
  VC_TRANSCRIPTOR_PASSWORD
The job runs with `clean` OFF (its cleaner deletes "uh"/"um", and we need them), English, no denoise.
The saved transcript is deleted from the transcriptor as soon as we have the text.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Optional


class TranscriptorError(RuntimeError):
    """Message is safe to show to the user."""


def configured() -> bool:
    return bool(os.environ.get("VC_TRANSCRIPTOR_EMAIL") and os.environ.get("VC_TRANSCRIPTOR_PASSWORD"))


class _Session:
    def __init__(self, base: str):
        self.base = base.rstrip("/")
        self.cookie: Optional[str] = None

    def call(self, method: str, path: str, body: Optional[bytes] = None, content_type: Optional[str] = None,
             timeout: int = 60):
        req = urllib.request.Request(self.base + path, data=body, method=method)
        if content_type:
            req.add_header("Content-Type", content_type)
        if self.cookie:
            req.add_header("Cookie", "session=" + self.cookie)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                for h in r.headers.get_all("Set-Cookie") or []:
                    if h.startswith("session="):
                        self.cookie = h.split(";", 1)[0][len("session="):]
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = json.loads(e.read().decode()).get("detail", "")
            except Exception:
                pass
            raise TranscriptorError("%s %s -> %d %s" % (method, path, e.code, detail)) from None
        except (urllib.error.URLError, OSError) as e:
            raise TranscriptorError("cannot reach the transcriptor at %s (%s)" % (self.base, getattr(e, "reason", e))) from None
        return json.loads(raw.decode()) if raw else None

    def json(self, method: str, path: str, payload=None, timeout: int = 60):
        body = json.dumps(payload).encode() if payload is not None else None
        return self.call(method, path, body, "application/json" if body else None, timeout)


def transcribe_wav(path, timeout: int = 420, poll: float = 2.0, language: str = "en") -> str:
    """Upload a clip, wait for the job, return its text (verbatim as far as Whisper allows)."""
    if not configured():
        raise TranscriptorError("the transcriptor is not configured on this server")
    s = _Session(os.environ.get("VC_TRANSCRIPTOR_URL", "http://127.0.0.1:8000"))
    try:
        s.json("POST", "/api/login", {"email": os.environ["VC_TRANSCRIPTOR_EMAIL"],
                                      "password": os.environ["VC_TRANSCRIPTOR_PASSWORD"]})
    except TranscriptorError as e:
        if "401" in str(e):
            raise TranscriptorError("the transcriptor rejected our service login (check VC_TRANSCRIPTOR_EMAIL / PASSWORD)") from None
        raise
    if not s.cookie:
        raise TranscriptorError("the transcriptor did not start a session")

    data = Path(path).read_bytes()
    title = "vc-%s.wav" % uuid.uuid4().hex[:12]
    up = s.json("POST", "/upload/init", {"filename": title, "size": len(data)})
    size = up["chunk_size"]
    for i in range(up["chunks"]):
        s.call("PUT", "/upload/%s/%d" % (up["id"], i), data[i * size:(i + 1) * size], "application/octet-stream", timeout=120)
    s.json("POST", "/transcribe/" + up["id"], {"language": language, "hinglish": False, "denoise": False,
                                               "clean": False, "parallel": False})

    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(poll)
        for t in s.json("GET", "/api/transcripts") or []:
            if t.get("title") == title:
                full = s.json("GET", "/api/transcripts/" + t["id"])
                try:
                    s.json("DELETE", "/api/transcripts/" + t["id"])  # keep their store (and the clip's words) tidy
                except TranscriptorError:
                    pass
                text = " ".join(seg["text"].strip() for seg in full.get("segments", []) if seg.get("text", "").strip())
                if not text:
                    raise TranscriptorError("the transcriptor heard no speech in that clip")
                return text
        active = (s.json("GET", "/api/jobs/active") or {}).get("job")
        if not active and time.time() > deadline - timeout + 20:
            # job is gone but no transcript appeared (error / no speech / cancelled)
            time.sleep(poll)
            if not any(t.get("title") == title for t in (s.json("GET", "/api/transcripts") or [])):
                raise TranscriptorError("the transcriptor finished without a transcript (no speech detected, or the job failed)")
    raise TranscriptorError("the transcriptor took longer than %d s (its queue may be busy)" % timeout)
