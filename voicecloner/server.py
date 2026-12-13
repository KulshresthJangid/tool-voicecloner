"""HTTP API + web UI.  python vc.py serve --port 7870

Binds 127.0.0.1 only; put nginx in front. Every API call needs a key (python vc.py keys add NAME),
except /api/v1/health. Each key owns its own voice. One generation runs at a time (CPU box), others queue.
Set VC_MOCK=1 to test the UI/API without any model (tones instead of speech).
"""
from __future__ import annotations

import gc
import json
import os
import queue
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel

from . import __version__, accounts, audio, keys, narrate, paths, profiles, runtime, scoring, transcriptor_client
from .voices import VoiceStore

WEB = Path(__file__).parent / "web"
MOCK = os.environ.get("VC_MOCK") == "1"
NO_AUTH = os.environ.get("VC_NO_AUTH") == "1"
MAX_WORDS = int(os.environ.get("VC_MAX_WORDS", "300"))
MAX_QUEUE = int(os.environ.get("VC_MAX_QUEUE", "4"))
IDLE_UNLOAD_S = int(os.environ.get("VC_IDLE_UNLOAD_S", "600"))
MAX_UPLOAD = 12 * 1024 * 1024
SIGNUP = os.environ.get("VC_SIGNUP", "invite")  # invite | open | closed
COOKIE = "vc_session"


class Job:
    def __init__(self, owner: dict, script: str, params: dict):
        self.id = uuid.uuid4().hex[:12]
        self.owner, self.script, self.params = owner, script, params
        self.state, self.log, self.result, self.error = "queued", [], None, None
        self.created = time.time()
        self.started = self.finished = None
        self.progress = [0, 0]
        self.dir: Optional[str] = None

    def public(self, position: int = 0) -> dict:
        d = {"id": self.id, "state": self.state, "position": position, "log": self.log[-60:],
             "progress": {"done": self.progress[0], "total": self.progress[1]},
             "elapsed": round((self.finished or time.time()) - (self.started or self.created), 1),
             "error": self.error}
        if self.state == "done" and self.result:
            d["result"] = _result_view(self.id, self.result)
        return d


def _result_view(jid: str, r: dict) -> dict:
    base = "/api/v1/jobs/%s" % jid
    chunks = []
    for c in r["chunks"]:
        chunks.append({"index": c["index"], "mood": c["mood"], "mood_used": c["mood_used"], "note": c["borrow_note"],
                       "chosen_seed": c["chosen_seed"], "chosen_score": c["chosen_score"],
                       "takes": [{"seed": t["seed"], "score": t["score"], "duration": t["duration"], "heard": t["heard"],
                                  "check": t["score"] < narrate.CHECK_BELOW,
                                  "url": "%s/takes/%d/%d.wav" % (base, c["index"], t["seed"])} for t in c["takes"]]})
    return {"final_url": base + "/final.wav", "json_url": base + "/final.json", "srt_url": base + "/captions.srt",
            "lines": r["lines"], "chunks": chunks, "generated_seconds": r["generated_seconds"], "ai_voice": True}


app = FastAPI(title="voicecloner", version=__version__, docs_url=None, redoc_url=None, openapi_url="/api/v1/openapi.json")
JOBS: Dict[str, Job] = {}
Q: "queue.Queue[Job]" = queue.Queue()
STATE: dict = {"prof": None, "profile": None, "engine": None, "last_used": time.time(), "running": None}
_engine_lock = threading.Lock()
_analyze_sem = threading.Semaphore(1)
ANALYSES: Dict[str, dict] = {}  # id -> {owner, state, transcript, error, started}


# ---------- setup ----------

def _mock_install() -> None:
    import numpy as np
    from . import transcribe as tr

    class MockEngine:
        name = "mock"
        model = object()

        def generate(self, text, ref_wav, ref_text, seed, max_new_tokens):
            sr = 24000
            n = len(text.split())
            dur = max(1.0, n / 2.6)
            t = np.arange(int(dur * sr)) / sr
            f0 = 110 + 20 * (seed % 5)
            env = 0.5 * (1 + np.sin(2 * np.pi * 2.6 * t)) ** 0.6
            x = 0.25 * env * (np.sin(2 * np.pi * f0 * t) + 0.4 * np.sin(2 * np.pi * 2 * f0 * t + 1))
            STATE["mock_text"] = text  # the fake transcriber "hears" exactly this
            time.sleep(0.4)
            return x.astype("float32"), sr

    def fake_transcribe(path, prof, words=False):
        dur = len(audio.read_wav(path)[0]) / 48000.0
        text = STATE.get("mock_text", "") if words else "this is a mock transcript of the recorded clip"

        toks = text.split()
        ws, step = [], dur / max(1, len(toks))
        for i, w in enumerate(toks):
            ws.append((w, i * step, (i + 1) * step))
        if "seed21" in str(path) or "s21" in str(path):  # make one take look wrong, to show CHECK in the UI
            toks = toks[:-2] or toks
        return " ".join(toks), ws if words else []

    tr.transcribe = fake_transcribe
    narrate.transcribe.transcribe = fake_transcribe
    STATE["mock_engine"] = MockEngine()


def init(profile_override: Optional[str] = None) -> None:
    if MOCK:
        STATE["profile"], STATE["prof"] = "cpu", dict(profiles.PROFILES["cpu"], name="cpu", threads=2)
        _mock_install()
    else:
        runtime.free_gpu_neighbours()
        name, prof, _ = runtime.load_profile(profile_override or os.environ.get("VC_PROFILE") or None)
        runtime.be_polite(prof)
        STATE["profile"], STATE["prof"] = name, prof
    threading.Thread(target=_worker, daemon=True).start()
    threading.Thread(target=_idle_unloader, daemon=True).start()


def _get_engine():
    if MOCK:
        return STATE["mock_engine"]
    with _engine_lock:
        if STATE["engine"] is None:
            if STATE["prof"].get("device") == "cuda":
                runtime.free_gpu_neighbours()
            from .engine_qwen import QwenEngine
            STATE["engine"] = QwenEngine(STATE["prof"])
        return STATE["engine"]


def _idle_unloader() -> None:
    """Free the model's RAM when nobody is using it (this box is shared with other services)."""
    while True:
        time.sleep(30)
        eng = STATE.get("engine")
        if eng is not None and STATE["running"] is None and time.time() - STATE["last_used"] > IDLE_UNLOAD_S:
            with _engine_lock:
                if STATE["running"] is None:
                    STATE["engine"] = None
                    gc.collect()
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass


def _worker() -> None:
    while True:
        job = Q.get()
        STATE["running"] = job.id
        job.state, job.started = "running", time.time()
        try:
            voice = VoiceStore(job.owner["voice"])
            nar = narrate.Narrator(STATE["prof"], voice)
            nar._engine = _get_engine()
            nar.log = job.log.append
            p = job.params
            res = nar.run(p["name"], job.script, p.get("mood"), "split", p["takes"], None, p.get("lufs"), None, None)
            job.progress = list(getattr(nar, "progress", [0, 0]))
            job.result, job.dir, job.state = res, res["dir"], "done"
        except SystemExit as e:
            job.state, job.error = "error", str(e)
        except Exception as e:
            job.state, job.error = "error", "%s: %s" % (type(e).__name__, e)
            job.log.append("ERROR " + job.error)
        finally:
            job.finished = time.time()
            STATE["running"], STATE["last_used"] = None, time.time()
            Q.task_done()
            if not MOCK and STATE["prof"]["device"] == "cpu":
                gc.collect()


# ---------- auth ----------

def auth(request: Request, authorization: Optional[str] = Header(None), x_api_key: Optional[str] = Header(None)) -> dict:
    """A signed-in browser session (cookie) or an API key (Bearer / X-API-Key)."""
    if NO_AUTH:
        return {"name": "local", "voice": "me"}
    key = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None)
    rec = keys.verify(key) if key else None
    if rec:
        return rec
    tok = request.cookies.get(COOKIE)
    user = accounts.verify_token(tok) if tok else None
    if user:
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("x-vc") != "1":
            raise HTTPException(403, "Missing X-VC header (cross-site request blocked).")
        return {"name": user, "voice": user}
    raise HTTPException(401, "Please sign in. (API clients: send  Authorization: Bearer <key>.)")


_FAILS: Dict[str, List[float]] = {}


def _throttle(request: Request, username: str, record_fail: bool = False) -> None:
    """5 failed sign-ins per 10 minutes per (address, username)."""
    ip = request.headers.get("x-real-ip") or (request.client.host if request.client else "?")
    k = "%s|%s" % (ip, username)
    now = time.time()
    fails = [t for t in _FAILS.get(k, []) if now - t < 600]
    if record_fail:
        fails.append(now)
    _FAILS[k] = fails
    if not record_fail and len(fails) >= 5:
        raise HTTPException(429, "Too many wrong attempts. Wait 10 minutes and try again.")


def _set_session(request: Request, response: Response, username: str) -> None:
    prefix = request.headers.get("x-forwarded-prefix", "").rstrip("/") or "/"
    secure = request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie(COOKIE, accounts.make_token(username), max_age=accounts.SESSION_DAYS * 86400, httponly=True,
                        samesite="lax", secure=secure, path=prefix)


class Creds(BaseModel):
    username: str
    password: str
    invite: Optional[str] = None


class PwChange(BaseModel):
    current: str
    new: str


@app.get("/api/v1/auth/config")
def auth_config():
    first = accounts.active_count() == 0 and SIGNUP != "closed"
    return {"signup": SIGNUP, "first_user": first, "min_password": accounts.MIN_PASSWORD,
            "invite_required": SIGNUP == "invite" and not first,
            "can_signup": first or SIGNUP == "open" or (SIGNUP == "invite" and bool(accounts.invite_code()))}


@app.post("/api/v1/auth/signup")
def signup(c: Creds, request: Request, response: Response):
    """Create an account and sign in. Needs the invite code unless the server runs open signup."""
    if SIGNUP == "closed":
        raise HTTPException(403, "Sign-ups are closed. Ask the owner for an account.")
    _throttle(request, "signup")
    first = accounts.active_count() == 0  # the very first account (the owner) needs no invite
    if SIGNUP == "invite" and not first and not accounts.check_invite(c.invite or ""):
        _throttle(request, "signup", record_fail=True)
        raise HTTPException(403, "That invite code isn't valid. Ask whoever invited you for the current one.")
    try:
        name = accounts.create(c.username, c.password)
    except accounts.AccountError as e:
        raise HTTPException(400, str(e))
    _set_session(request, response, name)
    return {"username": name}


@app.post("/api/v1/auth/login")
def login(c: Creds, request: Request, response: Response):
    uname = accounts.normalize(c.username)
    _throttle(request, uname)
    name = accounts.authenticate(uname, c.password)
    if not name:
        _throttle(request, uname, record_fail=True)
        raise HTTPException(401, "Wrong username or password.")
    _set_session(request, response, name)
    return {"username": name}


@app.post("/api/v1/auth/logout")
def logout(request: Request, response: Response):
    prefix = request.headers.get("x-forwarded-prefix", "").rstrip("/") or "/"
    response.delete_cookie(COOKIE, path=prefix)
    return {"ok": True}


@app.get("/api/v1/auth/me")
def me(user: dict = Depends(auth)):
    has_key = any(v["name"] == user["name"] and not v.get("revoked") for v in keys._load().values())
    return {"username": user["name"], "has_api_key": has_key}


@app.post("/api/v1/auth/password")
def change_password(p: PwChange, request: Request, response: Response, user: dict = Depends(auth)):
    if not accounts.authenticate(user["name"], p.current):
        raise HTTPException(400, "Your current password isn't right.")
    try:
        accounts.set_password(user["name"], p.new)
    except accounts.AccountError as e:
        raise HTTPException(400, str(e))
    _set_session(request, response, user["name"])  # other devices are signed out, this one stays in
    return {"ok": True}


@app.post("/api/v1/auth/apikey")
def make_api_key(user: dict = Depends(auth)):
    """Create (or replace) your API key for scripts. Shown once."""
    keys.revoke(user["name"])
    return {"key": keys.add(user["name"]), "note": "Shown once. Send it as  Authorization: Bearer <key>."}


def _consented(voice: VoiceStore) -> bool:
    return (voice.root / "consent.json").exists()


def _job_for(jid: str, user: dict) -> Job:
    j = JOBS.get(jid)
    if not j or j.owner["name"] != user["name"]:
        raise HTTPException(404, "No such job (jobs are forgotten when the server restarts; files stay on disk).")
    return j


def _position(job: Job) -> int:
    if job.state != "queued":
        return 0
    pending = [j for j in JOBS.values() if j.state == "queued"]
    pending.sort(key=lambda j: j.created)
    return pending.index(job) + 1 if job in pending else 0


def _rtf() -> Optional[float]:
    f = paths.benchmark_json()
    if f.exists() and STATE.get("profile"):
        try:
            return json.loads(f.read_text()).get(STATE["profile"], {}).get("realtime_factor")
        except ValueError:
            return None
    return None


# ---------- routes ----------

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/guide", include_in_schema=False)
def guide():
    return FileResponse(WEB / "guide.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/v1/health")
def health():
    return {"ok": True, "version": __version__, "mock": MOCK}


@app.get("/api/v1/status")
def status(user: dict = Depends(auth)):
    prof = STATE["prof"]
    v = VoiceStore(user["voice"])
    return {"user": user["name"], "profile": STATE["profile"], "model": prof["model"], "device": prof["device"],
            "tested": bool(prof["tested"]) or bool(_rtf()), "realtime_factor": _rtf(), "mock": MOCK,
            "queue": Q.qsize() + (1 if STATE["running"] else 0), "max_words": MAX_WORDS,
            "consent": _consented(v), "moods": profiles.MOODS, "ai_voice_tag": audio.AI_TAG,
            "transcribers": _transcribers()}


@app.get("/api/v1/voice")
def voice_status(user: dict = Depends(auth)):
    v = VoiceStore(user["voice"])
    out = []
    for m in profiles.MOODS:
        e = v.meta["moods"].get(m)
        out.append({"mood": m, "has_clip": bool(e), "text": e["text"] if e else None,
                    "borrows": None if e else profiles.MOOD_BORROW.get(m),
                    "audio_url": "/api/v1/voice/%s/audio" % m if e else None})
    return {"voice": v.name, "consent": _consented(v), "moods": out}


@app.get("/api/v1/voice/{mood}/audio")
def voice_audio(mood: str, user: dict = Depends(auth)):
    v = VoiceStore(user["voice"])
    e = v.meta["moods"].get(mood)
    if not e:
        raise HTTPException(404, "no clip for that mood")
    return FileResponse(v.clips / e["file"], media_type="audio/wav")


async def _save_upload(file: UploadFile, td: str) -> Path:
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Clip too large (max 12 MB).")
    raw = Path(td) / "upload.bin"
    raw.write_bytes(data)
    wav = Path(td) / "clip.wav"
    try:
        audio.to_wav(raw, wav)
    except RuntimeError:
        raise HTTPException(400, "Could not read that audio file.")
    if len(audio.read_wav(wav)[0]) / 24000 > 45:
        raise HTTPException(400, "Clip too long: use about 10 seconds (max 45).")
    return wav


def _transcribers() -> List[str]:
    return ["builtin"] + (["transcriptor"] if transcriptor_client.configured() else [])


def _run_transcriptor(aid: str, wav: Path) -> None:
    a = ANALYSES[aid]
    try:
        a["transcript"] = transcriptor_client.transcribe_wav(wav)
        a["state"] = "done"
    except Exception as e:  # shown to the user; they can switch to the built-in transcriber
        a["state"], a["error"] = "error", str(e)
    finally:
        a["seconds"] = round(time.time() - a["started"], 1)
        wav.unlink(missing_ok=True)


@app.post("/api/v1/voice/analyze")
async def analyze(file: UploadFile = File(...), engine: str = Form("builtin"), user: dict = Depends(auth)):
    """Check a clip (level, length, noise) and transcribe it. Nothing is saved.

    engine=builtin  : answers right away with the transcript.
    engine=transcriptor : the existing transcriptor service (more careful, slower, queued). Answers 202 with an
                          analysis_id; poll GET /api/v1/voice/analyze/{analysis_id}.
    """
    if engine not in ("builtin", "transcriptor"):
        raise HTTPException(400, "engine must be 'builtin' or 'transcriptor'")
    if engine == "transcriptor" and not transcriptor_client.configured():
        raise HTTPException(400, "The transcriptor isn't connected on this server. Use engine=builtin.")
    if engine == "transcriptor":
        busy = [a for a in ANALYSES.values() if a["owner"] == user["name"] and a["state"] == "running"]
        if busy:
            raise HTTPException(429, "Your previous clip is still being transcribed. Wait for it to finish.")
        for k in [k for k, v in ANALYSES.items() if time.time() - v["started"] > 1800]:
            ANALYSES.pop(k, None)
        tdir = paths.home() / "tmp"
        tdir.mkdir(exist_ok=True)
        keep = Path(tempfile.mkdtemp(dir=str(tdir)))
        wav = await _save_upload(file, str(keep))
        x, sr = audio.read_wav(wav)
        rep = audio.analyze_clip(x, sr)
        aid = uuid.uuid4().hex[:12]
        ANALYSES[aid] = {"owner": user["name"], "state": "running", "transcript": None, "error": None, "started": time.time()}
        threading.Thread(target=lambda: (_run_transcriptor(aid, wav), __import__("shutil").rmtree(keep, ignore_errors=True)),
                         daemon=True).start()
        return JSONResponse({"engine": "transcriptor", "analysis_id": aid, "state": "running", "report": rep}, status_code=202)
    if not _analyze_sem.acquire(timeout=1):
        raise HTTPException(503, "Busy transcribing another clip. Try again in a few seconds.")
    try:
        with tempfile.TemporaryDirectory(dir=str(paths.home())) as td:
            wav = await _save_upload(file, td)
            x, sr = audio.read_wav(wav)
            rep = audio.analyze_clip(x, sr)
            from . import transcribe
            text, _ = transcribe.transcribe(wav, STATE["prof"])
        return {"engine": "builtin", "report": rep, "transcript": text}
    finally:
        _analyze_sem.release()


@app.get("/api/v1/voice/analyze/{aid}")
def analyze_result(aid: str, user: dict = Depends(auth)):
    a = ANALYSES.get(aid)
    if not a or a["owner"] != user["name"]:
        raise HTTPException(404, "No such analysis (they are forgotten after 30 minutes).")
    return {"state": a["state"], "transcript": a["transcript"], "error": a["error"],
            "seconds": round((a.get("seconds") or time.time() - a["started"]), 1)}


@app.put("/api/v1/voice/{mood}")
async def save_voice(mood: str, file: UploadFile = File(...), text: str = Form(...), consent: bool = Form(False),
                     user: dict = Depends(auth)):
    """Save a reference clip for a mood. `text` must be word for word. Older clips are kept, never overwritten."""
    if mood not in profiles.MOODS:
        raise HTTPException(400, "mood must be one of: " + ", ".join(profiles.MOODS))
    v = VoiceStore(user["voice"])
    if not consent and not _consented(v):
        raise HTTPException(400, "consent=true is required: the voice must be yours, or you have the speaker's permission.")
    if not text.strip():
        raise HTTPException(400, "text (the exact words in the clip) is required")
    with tempfile.TemporaryDirectory(dir=str(paths.home())) as td:
        wav = await _save_upload(file, td)
        v.add_clip(mood, wav, text)
    if consent:
        (v.root / "consent.json").write_text(json.dumps({"confirmed": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    return voice_status(user)


class PreviewReq(BaseModel):
    script: str
    mood: Optional[str] = None


@app.post("/api/v1/preview")
def preview(req: PreviewReq, user: dict = Depends(auth)):
    """The exact text that will be spoken (numbers spelled out), split into chunks, and the clip each will use."""
    words = len(req.script.split())
    try:
        chunks = narrate.plan(req.script, req.mood, "split", 90 if STATE["prof"]["device"] == "cpu" else 160)
    except SystemExit as e:
        raise HTTPException(400, str(e))
    v = VoiceStore(user["voice"])
    out = []
    for i, c in enumerate(chunks):
        try:
            used, _clip, _t, note = v.resolve(c.mood)
        except RuntimeError as e:
            raise HTTPException(400, str(e))
        out.append({"chunk": i + 1, "mood": c.mood, "mood_used": used, "note": note, "words": c.words, "spoken": c.spoken})
    rtf = _rtf()
    return {"words": words, "chunks": out, "within_limit": words <= MAX_WORDS, "max_words": MAX_WORDS,
            "estimate_seconds_per_take": round(sum(c["words"] for c in out) / 2.6 * rtf) if rtf else None}


class NarrateReq(BaseModel):
    script: str
    mood: Optional[str] = None
    takes: int = 2
    lufs: Optional[float] = None
    name: Optional[str] = None


@app.post("/api/v1/narrate", status_code=202)
def narrate_start(req: NarrateReq, user: dict = Depends(auth)):
    """Queue a narration job. Poll GET /api/v1/jobs/{id}."""
    v = VoiceStore(user["voice"])
    if not _consented(v):
        raise HTTPException(400, "Save a reference clip with consent first (PUT /api/v1/voice/{mood}).")
    if not v.available():
        raise HTTPException(400, "No reference clips yet. Record one first.")
    n = len(req.script.split())
    if not n:
        raise HTTPException(400, "script is empty")
    if n > MAX_WORDS:
        raise HTTPException(400, "script has %d words; this server allows %d per job" % (n, MAX_WORDS))
    if not 1 <= req.takes <= 4:
        raise HTTPException(400, "takes must be 1 to 4")
    if req.mood and req.mood not in profiles.MOODS:
        raise HTTPException(400, "unknown mood")
    mine = [j for j in JOBS.values() if j.owner["name"] == user["name"] and j.state in ("queued", "running")]
    if mine:
        raise HTTPException(429, "You already have a job in progress (%s). Wait for it to finish." % mine[0].id)
    if Q.qsize() >= MAX_QUEUE:
        raise HTTPException(429, "The queue is full (%d waiting). Try again in a few minutes." % Q.qsize())
    job = Job(user, req.script, {"name": req.name or "api", "mood": req.mood, "takes": req.takes, "lufs": req.lufs})
    job.progress = [0, 0]
    JOBS[job.id] = job
    Q.put(job)
    return {"job_id": job.id, "state": job.state, "position": _position(job), "poll": "/api/v1/jobs/%s" % job.id}


@app.get("/api/v1/jobs")
def jobs(user: dict = Depends(auth)):
    mine = sorted([j for j in JOBS.values() if j.owner["name"] == user["name"]], key=lambda j: -j.created)[:20]
    return {"jobs": [{"id": j.id, "state": j.state, "created": j.created} for j in mine]}


@app.get("/api/v1/jobs/{jid}")
def job_get(jid: str, user: dict = Depends(auth)):
    j = _job_for(jid, user)
    if j.state == "running":  # live progress from the narrator's log
        done = sum(1 for l in j.log if l.startswith("[chunk") and ("score" in l or "skipped" in l))
        j.progress[0] = done
        total = max(j.progress[1], j.params["takes"])
        j.progress[1] = total
    return j.public(_position(j))


def _job_file(jid: str, user: dict, rel: str) -> Path:
    j = _job_for(jid, user)
    if j.state != "done" or not j.dir:
        raise HTTPException(409, "job not finished")
    p = Path(j.dir) / rel
    if not p.exists():
        raise HTTPException(404, "file not found")
    return p


@app.get("/api/v1/jobs/{jid}/final.wav")
def job_final(jid: str, user: dict = Depends(auth)):
    return FileResponse(_job_file(jid, user, "final.wav"), media_type="audio/wav", filename="narration.wav")


@app.get("/api/v1/jobs/{jid}/final.json")
def job_json(jid: str, user: dict = Depends(auth)):
    return FileResponse(_job_file(jid, user, "final.json"), media_type="application/json", filename="narration.json")


@app.get("/api/v1/jobs/{jid}/takes/{chunk}/{seed}.wav")
def job_take(jid: str, chunk: int, seed: int, user: dict = Depends(auth)):
    return FileResponse(_job_file(jid, user, "chunk%02d/s%02d.wav" % (chunk, seed)), media_type="audio/wav")


def _srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    return "%02d:%02d:%02d,%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


@app.get("/api/v1/jobs/{jid}/captions.srt")
def job_srt(jid: str, user: dict = Depends(auth)):
    j = _job_for(jid, user)
    if j.state != "done":
        raise HTTPException(409, "job not finished")
    rows = ["%d\n%s --> %s\n%s\n" % (i + 1, _srt_time(l["start"]), _srt_time(l["end"]), l["text"])
            for i, l in enumerate(j.result["lines"])]
    return PlainTextResponse("\n".join(rows), headers={"Content-Disposition": 'attachment; filename="captions.srt"'})


class PickReq(BaseModel):
    seed: int


@app.post("/api/v1/jobs/{jid}/pick")
def job_pick(jid: str, req: PickReq, user: dict = Depends(auth)):
    """Use a different take (by seed) in the final WAV. Instant: takes are already made."""
    j = _job_for(jid, user)
    if j.state != "done":
        raise HTTPException(409, "job not finished")
    voice = VoiceStore(user["voice"])
    nar = narrate.Narrator(STATE["prof"], voice)
    nar.log = lambda s: None
    p = j.params
    res = nar.run(p["name"], j.script, p.get("mood"), "split", p["takes"], req.seed, p.get("lufs"), None, None)
    j.result = res
    return j.public()["result"]


@app.exception_handler(HTTPException)
async def _http_err(_req, exc: HTTPException):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


def serve(port: int = 7870, profile: Optional[str] = None) -> None:
    import uvicorn
    init(profile)
    print("voicecloner server on http://127.0.0.1:%d  (%s%s)" % (port, "MOCK, " if MOCK else "", "NO AUTH" if NO_AUTH else "key required"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", proxy_headers=True, forwarded_allow_ips="127.0.0.1")
