"""A tiny stand-in for the Hinglish Transcriptor, same HTTP protocol, for offline tests."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    def __init__(self, reply="so um today I uh went to the market", polls_until_done=2, reject_login=False):
        self.reply, self.polls_until_done, self.reject_login = reply, polls_until_done, reject_login
        self.uploads, self.jobs, self.transcripts, self.options, self.deleted, self.polls = {}, {}, {}, None, [], 0


def make_server(state: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj=None, headers=None):
            body = json.dumps(obj).encode() if obj is not None else b""
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))

        def _authed(self):
            if "session=tok123" not in (self.headers.get("Cookie") or ""):
                self._send(401, {"detail": "Not logged in"})
                return False
            return True

        def do_POST(self):
            p = self.path
            if p == "/api/login":
                d = json.loads(self._body())
                if state.reject_login or d.get("password") != "svc-pass":
                    return self._send(401, {"detail": "Wrong email or password"})
                return self._send(200, {"id": "u1"}, {"Set-Cookie": "session=tok123; HttpOnly; Max-Age=600; Path=/; SameSite=lax; Secure"})
            if not self._authed():
                return
            if p == "/upload/init":
                d = json.loads(self._body())
                state.uploads["up1"] = {"name": d["filename"], "size": d["size"], "data": b""}
                return self._send(200, {"id": "up1", "chunk_size": 20 * 1024 * 1024, "chunks": 1})
            if p.startswith("/transcribe/"):
                state.options = json.loads(self._body())
                state.jobs["j1"] = state.uploads["up1"]["name"]
                return self._send(200, {"job_id": "j1"})
            self._send(404, {"detail": "no"})

        def do_PUT(self):
            if not self._authed():
                return
            state.uploads["up1"]["data"] += self._body()
            self._send(200, {"received": 1, "chunks": 1})

        def do_GET(self):
            if not self._authed():
                return
            p = self.path
            if p == "/api/transcripts":
                state.polls += 1
                if state.polls >= state.polls_until_done and "j1" in state.jobs:
                    state.transcripts = {"t1": {"id": "t1", "title": state.jobs["j1"], "duration": 5}}
                return self._send(200, [v for k, v in state.transcripts.items() if k not in state.deleted])
            if p == "/api/transcripts/t1":
                return self._send(200, {"id": "t1", "title": state.jobs["j1"],
                                        "segments": [{"start": 0, "end": 2, "text": " " + state.reply.split(" so ")[0]},
                                                     {"start": 2, "end": 4, "text": state.reply[len(state.reply.split(" so ")[0]):] or "x"}]
                                        if False else [{"start": 0, "end": 4, "text": " " + state.reply + " "}]})
            if p == "/api/jobs/active":
                return self._send(200, {"job": None if "t1" in state.transcripts else {"id": "j1", "title": "x"}})
            self._send(404, {"detail": "no"})

        def do_DELETE(self):
            if not self._authed():
                return
            if self.path == "/api/transcripts/t1":
                state.deleted.append("t1")
            self._send(200, {"ok": True})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
