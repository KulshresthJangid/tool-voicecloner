"""API tests in MOCK mode (no model): auth, consent, voice save, job flow, limits. Needs fastapi + httpx."""
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    import numpy as np
    import soundfile as sf
    from fastapi.testclient import TestClient
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "fastapi/httpx/numpy/soundfile not installed")
class ServerApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        os.environ.update(VOICECLONER_HOME=cls.tmp, VC_MOCK="1", VC_MAX_WORDS="40")
        os.environ.pop("VC_NO_AUTH", None)
        sys.path.insert(0, os.path.dirname(__file__))
        from stub_transcriptor import State, make_server
        cls.stub = State(reply="hello this is a test clip, uh, spoken word for word")
        cls.stub_srv = make_server(cls.stub)
        os.environ.update(VC_TRANSCRIPTOR_URL="http://127.0.0.1:%d" % cls.stub_srv.server_address[1],
                          VC_TRANSCRIPTOR_EMAIL="svc@example.com", VC_TRANSCRIPTOR_PASSWORD="svc-pass")
        from voicecloner import keys, server
        cls.server, cls.keys = server, keys
        server.init()
        cls.c = TestClient(server.app)
        cls.key = keys.add("alice")
        cls.key2 = keys.add("bob")
        cls.H = {"Authorization": "Bearer " + cls.key}
        t = np.arange(24000 * 8) / 24000
        cls.clip = os.path.join(cls.tmp, "clip.wav")
        sf.write(cls.clip, (0.3 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype("float32"), 24000)

    def _save(self, mood="calm", consent="true", H=None):
        with open(self.clip, "rb") as f:
            return self.c.put("/api/v1/voice/" + mood, headers=H or self.H, files={"file": ("c.wav", f, "audio/wav")},
                              data={"text": "hello this is a test clip", "consent": consent})

    def test_01_health_open_everything_else_needs_key(self):
        self.assertTrue(self.c.get("/api/v1/health").json()["ok"])
        self.assertEqual(self.c.get("/api/v1/status").status_code, 401)
        self.assertEqual(self.c.get("/api/v1/status", headers={"Authorization": "Bearer nope"}).status_code, 401)
        self.assertEqual(self.c.get("/api/v1/status", headers={"X-API-Key": self.key}).status_code, 200)

    def test_02_no_clip_no_narration(self):
        r = self.c.post("/api/v1/narrate", headers={"Authorization": "Bearer " + self.key2}, json={"script": "hi"})
        self.assertEqual(r.status_code, 400)

    def test_03_consent_required_to_save(self):
        r = self._save(consent="false", H={"Authorization": "Bearer " + self.key2})
        self.assertEqual(r.status_code, 400)
        self.assertIn("consent", r.json()["error"])

    def test_04_analyze_and_save_then_voice_listing(self):
        with open(self.clip, "rb") as f:
            a = self.c.post("/api/v1/voice/analyze", headers=self.H, files={"file": ("c.wav", f, "audio/wav")}).json()
        self.assertIn("transcript", a)
        self.assertIn("duration", a["report"])
        v = self._save().json()
        calm = next(m for m in v["moods"] if m["mood"] == "calm")
        serious = next(m for m in v["moods"] if m["mood"] == "serious")
        self.assertTrue(calm["has_clip"])
        self.assertEqual(serious["borrows"], "calm")
        self.assertTrue(v["consent"])

    def test_04b_transcriptor_option(self):
        st = self.c.get("/api/v1/status", headers=self.H).json()
        self.assertEqual(st["transcribers"], ["builtin", "transcriptor"])
        with open(self.clip, "rb") as f:
            r = self.c.post("/api/v1/voice/analyze", headers=self.H, data={"engine": "transcriptor"}, files={"file": ("c.wav", f, "audio/wav")})
        self.assertEqual(r.status_code, 202, r.text)
        body = r.json()
        self.assertIn("duration", body["report"])  # quality report is immediate
        aid = body["analysis_id"]
        self.assertEqual(self.c.get("/api/v1/voice/analyze/" + aid, headers={"Authorization": "Bearer " + self.key2}).status_code, 404)
        for _ in range(100):
            j = self.c.get("/api/v1/voice/analyze/" + aid, headers=self.H).json()
            if j["state"] != "running":
                break
            time.sleep(0.2)
        self.assertEqual(j["state"], "done", j)
        self.assertIn("uh", j["transcript"])  # the filler word survived
        with open(self.clip, "rb") as f:
            bad = self.c.post("/api/v1/voice/analyze", headers=self.H, data={"engine": "nonsense"}, files={"file": ("c.wav", f, "audio/wav")})
        self.assertEqual(bad.status_code, 400)

    def test_05_voices_are_private_per_key(self):
        v = self.c.get("/api/v1/voice", headers={"Authorization": "Bearer " + self.key2}).json()
        self.assertFalse(any(m["has_clip"] for m in v["moods"]))

    def test_06_second_clip_never_overwrites(self):
        self._save()
        clips = os.listdir(os.path.join(self.tmp, "voices", "alice", "clips"))
        self.assertGreaterEqual(len([c for c in clips if c.startswith("calm-")]), 2)

    def test_07_preview_spells_numbers(self):
        r = self.c.post("/api/v1/preview", headers=self.H, json={"script": "The GTX 1050 is old."}).json()
        self.assertIn("ten fifty", r["chunks"][0]["spoken"])

    def test_08_full_job_flow_and_pick(self):
        self._save()
        r = self.c.post("/api/v1/narrate", headers=self.H, json={"script": "Hello there my friend.\n\nThis is the second paragraph.", "takes": 3, "mood": "serious"})
        self.assertEqual(r.status_code, 202)
        jid = r.json()["job_id"]
        # a second job while one is active is refused
        self.assertEqual(self.c.post("/api/v1/narrate", headers=self.H, json={"script": "again"}).status_code, 429)
        for _ in range(100):
            j = self.c.get("/api/v1/jobs/" + jid, headers=self.H).json()
            if j["state"] in ("done", "error"):
                break
            time.sleep(0.3)
        self.assertEqual(j["state"], "done", j)
        res = j["result"]
        self.assertTrue(res["ai_voice"])
        self.assertTrue(res["lines"][0]["end"] > res["lines"][0]["start"] >= 0)
        take = res["chunks"][0]["takes"][0]
        self.assertTrue(any(t["check"] for t in res["chunks"][0]["takes"]))  # mock makes seed 21 wrong on purpose
        wav = self.c.get(res["final_url"], headers=self.H)
        self.assertEqual(wav.status_code, 200)
        self.assertEqual(wav.content[:4], b"RIFF")
        self.assertIn(b"AI voice", wav.content[:400] + wav.content[-400:])
        self.assertEqual(self.c.get(take["url"], headers=self.H).status_code, 200)
        srt = self.c.get(res["srt_url"], headers=self.H).text
        self.assertIn("-->", srt)
        other = [t["seed"] for t in res["chunks"][0]["takes"] if t["seed"] != res["chunks"][0]["chosen_seed"]][0]
        p = self.c.post("/api/v1/jobs/%s/pick" % jid, headers=self.H, json={"seed": other}).json()
        self.assertEqual(p["chunks"][0]["chosen_seed"], other)
        # another user cannot see it
        self.assertEqual(self.c.get("/api/v1/jobs/" + jid, headers={"Authorization": "Bearer " + self.key2}).status_code, 404)

    def test_09_limits(self):
        long = " ".join(["word"] * 60)
        self.assertEqual(self.c.post("/api/v1/narrate", headers=self.H, json={"script": long}).status_code, 400)
        self.assertEqual(self.c.post("/api/v1/narrate", headers=self.H, json={"script": "hi", "takes": 9}).status_code, 400)

    def test_10_revoked_key_stops_working(self):
        k = self.keys.add("carol")
        self.assertEqual(self.c.get("/api/v1/status", headers={"Authorization": "Bearer " + k}).status_code, 200)
        self.keys.revoke("carol")
        self.assertEqual(self.c.get("/api/v1/status", headers={"Authorization": "Bearer " + k}).status_code, 401)

    def test_11a_first_account_needs_no_invite(self):
        c = TestClient(self.server.app)
        cfg = c.get("/api/v1/auth/config").json()
        self.assertTrue(cfg["first_user"] and not cfg["invite_required"] and cfg["can_signup"])
        r = c.post("/api/v1/auth/signup", json={"username": "owner1", "password": "longenough1"})
        self.assertEqual(r.status_code, 200, r.text)
        cfg = c.get("/api/v1/auth/config").json()
        self.assertFalse(cfg["first_user"])  # from now on an invite is required

    def test_12_signup_login_session_flow(self):
        from voicecloner import accounts
        code = accounts.invite_code(create_new=True)
        c = TestClient(self.server.app)
        cfg = c.get("/api/v1/auth/config").json()
        self.assertTrue(cfg["invite_required"] and cfg["can_signup"])
        # wrong invite, weak password, bad username are refused with friendly messages
        r = c.post("/api/v1/auth/signup", json={"username": "dave", "password": "longenough1", "invite": "nope"})
        self.assertEqual(r.status_code, 403)
        r = c.post("/api/v1/auth/signup", json={"username": "dave", "password": "short", "invite": code})
        self.assertEqual((r.status_code, "8 characters" in r.json()["error"]), (400, True))
        self.assertEqual(c.post("/api/v1/auth/signup", json={"username": "a b", "password": "longenough1", "invite": code}).status_code, 400)
        # good signup signs in (cookie) and is case-insensitive on username
        r = c.post("/api/v1/auth/signup", json={"username": "Dave", "password": "longenough1", "invite": code})
        self.assertEqual(r.status_code, 200)
        self.assertIn("vc_session", c.cookies)
        self.assertEqual(c.get("/api/v1/auth/me").json()["username"], "dave")
        # state-changing call with the cookie needs the X-VC header (CSRF guard); reads do not
        self.assertEqual(c.post("/api/v1/auth/apikey").status_code, 403)
        k = c.post("/api/v1/auth/apikey", headers={"X-VC": "1"}).json()["key"]
        self.assertEqual(TestClient(self.server.app).get("/api/v1/status", headers={"Authorization": "Bearer " + k}).json()["user"], "dave")
        # duplicate username
        self.assertEqual(TestClient(self.server.app).post("/api/v1/auth/signup", json={"username": "dave", "password": "longenough1", "invite": code}).status_code, 400)
        # logout then wrong / right password
        c.post("/api/v1/auth/logout", headers={"X-VC": "1"}); c.cookies.clear()
        self.assertEqual(c.get("/api/v1/auth/me").status_code, 401)
        self.assertEqual(c.post("/api/v1/auth/login", json={"username": "dave", "password": "wrongwrong"}).status_code, 401)
        self.assertEqual(c.post("/api/v1/auth/login", json={"username": "DAVE", "password": "longenough1"}).status_code, 200)
        # password change signs out other sessions
        other = TestClient(self.server.app)
        other.post("/api/v1/auth/login", json={"username": "dave", "password": "longenough1"})
        r = c.post("/api/v1/auth/password", headers={"X-VC": "1"}, json={"current": "longenough1", "new": "newpassword9"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(c.get("/api/v1/auth/me").status_code, 200)
        self.assertEqual(other.get("/api/v1/auth/me").status_code, 401)
        # a tampered cookie is rejected
        bad = TestClient(self.server.app)
        bad.cookies.set("vc_session", c.cookies.get("vc_session")[:-3] + "xyz")
        self.assertEqual(bad.get("/api/v1/auth/me").status_code, 401)

    def test_13_cannot_claim_an_existing_voice_name(self):
        from voicecloner import accounts
        code = accounts.invite_code()
        r = TestClient(self.server.app).post("/api/v1/auth/signup", json={"username": "alice", "password": "longenough1", "invite": code})
        self.assertEqual(r.status_code, 400)  # alice has an API key and a saved voice

    def test_14_login_throttle(self):
        c = TestClient(self.server.app)
        for _ in range(5):
            self.assertEqual(c.post("/api/v1/auth/login", json={"username": "ghost", "password": "xxxxxxxx"}).status_code, 401)
        self.assertEqual(c.post("/api/v1/auth/login", json={"username": "ghost", "password": "xxxxxxxx"}).status_code, 429)

    def test_11_pages_served(self):
        self.assertIn("voicecloner", self.c.get("/").text)
        self.assertIn("API", self.c.get("/guide").text)


if __name__ == "__main__":
    unittest.main()
