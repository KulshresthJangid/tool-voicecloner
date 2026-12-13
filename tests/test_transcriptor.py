import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from stub_transcriptor import State, make_server  # noqa: E402
from voicecloner import transcriptor_client as tc  # noqa: E402


class Client(unittest.TestCase):
    def setUp(self):
        self.st = State()
        self.srv = make_server(self.st)
        os.environ.update(VC_TRANSCRIPTOR_URL="http://127.0.0.1:%d" % self.srv.server_address[1],
                          VC_TRANSCRIPTOR_EMAIL="svc@example.com", VC_TRANSCRIPTOR_PASSWORD="svc-pass")
        self.wav = os.path.join(tempfile.mkdtemp(), "c.wav")
        open(self.wav, "wb").write(b"RIFF" + b"\0" * 5000)

    def tearDown(self):
        self.srv.shutdown()
        for k in ("VC_TRANSCRIPTOR_URL", "VC_TRANSCRIPTOR_EMAIL", "VC_TRANSCRIPTOR_PASSWORD"):
            os.environ.pop(k, None)

    def test_full_flow_keeps_ums_and_cleans_up(self):
        text = tc.transcribe_wav(self.wav, poll=0.05, timeout=10)
        self.assertEqual(text, "so um today I uh went to the market")
        self.assertEqual(self.st.options, {"language": "en", "hinglish": False, "denoise": False, "clean": False, "parallel": False})
        self.assertEqual(len(self.st.uploads["up1"]["data"]), 5004)
        self.assertEqual(self.st.deleted, ["t1"])  # transcript removed from the transcriptor afterwards

    def test_bad_service_login_gives_clear_message(self):
        os.environ["VC_TRANSCRIPTOR_PASSWORD"] = "nope"
        with self.assertRaises(tc.TranscriptorError) as c:
            tc.transcribe_wav(self.wav, poll=0.05, timeout=5)
        self.assertIn("rejected our service login", str(c.exception))

    def test_unreachable(self):
        os.environ["VC_TRANSCRIPTOR_URL"] = "http://127.0.0.1:9"
        with self.assertRaises(tc.TranscriptorError) as c:
            tc.transcribe_wav(self.wav, poll=0.05, timeout=5)
        self.assertIn("cannot reach", str(c.exception))

    def test_not_configured(self):
        os.environ.pop("VC_TRANSCRIPTOR_EMAIL")
        self.assertFalse(tc.configured())


if __name__ == "__main__":
    unittest.main()
