import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicecloner import profiles as P  # noqa: E402


def hw(vram_total=None, vram_used=0, bf16=True, ram=31.0, ram_avail=None, disk=234.0, cores=6, vendor="nvidia"):
    gpu = None
    if vram_total is not None:
        gpu = {"vendor": vendor, "usable": vendor == "nvidia", "name": "FAKE", "vram_total_mb": vram_total,
               "vram_free_mb": vram_total - vram_used, "driver": "1", "compute_cap": 8.6 if bf16 else 6.1, "bf16": bf16}
    return {"cpu": {"physical_cores": cores, "threads": cores * 2}, "gpu": gpu,
            "ram": {"total_gb": ram, "available_gb": ram if ram_avail is None else ram_avail},
            "disk": {"free_gb": disk}}


class ChooseProfile(unittest.TestCase):
    def test_12gb_gpu_with_bf16_is_gpu_full(self):
        name, _ = P.choose_profile(hw(12288, 2560))  # RTX 3060 with ~2.5 GB already used
        self.assertEqual(name, "gpu-full")
        s = P.profile_settings(name, hw(12288, 2560))
        self.assertEqual((s["model"], s["device"], s["dtype"], s["attn"]), (P.MODEL_17B, "cuda", "bfloat16", "sdpa"))
        self.assertTrue(s["tested"])

    def test_3gb_gpu_without_bf16_falls_to_cpu_not_gpu_small(self):
        # GTX 1050: 3 GB total, Ollama holds most of it
        name, why = P.choose_profile(hw(3072, 2391, bf16=False, ram=15.6, ram_avail=8.0, disk=158, cores=4))
        self.assertEqual(name, "cpu")
        self.assertTrue(any("gpu-small dropped" in r for r in why))
        s = P.profile_settings("cpu", hw(3072, 2391, bf16=False, cores=4))
        self.assertEqual((s["dtype"], s["threads"], s["model"]), ("float32", 3, P.MODEL_06B))
        self.assertFalse(s["tested"])

    def test_3gb_gpu_empty_is_gpu_small_with_float16(self):
        h = hw(3072, 0, bf16=False)
        name, _ = P.choose_profile(h)
        self.assertEqual(name, "gpu-small")
        self.assertEqual(P.profile_settings(name, h)["dtype"], "float16")

    def test_8gb_gpu_is_gpu_small_bf16(self):
        h = hw(8192, 4096)  # only 4 GB free: below the 6 GB gpu-full bar
        name, _ = P.choose_profile(h)
        self.assertEqual(name, "gpu-small")
        self.assertEqual(P.profile_settings(name, h)["dtype"], "bfloat16")

    def test_no_gpu_is_cpu(self):
        name, _ = P.choose_profile(hw(None))
        self.assertEqual(name, "cpu")

    def test_amd_gpu_is_reported_not_crashing(self):
        name, why = P.choose_profile(hw(8192, 0, vendor="amd"))
        self.assertEqual(name, "cpu")
        self.assertTrue(any("not supported" in r for r in why))

    def test_too_little_ram_is_unsupported(self):
        name, why = P.choose_profile(hw(None, ram=8.0, ram_avail=3.0))
        self.assertEqual(name, "unsupported")
        self.assertTrue(any("RAM" in r for r in why))

    def test_too_little_disk_is_unsupported(self):
        name, _ = P.choose_profile(hw(None, disk=5.0))
        self.assertEqual(name, "unsupported")


class RuntimeRecheck(unittest.TestCase):
    def test_unchanged_runs_saved_profile(self):
        h = hw(12288, 2560)
        self.assertEqual(P.resolve_runtime("gpu-full", None, h), ("gpu-full", []))

    def test_gpu_full_drops_to_small_with_message_when_vram_taken(self):
        name, msgs = P.resolve_runtime("gpu-full", None, hw(12288, 9000))  # ~3 GB free
        self.assertEqual(name, "gpu-small")
        self.assertIn("DROPPED", msgs[0])

    def test_never_silently_falls_back_to_cpu(self):
        with self.assertRaises(P.ProfileError) as c:
            P.resolve_runtime("gpu-small", None, hw(3072, 2900, bf16=False))
        self.assertIn("--profile", str(c.exception))

    def test_cpu_refuses_when_ram_gone(self):
        with self.assertRaises(P.ProfileError):
            P.resolve_runtime("cpu", None, hw(None, ram=15.0, ram_avail=2.0))

    def test_override_is_honoured_or_refused_not_swapped(self):
        self.assertEqual(P.resolve_runtime("gpu-full", "cpu", hw(12288, 0))[0], "cpu")
        with self.assertRaises(P.ProfileError):
            P.resolve_runtime("cpu", "gpu-full", hw(None))

    def test_unsupported_refuses(self):
        with self.assertRaises(P.ProfileError):
            P.resolve_runtime("unsupported", None, hw(None, ram_avail=1.0))


if __name__ == "__main__":
    unittest.main()
