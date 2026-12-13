"""Qwen3-TTS voice-clone engine. Mood comes from the reference clip, not from an instruction."""
from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np

from . import paths


class QwenEngine:
    name = "qwen"

    def __init__(self, prof: Dict):
        self.prof = prof
        self.model = None
        self._prompts: Dict[str, object] = {}

    def load(self) -> None:
        if self.model is not None:
            return
        os.environ.setdefault("HF_HOME", str(paths.hf_home()))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from qwen_tts import Qwen3TTSModel

        p = self.prof
        if p["device"] == "cpu":
            torch.set_num_threads(p.get("threads", 1))
        dtype = getattr(torch, p["dtype"])
        kw = dict(device_map="cuda:0" if p["device"] == "cuda" else "cpu", attn_implementation=p["attn"])
        try:
            self.model = Qwen3TTSModel.from_pretrained(p["model"], dtype=dtype, **kw)
        except TypeError:
            self.model = Qwen3TTSModel.from_pretrained(p["model"], torch_dtype=dtype, **kw)

    def mode(self) -> str:
        """'xvector' (speaker embedding only: stable, intelligible) or 'icl' (reference codes + text:
        closer match on a big GPU, but babbles/loops on the CPU 0.6B model and OOMs on 3 GB). Override with VC_CLONE_MODE."""
        m = os.environ.get("VC_CLONE_MODE", "").strip().lower()
        if m in ("xvector", "icl"):
            return m
        # ICL needs the 1.7B model on a big GPU: it babbles on CPU and runs out of memory on 3 GB cards.
        return "icl" if self.prof.get("name") == "gpu-full" else "xvector"

    def _trimmed_ref(self, ref_wav: str) -> str:
        """Copy of the reference with leading/trailing silence removed and long pauses capped."""
        from . import audio
        out = paths.home() / "cache" / ("ref_" + str(abs(hash(ref_wav))) + "_" + os.path.basename(ref_wav))
        if not out.exists():
            x, sr = audio.read_wav(ref_wav)
            audio.write_wav(out, audio.trim_and_cap(x, sr, cap=0.3), sr)
        return str(out)

    def _prompt(self, ref_wav: str, ref_text: str):
        key = (ref_wav, self.mode())
        if key not in self._prompts:
            fn = getattr(self.model, "create_voice_clone_prompt", None)
            ref = self._trimmed_ref(ref_wav)
            if not fn:
                self._prompts[key] = None
            elif self.mode() == "xvector":
                self._prompts[key] = fn(ref_audio=ref, ref_text=None, x_vector_only_mode=True)
            else:
                self._prompts[key] = fn(ref_audio=ref, ref_text=ref_text)
        return self._prompts[key]

    def generate(self, text: str, ref_wav: str, ref_text: str, seed: int, max_new_tokens: int) -> Tuple[np.ndarray, int]:
        import torch
        self.load()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        prompt = self._prompt(ref_wav, ref_text)
        kw = dict(text=text, language="English", max_new_tokens=max_new_tokens)
        if prompt is not None:
            kw["voice_clone_prompt"] = prompt
        else:
            kw.update(ref_audio=self._trimmed_ref(ref_wav), ref_text=ref_text)
        with torch.inference_mode():
            wavs, sr = self.model.generate_voice_clone(**kw)
        w = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        if hasattr(w, "detach"):
            w = w.detach().float().cpu().numpy()
        return np.asarray(w, dtype="float32").reshape(-1), int(sr)
