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

    def _prompt(self, ref_wav: str, ref_text: str):
        key = ref_wav
        if key not in self._prompts:
            fn = getattr(self.model, "create_voice_clone_prompt", None)
            self._prompts[key] = fn(ref_audio=ref_wav, ref_text=ref_text) if fn else None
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
            kw.update(ref_audio=ref_wav, ref_text=ref_text)
        with torch.inference_mode():
            wavs, sr = self.model.generate_voice_clone(**kw)
        w = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
        if hasattr(w, "detach"):
            w = w.detach().float().cpu().numpy()
        return np.asarray(w, dtype="float32").reshape(-1), int(sr)
