"""Runs INSIDE the separate Chatterbox venv (Python 3.11). Reads a JSON job, writes a WAV.

Usage: python -m voicecloner.chatterbox_runner job.json
UNTESTED: written from the Chatterbox API, not yet run on any machine.
"""
import json
import sys


def main() -> None:
    job = json.load(open(sys.argv[1]))
    import torch
    import torchaudio
    from chatterbox.tts import ChatterboxTTS

    torch.manual_seed(job["seed"])
    model = ChatterboxTTS.from_pretrained(device=job.get("device", "cpu"))
    wav = model.generate(job["text"], audio_prompt_path=job["ref_wav"],
                         exaggeration=job["exaggeration"], cfg_weight=job["cfg"])
    torchaudio.save(job["out"], wav.cpu(), model.sr)


if __name__ == "__main__":
    main()
