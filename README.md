# voicecloner

Record your own voice once, type a script, get a clean narration WAV in your voice.
Free and local: nothing is uploaded, no telemetry, no share links. Built on Qwen3-TTS (Apache-2.0 per its model card).

> **Use only your own voice, or a voice whose owner gave you permission.** You confirm this on first run.
> Every output file carries `AI voice` in its metadata. **Audio you publish needs an AI label.**

## Install (5 minutes of typing, then downloads)

```bash
git clone git@github.com:KulshresthJangid/tool-voicecloner.git && cd tool-voicecloner
python3 vc.py doctor          # checks GPU/RAM/disk, picks a profile, saves data/hardware.json
python3 vc.py setup           # asks before downloading (0.6B ~2.5 GB, 1.7B ~4.3 GB)
```

Works with any Python 3.8+ to start; `setup` fetches its own Python 3.12 via `uv` (no root, nothing system-wide).
Put everything on a big disk with `VOICECLONER_HOME=/path/to/disk/voicecloner` (venv, models, clips, outputs).

| Profile | When | Model | Status |
|---|---|---|---|
| `gpu-full` | NVIDIA, >= 6 GB free VRAM, bfloat16 | Qwen3-TTS 1.7B, cuda | tested on RTX 3060 (original setup) |
| `gpu-small` | NVIDIA, less VRAM | 0.6B, cuda | UNTESTED |
| `cpu` | no usable GPU, >= 6 GB free RAM, >= 8 GB disk | 0.6B, cpu float32 | see `data/benchmark.json` |

Free VRAM/RAM is re-checked at the start of every command. The tool never stops another process
and never silently falls back to CPU (`--profile cpu` is explicit). Run `python3 vc.py benchmark` to measure your machine.

## Use

```bash
python3 vc.py record                       # ~10 s of natural talking per mood (calm, warm, tired); confirm the transcript
python3 vc.py record --import voice/natural_refs     # or import clips + text.json
python3 vc.py say "Hello, this is my voice."          # or: say script.md  (lines: VO [calm]: text)
python3 vc.py say script.md --lufs -14 --takes 2      # finished export, fewer takes (faster on CPU)
python3 vc.py ui                           # browser page on 127.0.0.1:7860 (record, narrate, listen, export)
```

On a headless server, use `ui` and open it through an SSH tunnel: `ssh -L 7860:127.0.0.1:7860 server`.
The browser records with your laptop's mic.

Output is in `data/out/<name>-<hash>/`: `final.wav`, every take (`chunkNN/sNN.wav`), and `final.json` with the chosen
seed, score and start/end time per line (for captions). A take scoring under 0.93 prints `CHECK` with what was heard.
**A transcript match is not a quality check: listen to the takes.** Pick another with `--pick 21`.

Mood comes from the reference clip (Qwen takes no emotion instruction). Missing moods borrow:
serious -> calm, excited and funny -> warm. Optional `--engine chatterbox` (separate venv, `setup --engine chatterbox`, UNTESTED).

## Web app + API for other people (optional)

```bash
python3 vc.py keys add alice        # prints a key once; each key gets its own private voice
python3 vc.py serve --port 7870     # web UI at /, API guide at /guide, API under /api/v1 (127.0.0.1 only)
```

Put nginx in front (`deploy/nginx-voicecloner.conf`) and run it under systemd (`deploy/voicecloner.service`: lowest
priority, memory cap). Everything needs a key; one job runs at a time, others queue. The in-app page `/guide` has curl,
Python and JavaScript examples for every endpoint. `VC_MOCK=1 python3 vc.py serve` runs the UI with fake tone audio, no model.

## Test


```bash
python3 -m unittest discover -s tests          # API tests need: pip install fastapi httpx python-multipart numpy soundfile
```

Before publishing this tool for others, re-check the Qwen3-TTS (Apache-2.0) and Chatterbox (MIT) model pages.
