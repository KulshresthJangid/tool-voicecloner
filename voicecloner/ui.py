"""Local web UI (Gradio), bound to 127.0.0.1 only. No telemetry, no share link."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from . import audio, doctor, narrate, paths, profiles, runtime, scoring, transcribe  # noqa: E402
from .voices import VoiceStore  # noqa: E402


def launch(profile_override: Optional[str], voice_name: str, port: int, engine: str = "qwen") -> None:
    import gradio as gr

    name, prof, _hw = runtime.load_profile(profile_override)
    runtime.be_polite(prof)
    voice = VoiceStore(voice_name)
    narrator = narrate.Narrator(prof, voice, engine)
    moods = profiles.MOODS

    def voice_status() -> str:
        return "\n".join(voice.status())

    def analyze(src):
        if not src:
            return "Record or upload a clip first.", ""
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "c.wav"
            audio.to_wav(src, wav)
            x, sr = audio.read_wav(wav)
            rep = audio.analyze_clip(x, sr)
            heard, _ = transcribe.transcribe(wav, prof)
        lines = ["Length %.1fs, peak %.1f dB, noise floor %.0f dB" % (rep["duration"], rep["peak_db"], rep["noise_floor_db"])]
        lines += ["WARNING: " + w for w in rep["warnings"]] or ["Level, length and noise look fine."]
        return "\n".join(lines), heard

    def save_clip(mood, src, text, is_mine):
        if not is_mine:
            return "Tick the box: this must be your voice (or someone who gave you permission).", voice_status()
        if not src or not text.strip():
            return "Need a clip and its word-for-word transcript.", voice_status()
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "c.wav"
            audio.to_wav(src, wav)
            dst = voice.add_clip(mood, wav, text)
        paths.consent_json().write_text(json.dumps({"confirmed": True, "via": "ui", "at": time.strftime("%FT%T")}))
        return "Saved %s" % dst.name, voice_status()

    def preview(script, mood):
        try:
            chunks = narrate.plan(script, None if mood == "(from script)" else mood, "split",
                                  90 if prof["device"] == "cpu" else 160)
        except SystemExit as e:
            return str(e)
        out = []
        for i, c in enumerate(chunks):
            used, _clip, _t, note = voice.resolve(c.mood)
            out.append("[%d] mood %s%s\n%s" % (i + 1, used, " (%s)" % note if note else "", c.spoken))
        return "\n\n".join(out)

    def generate(script, mood, takes, lufs14, pick, is_mine):
        empty = [None] * 4
        if not (paths.consent_json().exists() or is_mine):
            yield ("Tick the box first: the reference voice must be yours or you need permission.", None, None, *empty)
            return
        paths.consent_json().write_text(json.dumps({"confirmed": True, "via": "ui", "at": time.strftime("%FT%T")}))
        log: List[str] = []
        box = {}

        def work():
            try:
                box["r"] = narrator.run("ui", script, None if mood == "(from script)" else mood, "split", int(takes),
                                        None if pick == "best" else int(pick), -14.0 if lufs14 else None,
                                        None, None)
            except SystemExit as e:
                box["err"] = str(e)
            except Exception as e:
                box["err"] = "%s: %s" % (type(e).__name__, e)

        narrator.log = log.append
        t = threading.Thread(target=work, daemon=True)
        t.start()
        while t.is_alive():
            yield ("\n".join(log) + "\n... working (CPU takes minutes)", None, None, *empty)
            time.sleep(2)
        if "err" in box:
            yield ("\n".join(log) + "\nERROR: " + box["err"], None, None, *empty)
            return
        r = box["r"]
        c1 = r["chunks"][0]["takes"]
        slots = [t["file"] for t in c1] + [None] * (4 - len(c1))
        yield ("\n".join(log), r["final"], str(Path(r["dir"]) / "final.json"), *slots[:4])

    with gr.Blocks(title="voicecloner") as demo:
        gr.Markdown("# voicecloner\nLocal only. Profile **%s** (%s). Output files are tagged `AI voice`: label published audio as AI-generated."
                    % (name, profile_label(name)))
        mine = gr.Checkbox(label="This voice is mine (or the speaker gave me permission)", value=paths.consent_json().exists())
        with gr.Tab("1. Record your voice"):
            gr.Markdown("About 10 seconds of NATURAL talking, not reading. Try: *tell me what you did today*. One clip per mood.")
            mood_in = gr.Dropdown(moods, value="calm", label="Mood of this clip")
            clip = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Clip")
            b_an = gr.Button("Check clip and transcribe")
            rep = gr.Textbox(label="Quality check", lines=3)
            txt = gr.Textbox(label="Transcript (fix it so it is word for word, including uhs)", lines=3)
            b_save = gr.Button("Save as this mood's clip", variant="primary")
            msg = gr.Textbox(label="Saved", lines=1)
            status = gr.Textbox(label="Your moods (missing ones borrow)", value=voice_status(), lines=6)
            b_an.click(analyze, clip, [rep, txt])
            b_save.click(save_clip, [mood_in, clip, txt, mine], [msg, status])
        with gr.Tab("2. Narrate"):
            script = gr.Textbox(label="Script (plain text, or `VO [calm]: text` per line)", lines=8)
            with gr.Row():
                mood = gr.Dropdown(["(from script)"] + moods, value="(from script)", label="Mood")
                takes = gr.Slider(1, 4, value=4 if prof["device"] != "cpu" else 2, step=1, label="Takes (seeds 7, 21, 43, 99)")
                pick = gr.Dropdown(["best", "7", "21", "43", "99"], value="best", label="Use take")
                lufs = gr.Checkbox(label="Finished export (-14 LUFS)")
            b_pre = gr.Button("Show the text that will be spoken")
            spoken = gr.Textbox(label="Spoken text (numbers spelled out)", lines=4)
            b_gen = gr.Button("Generate (re-run with another 'Use take' to switch instantly)", variant="primary")
            log = gr.Textbox(label="Progress and scores (CHECK = transcript did not match)", lines=8)
            final = gr.Audio(label="Final narration", type="filepath")
            js = gr.File(label="JSON with chosen seed, scores, line timings")
            tk = [gr.Audio(label="Take %d" % (i + 1), type="filepath") for i in range(4)]
            b_pre.click(preview, [script, mood], spoken)
            b_gen.click(generate, [script, mood, takes, lufs, pick, mine], [log, final, js] + tk)
        with gr.Tab("Hardware"):
            b_hw = gr.Button("Run doctor")
            hw_out = gr.Textbox(lines=22, label="doctor")

            def run_doctor():
                hw = doctor.snapshot()
                n, why = profiles.choose_profile(hw)
                return doctor.report(hw, n, why)
            b_hw.click(run_doctor, None, hw_out)

    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=port, share=False,
                                                   inbrowser=False, show_api=False)


def profile_label(name: str) -> str:
    return "tested" if profiles.PROFILES[name]["tested"] else runtime.benchmark_label(name)
