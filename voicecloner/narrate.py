"""Script -> narration WAV. One paragraph per generation, 4 seeded takes, best transcript match wins."""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from . import audio, paths, scoring, transcribe
from .profiles import MOODS
from .voices import VoiceStore

SEEDS = [7, 21, 43, 99]
CHECK_BELOW = 0.93


class Chunk:
    def __init__(self, mood: str, lines: List[dict]):
        self.mood = mood
        self.lines = lines  # dicts: index, mood, text, spoken

    @property
    def spoken(self) -> str:
        return " ".join(l["spoken"] for l in self.lines)

    @property
    def words(self) -> int:
        return len(self.spoken.split())


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def plan(raw: str, mood_arg: Optional[str] = None, mixed: str = "ask", max_words: int = 90,
         ask: Optional[Callable[[str], str]] = None) -> List[Chunk]:
    """Split a script into chunks: one mood per chunk, paragraph ends as the split points."""
    parsed = scoring.parse_script(raw)
    if not parsed:
        raise SystemExit("The script is empty.")
    lines: List[dict] = []
    for l in parsed:
        mood = (mood_arg or l.mood or "calm").lower()
        if mood not in MOODS:
            raise SystemExit("unknown mood %r (use: %s)" % (mood, ", ".join(MOODS)))
        pieces = _split_sentences(l.text) if len(l.text.split()) > max_words else [l.text]
        for p in pieces:
            lines.append({"mood": mood, "text": p, "spoken": scoring.spell_numbers(p), "para": l.para})
    for i, l in enumerate(lines):
        l["index"] = i

    moods = []
    for l in lines:
        if l["mood"] not in moods:
            moods.append(l["mood"])
    split_on_mood = False
    if len(moods) > 1:
        choice = mixed
        if choice == "ask":
            if ask is None or not sys.stdin.isatty():
                raise SystemExit("This script mixes moods (%s). Re-run with --mixed split (one take per mood, joined), "
                                 "--mixed first (use %r for all) or --mood X." % (", ".join(moods), moods[0]))
            a = ask("The script mixes moods: %s.\n  [1] use '%s' for the whole script\n  [2] split by mood, generate separately, join\n> "
                    % (", ".join(moods), moods[0])).strip()
            choice = "first" if a == "1" else "split"
        if choice == "first":
            for l in lines:
                l["mood"] = moods[0]
        else:
            split_on_mood = True

    # units = paragraphs (split further where the mood changes, in split mode)
    units: List[List[dict]] = []
    for l in lines:
        if (units and units[-1][-1]["para"] == l["para"] and (not split_on_mood or units[-1][-1]["mood"] == l["mood"])):
            units[-1].append(l)
        else:
            units.append([l])
    chunks: List[Chunk] = []
    for u in units:
        words = sum(len(x["spoken"].split()) for x in u)
        if (chunks and chunks[-1].mood == u[0]["mood"] and chunks[-1].words + words <= max_words
                and all(x["mood"] == chunks[-1].mood for x in u)):
            chunks[-1].lines += u
        else:
            chunks.append(Chunk(u[0]["mood"], list(u)))
    return chunks


def _slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:32] or "script"


class Narrator:
    def __init__(self, prof: Dict, voice: VoiceStore, engine: str = "qwen", log: Callable[[str], None] = print):
        self.prof, self.voice, self.engine_name, self.log = prof, voice, engine, log
        self._engine = None

    def _get_engine(self, mood: str):
        if self.engine_name == "chatterbox":
            from .engine_chatterbox import ChatterboxEngine
            return ChatterboxEngine(self.prof, mood)
        if self._engine is None:
            from .engine_qwen import QwenEngine
            self._engine = QwenEngine(self.prof)
        return self._engine

    def run(self, name: str, raw: str, mood: Optional[str] = None, mixed: str = "ask", takes: int = 4,
            pick: Optional[int] = None, lufs: Optional[float] = None,
            confirm: Optional[Callable[[str], bool]] = None, ask: Optional[Callable[[str], str]] = None) -> Dict:
        max_words = 90 if self.prof["device"] == "cpu" else 160
        chunks = plan(raw, mood, mixed, max_words, ask)
        seeds = SEEDS[: max(1, min(takes, len(SEEDS)))]

        resolved = []
        for c in chunks:
            used, clip, text, note = self.voice.resolve(c.mood)
            resolved.append((used, clip, text, note))
            if note:
                self.log("[mood] " + note)

        self.log("\n--- text that will be spoken (%d chunk%s) ---" % (len(chunks), "" if len(chunks) == 1 else "s"))
        for i, c in enumerate(chunks):
            self.log("[%d] (%s, %d words) %s" % (i + 1, resolved[i][0], c.words, c.spoken))
        self.log("---")
        if confirm and not confirm("Generate %d take(s) per chunk?" % len(seeds)):
            raise SystemExit("Cancelled.")

        key = json.dumps([[c.spoken, resolved[i][1].name, resolved[i][2]] for i, c in enumerate(chunks)] +
                         [self.prof["model"], self.engine_name])
        out = paths.out_dir() / ("%s-%s" % (_slug(name), hashlib.sha1(key.encode()).hexdigest()[:8]))
        out.mkdir(parents=True, exist_ok=True)

        chosen_audio, chunk_info = [], []
        self.progress = [0, len(chunks) * len(seeds)]
        t_all = time.time()
        for ci, c in enumerate(chunks):
            used, clip, ref_text, note = resolved[ci]
            cdir = out / ("chunk%02d" % (ci + 1))
            cdir.mkdir(exist_ok=True)
            takes_info = []
            for seed in seeds:
                wav, meta = cdir / ("s%02d.wav" % seed), cdir / ("s%02d.json" % seed)
                if wav.exists() and meta.exists():
                    info = json.loads(meta.read_text())
                    self.log("[chunk %d] seed %d: already made, skipped" % (ci + 1, seed))
                else:
                    info = self._make_take(c, clip, ref_text, seed, wav, meta, used)
                    if info is None:
                        continue
                takes_info.append(info)
                self.progress[0] += 1
                flag = "" if info["score"] >= CHECK_BELOW else "   <-- CHECK"
                self.log("[chunk %d] seed %2d  score %.3f  %.1fs%s" % (ci + 1, seed, info["score"], info["duration"], flag))
                if info["score"] < CHECK_BELOW:
                    self.log("          heard: " + info["heard"])
            if not takes_info:
                raise SystemExit("No take could be generated for chunk %d." % (ci + 1))
            best = min(takes_info, key=lambda t: (-round(t["score"], 4), t["duration"]))
            sel = next((t for t in takes_info if t["seed"] == pick), best) if pick is not None else best
            if pick is not None and sel is best and pick != best["seed"]:
                self.log("[chunk %d] --pick %s not available, using best seed %d" % (ci + 1, pick, best["seed"]))
            x, sr = audio.read_wav(cdir / ("s%02d.wav" % sel["seed"]))
            chosen_audio.append((x, sr, sel))
            chunk_info.append({"index": ci + 1, "mood": c.mood, "mood_used": used, "borrow_note": note,
                               "chosen_seed": sel["seed"], "chosen_score": sel["score"],
                               "takes": [{k: t[k] for k in ("seed", "score", "duration", "heard")} | {"file": str(cdir / ("s%02d.wav" % t["seed"]))}
                                         for t in takes_info]})

        sr = chosen_audio[0][1]
        joined = audio.join([a[0] for a in chosen_audio], sr)
        final = out / "final.wav"
        audio.finalize(joined, sr, final, lufs)

        # per-line start/end for captions
        lines_out, offset = [], 0.0
        fade = 0.008
        for ci, (x, _sr, sel) in enumerate(chosen_audio):
            dur = len(x) / sr
            spans = scoring.align_lines([l["spoken"] for l in chunks[ci].lines], [tuple(w) for w in sel["words"]], dur)
            for l, (s, e) in zip(chunks[ci].lines, spans):
                lines_out.append({"index": l["index"], "mood": l["mood"], "text": l["text"], "spoken": l["spoken"],
                                  "chunk": ci + 1, "start": round(offset + s, 3), "end": round(offset + e, 3)})
            offset += dur - fade

        result = {"name": name, "engine": self.engine_name, "profile": self.prof["name"], "model": self.prof["model"],
                  "lufs": lufs, "ai_voice": True, "final": str(final), "chunks": chunk_info, "lines": lines_out,
                  "generated_seconds": round(time.time() - t_all, 1)}
        (out / "final.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        self.log("\nFinal : %s\nJSON  : %s\nTakes : %s" % (final, out / "final.json", out))
        result["dir"] = str(out)
        return result

    def _make_take(self, c: Chunk, clip: Path, ref_text: str, seed: int, wav: Path, meta: Path, used: str) -> Optional[Dict]:
        eng = self._get_engine(used)
        n = scoring.max_new_tokens(c.words)
        t0 = time.time()
        try:
            x, sr = eng.generate(c.spoken, str(clip), ref_text, seed, n)
        except Exception as e:  # out of memory etc: say so, keep going
            self.log("[seed %d] FAILED: %s" % (seed, str(e)[:300]))
            return None
        gen_s = time.time() - t0
        raw = Path(str(wav) + ".raw.wav")
        audio.write_wav(raw, x, sr)
        audio.process_take(raw, wav)
        raw.unlink(missing_ok=True)
        dur = len(audio.read_wav(wav)[0]) / 48000
        heard, words = transcribe.transcribe(wav, self.prof, words=True)
        info = {"seed": seed, "score": round(scoring.score(c.spoken, heard), 4), "duration": round(dur, 2),
                "heard": heard, "words": words, "generation_seconds": round(gen_s, 1),
                "realtime_factor": round(gen_s / max(len(x) / sr, 0.01), 2)}
        meta.write_text(json.dumps(info, ensure_ascii=False))
        self.log("[seed %d] generated in %.0fs (%.1fx real time)" % (seed, gen_s, info["realtime_factor"]))
        return info
