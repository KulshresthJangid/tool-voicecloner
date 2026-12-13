"""Reference-clip store. One clip per mood, never overwritten (new takes get new files)."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import paths
from .profiles import MOOD_BORROW, MOODS


class VoiceStore:
    def __init__(self, name: str = "me"):
        self.name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        self.root = paths.voices_dir() / self.name
        self.clips = self.root / "clips"
        self.clips.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "voice.json"
        self.meta: Dict = json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {"moods": {}, "history": []}

    def _save(self) -> None:
        self.meta_path.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))

    def add_clip(self, mood: str, src_wav, text: str) -> Path:
        """Copy `src_wav` in as the active clip for `mood`. Earlier clips stay on disk."""
        if mood not in MOODS:
            raise ValueError("mood must be one of %s" % ", ".join(MOODS))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dst = self.clips / ("%s-%s.wav" % (mood, stamp))
        n = 1
        while dst.exists():
            dst = self.clips / ("%s-%s-%d.wav" % (mood, stamp, n))
            n += 1
        shutil.copy2(str(src_wav), str(dst))
        rel = dst.name
        self.meta["moods"][mood] = {"file": rel, "text": text.strip()}
        self.meta["history"].append({"mood": mood, "file": rel, "text": text.strip(), "at": stamp})
        self._save()
        return dst

    def available(self) -> List[str]:
        return [m for m in MOODS if m in self.meta["moods"]]

    def resolve(self, mood: Optional[str]) -> Tuple[str, Path, str, Optional[str]]:
        """Return (mood_used, clip_path, transcript, note). A missing mood borrows, and says so."""
        have = self.available()
        if not have:
            raise RuntimeError("No reference clips for voice %r. Run `python vc.py record` first." % self.name)
        want = (mood or "calm").lower()
        note = None
        use = want
        if want not in have:
            b = MOOD_BORROW.get(want)
            if b and b in have:
                use, note = b, "mood %r has no clip: borrowing %r" % (want, b)
            elif want in MOODS:
                use = "calm" if "calm" in have else have[0]
                note = "mood %r has no clip: using %r instead" % (want, use)
            else:
                raise RuntimeError("unknown mood %r (use: %s)" % (want, ", ".join(MOODS)))
        m = self.meta["moods"][use]
        return use, self.clips / m["file"], m["text"], note

    def import_dir(self, folder) -> List[str]:
        """Import clips from a folder with a text.json (e.g. voice/natural_refs/). Returns messages."""
        folder = Path(folder)
        tj = folder / "text.json"
        if not tj.exists():
            raise RuntimeError("no text.json in %s" % folder)
        texts = json.loads(tj.read_text())
        msgs = []
        for wav in sorted(folder.glob("*.wav")):
            stem = wav.stem.lower()
            mood = next((m for m in MOODS if m in stem), None)
            entry = texts.get(wav.name) or texts.get(wav.stem) or texts.get(mood or "")
            if isinstance(entry, dict):
                entry = entry.get("text") or entry.get("transcript")
            if not mood or not entry:
                msgs.append("skipped %s (could not match a mood and transcript)" % wav.name)
                continue
            self.add_clip(mood, wav, str(entry))
            msgs.append("imported %s as %s" % (wav.name, mood))
        return msgs

    def status(self) -> List[str]:
        out = []
        for m in MOODS:
            if m in self.meta["moods"]:
                out.append("%-8s clip: %s" % (m, self.meta["moods"][m]["file"]))
            else:
                b = MOOD_BORROW.get(m)
                out.append("%-8s (none)%s" % (m, " -> borrows %s" % b if b else ""))
        return out
