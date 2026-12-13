"""Script parsing, number spelling, take scoring and caption alignment. Standard library only."""
from __future__ import annotations

import difflib
import re
from typing import List, Optional, Sequence, Tuple

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = [(10 ** 9, "billion"), (10 ** 6, "million"), (10 ** 3, "thousand")]


def _below100(n: int) -> str:
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] + ("-" + ONES[o] if o else "")


def _below1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = []
    if h:
        parts.append(ONES[h] + " hundred")
    if r:
        parts.append(_below100(r))
    return " ".join(parts)


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 100:
        return _below100(n)
    parts = []
    for size, name in SCALES:
        if n >= size:
            parts.append(_below1000(n // size) + " " + name)
            n %= size
    if n:
        parts.append(_below1000(n))
    return " ".join(parts)


def pair_style(n: int) -> str:
    """1050 -> 'ten fifty', 1999 -> 'nineteen ninety-nine', 1900 -> 'nineteen hundred', 1005 -> 'ten oh five'."""
    hi, lo = divmod(n, 100)
    if lo == 0:
        return _below100(hi) + " hundred"
    lo_w = "oh " + ONES[lo] if lo < 10 else _below100(lo)
    return _below100(hi) + " " + lo_w


def _int_words(n: int, style: str) -> str:
    if style == "auto" and 1000 <= n <= 9999 and n % 1000 != 0 and not (2000 <= n <= 2009):
        return pair_style(n)
    return cardinal(n)


def _ordinal(n: int) -> str:
    w = cardinal(n)
    last = re.split(r"([ -])", w)
    irregular = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                 "nine": "ninth", "twelve": "twelfth"}
    word = last[-1]
    if word in irregular:
        last[-1] = irregular[word]
    elif word.endswith("y"):
        last[-1] = word[:-1] + "ieth"
    else:
        last[-1] = word + "th"
    return "".join(last)


_NUM = re.compile(r"(?<![\w.])(\d[\d,]*)(?:\.(\d+))?(st|nd|rd|th|%)?(?![\w])")


def spell_numbers(text: str, style: str = "auto") -> str:
    """Spell digits as words so the TTS reads them right. style: 'auto' (year/pair style) or 'cardinal'."""
    def repl(m: "re.Match[str]") -> str:
        whole, frac, suffix = m.group(1).replace(",", ""), m.group(2), m.group(3)
        if len(whole) > 1 and whole.startswith("0") and not frac:
            return " ".join(ONES[int(c)] for c in whole)
        n = int(whole)
        if suffix in ("st", "nd", "rd", "th"):
            return _ordinal(n)
        out = _int_words(n, style)
        if frac:
            out += " point " + " ".join(ONES[int(c)] for c in frac)
        if suffix == "%":
            out += " percent"
        return out
    return _NUM.sub(repl, text)


def norm_words(text: str, style: str = "auto") -> List[str]:
    t = spell_numbers(text, style).lower().replace("-", " ").replace("&", " and ")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def score(spoken: str, heard: str) -> float:
    """difflib ratio on words; numbers normalised both ways (pair-style and cardinal), best wins."""
    ref = norm_words(spoken, "auto")
    best = 0.0
    for style in ("auto", "cardinal"):
        hyp = norm_words(heard, style)
        ref_s = norm_words(spoken, style)
        best = max(best, difflib.SequenceMatcher(None, ref_s, hyp, autojunk=False).ratio())
    if not ref:
        return 0.0
    return best


# ---------- script format ----------

_VO = re.compile(r"^\s*VO\s*(?:\[\s*([A-Za-z]+)\s*\])?\s*:\s*(.*)$", re.I)


class Line:
    def __init__(self, text: str, mood: Optional[str] = None, para: int = 0):
        self.text, self.mood, self.para = text, mood, para

    def __repr__(self) -> str:
        return "Line(%r, %r, para=%d)" % (self.text, self.mood, self.para)


def parse_script(raw: str) -> List[Line]:
    """`VO [mood]: text` per line, or plain text. Blank lines separate paragraphs."""
    lines: List[Line] = []
    para = 0
    pending_blank = False
    for row in raw.splitlines():
        if not row.strip():
            pending_blank = True
            continue
        if row.lstrip().startswith("#"):
            continue
        if pending_blank and lines:
            para += 1
        pending_blank = False
        m = _VO.match(row)
        if m:
            mood = m.group(1).lower() if m.group(1) else None
            text = m.group(2).strip()
        else:
            mood, text = None, row.strip()
        if text:
            lines.append(Line(text, mood, para))
    return lines


def max_new_tokens(words: int) -> int:
    return int(12 * (4 + 0.6 * words) * 1.7)


# ---------- caption alignment ----------

def align_lines(line_texts: Sequence[str], words: Sequence[Tuple[str, float, float]], total: float
                ) -> List[Tuple[float, float]]:
    """Map each script line to (start, end) seconds using word timestamps from the transcript."""
    ref: List[Tuple[str, int]] = []
    for i, t in enumerate(line_texts):
        for w in norm_words(t):
            ref.append((w, i))
    hyp: List[Tuple[str, float, float]] = []
    for w, s, e in words:
        for tok in norm_words(w):
            hyp.append((tok, s, e))
    first = {}  # line -> start
    last = {}   # line -> end
    sm = difflib.SequenceMatcher(None, [r[0] for r in ref], [h[0] for h in hyp], autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            li = ref[a + k][1]
            s, e = hyp[b + k][1], hyp[b + k][2]
            first[li] = min(first.get(li, s), s)
            last[li] = max(last.get(li, e), e)
    n = len(line_texts)
    counts = [max(1, len(norm_words(t))) for t in line_texts]
    out: List[List[Optional[float]]] = [[first.get(i), last.get(i)] for i in range(n)]
    cum = 0
    prop = []
    for c in counts:
        prop.append((total * cum / sum(counts), total * (cum + c) / sum(counts)))
        cum += c
    for i in range(n):
        if out[i][0] is None:
            prev_end = out[i - 1][1] if i > 0 and out[i - 1][1] is not None else None
            out[i][0] = prev_end if prev_end is not None else prop[i][0]
        if out[i][1] is None:
            nxt = next((out[j][0] for j in range(i + 1, n) if first.get(j) is not None), None)
            out[i][1] = nxt if nxt is not None else prop[i][1]
    res: List[Tuple[float, float]] = []
    prev = 0.0
    for s, e in out:
        s = max(float(s), prev)
        e = max(float(e), s)
        res.append((round(s, 3), round(e, 3)))
        prev = e
    return res
