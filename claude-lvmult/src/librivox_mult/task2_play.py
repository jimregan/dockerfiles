"""Task 2: speaker spans for plays (speaker-name prefixes instead of quotation marks).

`uv run python -m librivox_mult.task2_play --reading lv7904`

Plays in Gutenberg HTML put each speaker's name in its own short block before the speech, and
stage directions in square brackets. For each Stage 1 block of the text (outside tables):

- a **speaker tag** is a short block (at most MAX_TAG_WORDS words) with no sentence punctuation,
  not all capitals, whose words are capitalised (apart from and/of/the), and which either
  matches a cast role or occurs at least twice as a block;
- **speech** blocks after a tag belong to that speaker, except bracketed `[...]` spans, which are
  stage directions (the cast's "Stage Directions" role when there is one).

A tag resolves to a cast role when its words are a subset or prefix of exactly one role's words
("Carroll" → "Lewis Carroll", "Dee" → "Tweedle Dee"). Ambiguous or unlisted tags ("Queen", "King",
"Both Queens", "Jury") keep the tag as their name with role OTHER, so the voice matching
(`task2_voice`) can show whose voice they are.

Writes `/out/task2/play/<text>.json`: `{spans: [{start, end, kind: speech|direction|tag, role,
name}]}` with Stage 1 character offsets. `task2_turns` uses these spans in place of quotes.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

from librivox_mult.task2_label import _sub, _toks

OUT = Path("/out")
MAX_TAG_WORDS = 5
LOWER_OK = {"and", "of", "the", "de", "von"}
DIRECTIONS = re.compile(r"\[[^\]]*\]?")


def tag_shape(s: str) -> bool:
    words = s.split()
    if not words or len(words) > MAX_TAG_WORDS or s.isupper() or s.startswith("[") or re.search(r"image|illustration", s, re.I):
        return False
    if re.search(r"[.!?,;:“”\"’]$", s) or re.search(r"[!?;:]", s):
        return False
    return all(w[:1].isupper() or w.lower() in LOWER_OK for w in words)


def resolve(tag: str, roles: list[str]) -> str | None:
    """Exact match, else whole-word subset, else prefix ("Carroll", "Cat", "Dum"); a tag naming
    several speakers ("March Hare and Hatter") resolves to nothing."""
    if re.search(r"\band\b|\bboth\b|\ball\b|everybody", tag, re.I):
        return None
    exact = [r for r in roles if r.lower() == tag.lower()]
    if exact:
        return exact[0]
    tt = _toks(tag)
    for match in (lambda a, b: set(a) <= set(b), _sub):
        hits = [r for r in roles if tt and match(tt, _toks(r))]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def parse(d1: dict, roles: list[str]) -> list[dict]:
    T = d1["text"]
    blocks = [b for b in d1["blocks"] if "/table" not in (b.get("html") or "") and b["kind"] != "heading"]
    texts = [T[b["char_start"]:b["char_end"]].strip() for b in blocks]
    counts = collections.Counter(t for t in texts if tag_shape(t))
    direction_role = next((r for r in roles if "direction" in r.lower()), "Stage Directions")
    spans, speaker, started = [], None, False
    for b, t in zip(blocks, texts):
        if tag_shape(t) and (resolve(t, roles) or counts[t] >= 2):
            role = resolve(t, roles)
            speaker = {"role": role or "OTHER", "name": t}
            started = True
            spans.append({"start": b["char_start"], "end": b["char_end"], "kind": "tag", "role": None, "name": t})
            continue
        if not started:
            continue
        pos = b["char_start"]
        for m in DIRECTIONS.finditer(T, b["char_start"], b["char_end"]):
            if m.start() > pos and T[pos:m.start()].strip() and speaker:
                spans.append({"start": pos, "end": m.start(), "kind": "speech", **speaker})
            spans.append({"start": m.start(), "end": min(m.end(), b["char_end"]), "kind": "direction",
                          "role": direction_role, "name": "stage directions"})
            pos = min(m.end(), b["char_end"])
        if pos < b["char_end"] and T[pos:b["char_end"]].strip():
            if speaker:
                spans.append({"start": pos, "end": b["char_end"], "kind": "speech", **speaker})
    return spans


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", action="append", required=True)
    a = ap.parse_args(argv)
    inv = {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}
    for rid in a.reading:
        r = inv[rid]
        roles = [x.strip() for c in r.get("cast") or [] for x in c["roles"]]
        for t in r["texts"]:
            d1 = json.load(gzip.open(OUT / "stage1" / f"{t}.json.gz", "rt"))
            spans = parse(d1, roles)
            dst = OUT / "task2" / "play" / f"{t}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps({"text": t, "reading_id": rid, "spans": spans}, ensure_ascii=False))
            kinds = collections.Counter(s["kind"] for s in spans)
            names = collections.Counter((s["name"], s["role"]) for s in spans if s["kind"] == "speech")
            print(dst, dict(kinds), "unresolved:", sorted({n for (n, r), _ in names.items() if r == "OTHER"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
