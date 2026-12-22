"""Task 2: compare quote labels with LitBank's quotation attribution (Jim's pastes).

`uv run python -m librivox_mult.task2_litbank`

Reads `/out/review/task2/litbank/<name>.tsv` (LitBank `QUOTE` and `ATTRIB` lines) for each
(name, Gutenberg text) in TEXTS. Each LitBank quote is matched to our top-level quote with the
same letters (`partial_ratio` on letters only); the match is written to
`litbank_quote_map.tsv`, attached to every label file as `"litbank": {qid, speaker}`, and
scored: a label counts as right when its role or free-text name shares a word with LitBank's
speaker (after dropping the entity index and titles), or both are the narrator ("I").
"""
from __future__ import annotations

import glob
import gzip
import json
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz

OUT = Path("/out")
LB = OUT / "review" / "task2" / "litbank"
TEXTS = {"wuthering_heights": "pg768", "treasure_island": "pg120", "secret_garden": "pg17396", "dracula": "pg345"}
PROVIDERS = ("claude", "local-p1", "local-p2")
NARRATORS = {"pg768": {"mr lockwood", "lockwood"}, "pg120": {"jim hawkins", "jim"}, "pg17396": set()}
# LitBank entity name -> words our labels use for the same person (checked by hand in the text)
ALIASES = {
    "pg120": {"the old sea-dog": {"captain", "bones"}},
    "pg345": {"a cheery-looking elderly woman": {"woman", "landlady", "lady"}, "jonathan harker": {"harker", "jonathan"}},
    "pg17396": {"the first man who came in": {"large", "mcgrew"}, "fair boy officer": {"officer"}},
}
STOP = {"mr", "mrs", "miss", "the", "a", "who", "came", "in", "first", "of"}


def norm(t: str) -> str:
    return re.sub(r"[^a-z]", "", t.lower())


def words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP}


def correct(lb: str, role: str | None, name: str | None, tid: str) -> bool:
    ent = re.sub(r"-\d+$", "", lb).replace("_", " ").lower()
    lbw = words(ent) | ALIASES.get(tid, {}).get(ent, set())
    if lb.startswith("I-"):
        return (role or "").lower() in NARRATORS.get(tid, set()) | {"narrator"} or bool(words(role or "") & {"lockwood", "hawkins"})
    return bool(lbw & (words(role or "") | words(name or "")))


def main(argv: list[str] | None = None) -> int:
    rows = ["text\tlitbank_qid\tlitbank_speaker\tquote_idx\tchar_start\tchar_end\tmatch\tour_text"]
    per = {}
    for name, tid in TEXTS.items():
        f = LB / f"{name}.tsv"
        if not f.exists():
            continue
        lines = f.read_text().splitlines()
        Q = {ln.split("\t")[1]: ln.split("\t")[6] for ln in lines if ln.startswith("QUOTE")}
        A = {ln.split("\t")[1]: ln.split("\t")[2] for ln in lines if ln.startswith("ATTRIB")}
        d = json.load(gzip.open(OUT / "stage1" / f"{tid}.json.gz", "rt"))
        T = d["text"]
        quotes = [(i, q) for i, q in enumerate(d["quotes"]) if q["level"] == 0 and q["start"] < 60000]
        m = {}
        for qid, txt in Q.items():
            i, q = max(quotes, key=lambda x: fuzz.partial_ratio(norm(txt), norm(T[x[1]["start"]:x[1]["end"]])))
            sc = fuzz.partial_ratio(norm(txt), norm(T[q["start"]:q["end"]]))
            m[i] = (qid, A.get(qid, ""))
            rows.append(f"{tid}\t{qid}\t{A.get(qid, '')}\t{i}\t{q['start']}\t{q['end']}\t{sc:.0f}\t{T[q['start']:q['end']][:60]!r}")
        score = {p: [0, 0] for p in PROVIDERS}
        for p in PROVIDERS:
            seen = set()
            for fn in glob.glob(str(OUT / "task2" / "labels" / p / f"{tid}-d*.json")):
                lab = json.load(open(fn))
                changed = False
                for q in lab["quotes"]:
                    if q["quote"] in m:
                        q["litbank"] = {"qid": m[q["quote"]][0], "speaker": m[q["quote"]][1]}
                        changed = True
                        if q["quote"] not in seen:
                            seen.add(q["quote"])
                            score[p][0] += correct(m[q["quote"]][1], q.get("role"), q.get("name") or q.get("other_name"), tid)
                            score[p][1] += 1
                if changed:
                    Path(fn).write_text(json.dumps(lab, ensure_ascii=False, indent=1))
        per[name] = score
        print(name, {p: f"{a}/{b}" for p, (a, b) in score.items()})
    (LB / "litbank_quote_map.tsv").write_text("\n".join(rows) + "\n")
    (LB / "scores.json").write_text(json.dumps(per, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
