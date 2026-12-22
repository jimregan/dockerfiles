"""Task 2: listening page for turns where the text label and the nearest voice disagree.

`uv run python -m librivox_mult.task2_voice_review [--per-reading 15] [--narration 5]`

From `/out/task2/voice/*/*.json`, takes per reading the PER quote turns with the largest margin
(nearest-voice similarity minus own-voice similarity) and NARR narration turns. Each row has
a clip of the turn and an example clip of both voices (the most typical turn of each key), so
the turn can be compared with "what the text says" and "what it sounds like". Writes
`/out/review/task2/voice_review/index.html` and `clips/`; the page shares the export and
keyboard controls of the quote review page.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import html
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("/out")
DST = OUT / "review" / "task2" / "voice_review"
MAX_CLIP = 8.0


def cut(src: str, t0: float, t1: float, name: str) -> str:
    t1 = min(t1, t0 + MAX_CLIP)
    dst = DST / "clips" / name
    if not dst.exists():
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{max(0, t0 - 0.2):.2f}", "-t",
                        f"{t1 - t0 + 0.4:.2f}", "-i", src, "-ac", "1", "-b:a", "64k", str(dst)], check=True)
    return f"clips/{name}"


def reviewed(rid: str, x: dict, _cache: dict = {}) -> bool:
    """Turns Jim has already reviewed (voice_review_marks.tsv, ids rid/section/start) are left out."""
    if "marks" not in _cache:
        p = OUT / "review" / "task2" / "voice_review_marks.tsv"
        marks = set()
        if p.exists():
            for ln in p.read_text().splitlines():
                f = ln.split("\t")[0].split("/")
                if len(f) == 3:
                    try:
                        marks.add((f[0], f[1], round(float(f[2]), 1)))
                    except ValueError:
                        pass
        _cache["marks"] = marks
    return (rid, x["section"], round(x["start"], 1)) in _cache["marks"]


def all_labels(text: str, cache: dict) -> dict:
    """quote index -> {provider: "role (name)"} for every labelling run (Claude and both local passes)."""
    if text not in cache:
        lab = OUT / "task2" / "labels"
        out: dict = {}
        for d in sorted(x for x in lab.iterdir() if x.is_dir() and x.name not in ("requests", "batches") and not x.name.endswith("_v0")):
            for f in d.glob(f"{text}-d*.json"):
                for q in json.loads(f.read_text())["quotes"]:
                    nm = q.get("name") or q.get("other_name") or ""
                    out.setdefault(q["quote"], {})[d.name] = (q.get("role") or q.get("speaker") or "?") + (f" ({nm})" if nm and nm != q.get("role") else "")
        cache[text] = out
    return cache[text]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-reading", type=int, default=15)
    ap.add_argument("--narration", type=int, default=5)
    a = ap.parse_args(argv)
    inv = {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}
    (DST / "clips").mkdir(parents=True, exist_ok=True)
    rows = []
    lab_cache: dict = {}
    for f in sorted((OUT / "task2" / "voice").glob("*/*.json")):
        res = json.loads(f.read_text())
        rid, work = res["reading_id"], res["work"]
        r = inv[rid]
        paths = {s["section"]: s["path"] for s in r["sections"]}
        sups = {}
        with gzip.open(OUT / "stage8" / work / rid / "supervisions_S.jsonl.gz", "rt") as fh:
            for line in fh:
                s = json.loads(line)
                sups[s["id"]] = s["text"]
        names = collections.defaultdict(set)
        for c in r.get("cast") or []:
            key = "+".join(f"librivox:{x['id']}" if x["id"] else x["name"] for x in c["readers"])
            names[key].update(c["roles"])
            names[key].add("read by " + ", ".join(x["name"] for x in c["readers"]))
        turns = res["turns"]
        tt = json.load(gzip.open(OUT / "task2" / "turns" / work / f"{rid}.json.gz", "rt"))
        sec_text = {x["section"]: x["text"] for x in tt["sections"]}
        best = {}
        for x in turns:
            if x["key"] and x["agree"] and (x["key"] not in best or x["own_sim"] > best[x["key"]]["own_sim"]):
                best[x["key"]] = x
        miss = [x for x in turns if x["agree"] is False and not reviewed(rid, x)]
        miss.sort(key=lambda x: -(x["nearest_sim"] - (x["own_sim"] or 0)))
        pick = [x for x in miss if x["quote"] is not None][:a.per_reading] + \
               [x for x in miss if x["quote"] is None][:a.narration]

        def example(key: str) -> dict | None:
            x = best.get(key)
            if not x:
                return None
            return {"src": cut(paths[x["section"]], x["start"], x["end"], f"{rid}_ex_{hashlib.md5(key.encode()).hexdigest()[:10]}.mp3"),
                    "text": sups.get(x["sup"], "")[:120]}

        def desc(key: str) -> str:
            k = res["keys"].get(key, {})
            label = "; ".join(sorted(names.get(key, []))) or key
            return f"{label} [{', '.join(k.get('roles', {}))}]"

        for x in pick:
            rows.append({"id": f"{rid}/{x['section']}/{x['start']:.2f}", "reading": f"{rid} {r['title']}",
                         "at": f"section {x['section']} {x['start']:.1f}–{x['end']:.1f}s",
                         "kind": "quote" if x["quote"] is not None else "narration",
                         "role": x["role"], "name": x["name"], "text": sups.get(x["sup"], "")[:300],
                         "labels": all_labels(sec_text.get(x["section"], ""), lab_cache).get(x["quote"], {}) if x["quote"] is not None else {},
                         "clip": cut(paths[x["section"]], x["start"], x["end"], f"{rid}_{x['section']}_{x['start']:.2f}.mp3"),
                         "own": {"key": desc(x["key"]), "sim": x["own_sim"], "ex": example(x["key"])},
                         "near": {"key": desc(x["nearest"]), "sim": x["nearest_sim"], "ex": example(x["nearest"])}})
        print(rid, len(pick), flush=True)
    page = Path(__file__).with_name("task2_voice_review.html").read_text().replace(
        "__DATA__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/"))
    (DST / "index.html").write_text(page)
    print(DST / "index.html", len(rows), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
