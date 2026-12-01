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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-reading", type=int, default=15)
    ap.add_argument("--narration", type=int, default=5)
    a = ap.parse_args(argv)
    inv = {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}
    (DST / "clips").mkdir(parents=True, exist_ok=True)
    rows = []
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
        best = {}
        for x in turns:
            if x["key"] and x["agree"] and (x["key"] not in best or x["own_sim"] > best[x["key"]]["own_sim"]):
                best[x["key"]] = x
        miss = [x for x in turns if x["agree"] is False]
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
