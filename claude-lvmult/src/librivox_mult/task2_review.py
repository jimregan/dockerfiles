"""Task 2: listening review page for quote labels.

`uv run python -m librivox_mult.task2_review --name pilot --reading lv10387 --reading lv5009`

For each labelled quote in the request set `<name>`, finds its audio in each given reading
(from `/out/task2/turns`), cuts a clip with PAD seconds either side to
`/out/review/task2/review/clips/`, and writes `/out/review/task2/review/index.html`: one row per
quote with a play button, the labels of every provider, the quote and the text after it, and
status/label/note fields. Earlier answers from `labels_pilot.tsv` are preloaded. The page
keeps edits in the browser (localStorage) and exports them as TSV (Export button).
"""
from __future__ import annotations

import argparse
import gzip
import html
import json
import subprocess
import sys
from pathlib import Path

OUT = Path("/out")
LAB = OUT / "task2" / "labels"
DST = OUT / "review" / "task2" / "review"
PAD = 0.4


def quote_times(work: str, rid: str) -> dict:
    t = json.load(gzip.open(OUT / "task2" / "turns" / work / f"{rid}.json.gz", "rt"))
    out: dict = {}
    for sec in t["sections"]:
        for tr in sec["turns"]:
            if tr["quote"] is None:
                continue
            k = (sec["text"], tr["quote"])
            cur = out.get(k)
            if cur and cur["rec"] == sec["recording_id"]:
                cur["start"], cur["end"] = min(cur["start"], tr["start"]), max(cur["end"], tr["end"])
            elif not cur:
                out[k] = {"rec": sec["recording_id"], "section": sec["section"], "start": tr["start"], "end": tr["end"]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reading", action="append", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    inv = {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}
    paths, times = {}, {}
    for rid in a.reading:
        r = inv[rid]
        paths.update({f"{r['work']}_{rid}_{s['section']}": s["path"] for s in r["sections"]})
        for k, v in quote_times(r["work"], rid).items():
            times.setdefault(k, []).append({**v, "rid": rid})
    provs = [p for p in sorted(LAB.iterdir()) if p.is_dir() and p.name not in ("requests", "batches") and not p.name.endswith("_v0")]
    prev = {}
    tsv = OUT / "review" / "task2" / "labels_pilot.tsv"
    if tsv.exists():
        for line in tsv.read_text().splitlines()[1:]:
            f = line.split("\t")
            if len(f) > 8 and f[8]:
                prev[(f[0], int(f[1]))] = f[8]
    (DST / "clips").mkdir(parents=True, exist_ok=True)
    d1s: dict = {}
    rows = []
    for rq in [json.loads(x) for x in (LAB / "requests" / f"{a.name}.jsonl").read_text().splitlines()]:
        labs = {p.name: {q["quote"]: q for q in json.loads((p / f"{rq['custom_id']}.json").read_text())["quotes"]}
                for p in provs if (p / f"{rq['custom_id']}.json").exists()}
        if not labs:
            continue
        if rq["text"] not in d1s:
            d1s[rq["text"]] = json.load(gzip.open(OUT / "stage1" / f"{rq['text']}.json.gz", "rt"))
        d1 = d1s[rq["text"]]
        for n, qi in enumerate(rq["quote_idx"], 1):
            q = d1["quotes"][qi]
            end = q["end"] if q["closed"] else d1["blocks"][q["block"]]["char_end"]
            clips = []
            for t in times.get((rq["text"], qi), []):
                name = f"{t['rid']}_{rq['custom_id']}_Q{n:03d}.mp3"
                if a.force or not (DST / "clips" / name).exists():
                    t0 = max(0.0, t["start"] - PAD)
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-t",
                                    f"{t['end'] + PAD - t0:.2f}", "-i", paths[t["rec"]], "-ac", "1", "-b:a", "64k",
                                    str(DST / "clips" / name)], check=True)
                clips.append({"rid": t["rid"], "src": f"clips/{name}", "at": f"{t['section']} {t['start']:.1f}s"})
            lab = {p: {"role": labs[p][qi].get("role") or labs[p][qi]["speaker"],
                       "name": labs[p][qi].get("name") or labs[p][qi].get("other_name") or ""}
                   for p in labs if qi in labs[p]}
            rows.append({"id": f"{rq['custom_id']}/Q{n}", "cid": rq["custom_id"], "n": n, "labels": lab,
                         "agree": len({v["role"] for v in lab.values()}) == 1,
                         "before": d1["text"][max(d1["blocks"][q["block"]]["char_start"], q["start"] - 120):q["start"]].replace("\n", " "),
                         "quote": d1["text"][q["start"]:end].replace("\n", " "),
                         "after": d1["text"][end:end + 80].replace("\n", " "),
                         "clips": clips, "prev": prev.get((rq["custom_id"], n), "")})
    page = (Path(__file__).with_name("task2_review.html").read_text()
            .replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__PROVS__", html.escape(" | ".join(p.name for p in provs))))
    (DST / "index.html").write_text(page)
    print(DST / "index.html", len(rows), "quotes", sum(len(r["clips"]) for r in rows), "clips")
    return 0


if __name__ == "__main__":
    sys.exit(main())
