"""Task 2: offline review bundle (static HTML + mp3 clips, relative paths).

`uv run python -m librivox_mult.task2_bundle [--insertions lv10008] [--min-run 2]`

Builds `/out/review/task2/bundle/` and `/out/review/task2_bundle.tar.gz`, to copy and open
locally (`index.html`, no server needed):

- `chapter0.html`: one row per cast entry of each dramatic reading, with the page's reader name,
  the spoken snippet after the role in the cast-list section, a clip from there, and a field for
  the reader actually named.
- `insertions.html`: runs of at least `--min-run` inserted words (spoken, not in the text) and
  unreferenced (X) segments of the given readings, longest first, with clips and the reference
  sentence; mark each as ad-lib / added line / ASR error / other.
- `voice/`: a copy of the voice-mismatch page (`task2_voice_review`).

Every page keeps marks in the browser and exports only marked rows as TSV.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from librivox_mult.task2_chapter0 import CUE, MIN_HITS

OUT = Path("/out")
DST = OUT / "review" / "task2" / "bundle"
SNIP_WORDS = 14


def cut(src: str, t0: float, t1: float, name: str) -> str:
    dst = DST / "clips" / name
    if not dst.exists():
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{max(0, t0):.2f}", "-t", f"{t1 - t0:.2f}",
                        "-i", src, "-ac", "1", "-b:a", "64k", str(dst)], check=True)
    return f"clips/{name}"


def role_hit(words: list[dict], role: str) -> int | None:
    key = [w for w in re.findall(r"[a-z']+", role.lower()) if w not in {"the", "mr", "mrs", "miss", "of"}]
    toks = [re.sub(r"[^a-z']", "", w["word"].lower()) for w in words]
    for i in range(len(toks)):
        if key and toks[i] == key[0] and all(i + j < len(toks) and toks[i + j] == k for j, k in enumerate(key[:2])):
            return i
    return None


def chapter0_rows(inv: list[dict]) -> list[dict]:
    rows = []
    for r in inv:
        if not r.get("dramatic"):
            continue
        for s in r["sections"]:
            p = OUT / "w2v" / r["work"] / r["librivox_slug"] / f"{s['stem']}.json"
            if not p.exists():
                continue
            words = json.load(open(p))["words"]
            text = " ".join(w["word"] for w in words).lower()
            if len(CUE.findall(text)) < MIN_HITS:
                continue
            for ci, c in enumerate(r["cast"]):
                hit = next((h for role in c["roles"] if (h := role_hit(words, role)) is not None), None)
                clip, snip = None, ""
                if hit is not None:
                    seg = words[hit:hit + SNIP_WORDS]
                    snip = " ".join(w["word"] for w in seg).lower()
                    clip = cut(s["path"], seg[0]["start"] - 0.3, seg[-1]["end"] + 0.3,
                               f"c0_{r['reading_id']}_{s['section']}_{ci:03d}.mp3")
                rows.append({"id": f"{r['reading_id']}/{s['section']}/{ci}", "reading": f"{r['reading_id']} {r['title']}",
                             "section": s["section"], "roles": " / ".join(c["roles"]),
                             "page": "; ".join(x["name"] for x in c["readers"]),
                             "ids": "; ".join(str(x["id"] or "") for x in c["readers"]),
                             "snippet": snip, "clip": clip})
    return rows


def insertion_rows(inv: dict, rids: list[str], min_run: int) -> list[dict]:
    rows = []
    for rid in rids:
        r = inv[rid]
        paths = {f"{r['work']}_{rid}_{s['section']}": s["path"] for s in r["sections"]}
        with gzip.open(OUT / "stage8" / r["work"] / rid / "supervisions_S.jsonl.gz", "rt") as f:
            for line in f:
                s = json.loads(line)
                c, w = s["custom"], s["alignment"]["word"]
                runs = []
                if c["unit"] == "X":
                    runs.append(list(range(len(w))))
                else:
                    cur: list = []
                    for i in sorted(e[3] for e in c["edits"] if e[0] == "ins" and e[3] is not None):
                        if cur and i == cur[-1] + 1:
                            cur.append(i)
                        else:
                            if len(cur) >= min_run:
                                runs.append(cur)
                            cur = [i]
                    if len(cur) >= min_run:
                        runs.append(cur)
                for run in runs:
                    if not run:
                        continue
                    t0, t1 = w[run[0]]["start"], w[run[-1]]["start"] + w[run[-1]]["duration"]
                    lo, hi = max(0, run[0] - 4), min(len(w), run[-1] + 5)
                    ctx = " ".join(("[" + x["symbol"] + "]") if lo + k in run else x["symbol"] for k, x in enumerate(w[lo:hi]))
                    rows.append({"id": f"{s['id']}#{run[0]}", "reading": rid, "sup": s["id"], "unit": c["unit"],
                                 "at": f"section {c['section']} {t0:.1f}–{t1:.1f}s", "n": len(run),
                                 "inserted": " ".join(w[i]["symbol"] for i in run), "spoken": ctx,
                                 "text": s["text"][:400],
                                 "clip": cut(paths[s["recording_id"]], max(0, t0 - 1.5), min(t1 + 1.5, t0 + 40),
                                             f"ins_{rid}_{c['section']}_{t0:.2f}.mp3")})
    rows.sort(key=lambda x: -x["n"])
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insertions", action="append", default=["lv10008"])
    ap.add_argument("--min-run", type=int, default=2)
    a = ap.parse_args(argv)
    inv_l = [json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()]
    inv = {r["reading_id"]: r for r in inv_l}
    (DST / "clips").mkdir(parents=True, exist_ok=True)
    tpl = Path(__file__).with_name("task2_bundle.html").read_text()
    pages = {
        "chapter0.html": ("Chapter 0 cast", "c0", chapter0_rows(inv_l),
                          ["ok", "corrected", "not read"], "reader actually named / note"),
        "insertions.html": ("Insertions", "ins", insertion_rows(inv, sorted(set(a.insertions)), a.min_run),
                            ["ad-lib", "added line", "ASR error", "other"], "note"),
    }
    for fn, (title, kind, rows, marks, ph) in pages.items():
        (DST / fn).write_text(tpl.replace("__TITLE__", title).replace("__KIND__", kind)
                              .replace("__MARKS__", json.dumps(marks)).replace("__PH__", ph)
                              .replace("__DATA__", json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")))
        print(fn, len(rows), "rows")
    vr = OUT / "review" / "task2" / "voice_review"
    if (DST / "voice").exists():
        shutil.rmtree(DST / "voice")
    shutil.copytree(vr, DST / "voice")
    (DST / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Task 2 review</title>"
        "<style>body{font:16px/1.6 system-ui,sans-serif;margin:24px}</style><h1>Task 2 review</h1><ul>"
        "<li><a href='chapter0.html'>Chapter 0 cast: reader corrections</a></li>"
        "<li><a href='insertions.html'>Insertions (spoken, not in the text)</a></li>"
        "<li><a href='voice/index.html'>Voice mismatches</a></li></ul>"
        "<p>Marks are kept in this browser. Use <b>Export TSV</b> on each page (marked rows only) and send the files back.</p>")
    tgz = OUT / "review" / "task2_bundle.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(DST, arcname="task2_bundle")
    print(tgz, f"{tgz.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
