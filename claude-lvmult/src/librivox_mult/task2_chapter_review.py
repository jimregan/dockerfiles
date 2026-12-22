"""Task 2: chapter review editor: text coloured by speaker, click to play, edit speakers,
sentence splits and normalisations.

`uv run python -m librivox_mult.task2_chapter_review --reading lv4091 [--bitrate 48k]`

For one reading, writes `/out/review/task2/chapters/<rid>/` (index.html plus `audio/<section>.m4a`,
mono re-encodes) and `/out/review/chapters_<rid>.tar.gz`, to download and open locally.

Each chapter covers its whole audio file: every supervision (S sentences, H/F headers and
footers, X unreferenced speech) in time order, plus "unaligned audio" rows for stretches of at
least GAP s that no supervision covers; rows with alignment confidence below LOW_CONF are marked.
Each row also carries what each ASR engine heard over its time span (wav2vec2: the verbatim;
WhisperX: words by midpoint; VibeVoice: segments mostly inside it), shown under the row on demand. A supervision's reference text (its Stage 1 char
span) is cut exactly at its turns' quote spans (narration vs each quote, `task2_turns`); every
piece carries a speaker: the voice key of its text label (`task2_voice`), or for narration
without one, the section's narrator. Words where the text and wav2vec2 disagree (substitution,
deletion; insertions as a mark before the next word) get a red wavy underline with what wav2vec2
heard; the nearest-voice ("sounds like") check is shown in the panel.

Edits (kept in the browser, exported as JSON lines):
- `speaker`: {sup, piece, speaker}: the reader (and optionally the role) of a piece;
- `merge`: {sup, next}: the sentence break between two supervisions is wrong (join them);
- `split`: {sup, char}: break a supervision at a char offset into its text;
- `norm`: {segs: [{sup, start, end}], text, spoken, cls}: how a stretch of text was said, with its
  Sproat et al. (2001) NSW class (NUM, NORD, NTIME, NDATE, NYER, MONEY, EXPN, LSEQ, ASWD, ...);
  `segs` has several entries when the stretch crosses joined rows;
- `speaker_span`: {segs, text, speaker, role}: a different speaker for part of a piece
  (sub-sentential: an embedded quote, a reader saying their own name in a credit);
- `text`: {sup, piece, text}: corrected text of a piece (e.g. header capitalisation/punctuation).
"""
from __future__ import annotations

import argparse
import collections
import gzip
import html
import json
import subprocess
import sys
import tarfile
from pathlib import Path

OUT = Path("/out")


def reader_names(r: dict) -> dict[str, str]:
    names = {}
    for x in r["readers"] + [y for c in r.get("cast") or [] for y in c["readers"]] + (r.get("coordinators") or []):
        if x.get("id"):
            names.setdefault(f"librivox:{x['id']}", x["name"].strip(" ,"))
    ov = OUT / "review" / "task2" / "reader_id_overrides.tsv"
    if ov.exists():
        for ln in ov.read_text().splitlines()[1:]:
            f = ln.split("\t")
            if len(f) >= 3 and f[0] == r["reading_id"] and f[2].strip().isdigit():
                names.setdefault(f"librivox:{f[2].strip()}", f[1])
    return names


def label(key: str, names: dict) -> str:
    if not key:
        return ""
    if key.startswith("librivox:"):
        base = " + ".join(names.get(k.split("#")[0], k) for k in key.split("+"))
        return base + (f" (voice {key.split('#')[1]})" if "#" in key else "")
    return key.replace("OTHER:", "")


def pieces_of(sup: dict, turns: list[tuple[int, dict]], spans: dict[int, tuple[int, int]], text: str) -> list[dict]:
    """Cut the supervision's char span at its quote turns; narration pieces get the rest, in order."""
    s0, s1 = sup["custom"].get("src_span") or (None, None)
    if s0 is None:
        return [{"c0": 0, "c1": len(sup["text"]), "txt": sup["text"], "turn": turns[0][0] if turns else None}]
    cuts = []
    for ti, t in turns:
        if t["quote"] is not None and t["quote"] in spans:
            q0, q1 = spans[t["quote"]]
            a, b = max(q0, s0), min(q1, s1)
            if a < b:
                cuts.append((a, b, ti))
    cuts.sort()
    segs, pos = [], s0
    for a, b, ti in cuts:
        if a > pos:
            segs.append((pos, a, None))
        segs.append((max(a, pos), b, ti))
        pos = max(pos, b)
    if pos < s1:
        segs.append((pos, s1, None))
    narr = iter([ti for ti, t in turns if t["quote"] is None])
    last_narr = None
    out = []
    for a, b, ti in segs:
        if not text[a:b].strip():
            continue
        if ti is None:
            ti = next(narr, last_narr)
            last_narr = ti
        out.append({"c0": a - s0, "c1": b - s0, "txt": text[a:b], "turn": ti})
    return out


GAP = 1.0
LOW_CONF = 0.6


def gap_row(section: str, t0: float, t1: float) -> dict:
    return {"id": f"gap/{section}/{t0:.1f}", "t0": t0, "t1": t1, "unit": "gap", "conf": None, "asr": {},
            "pieces": [{"c0": 0, "c1": 0, "txt": f"(unaligned audio, {t1 - t0:.1f} s)", "t0": t0, "t1": t1,
                        "key": "", "near": "", "agree": None, "role": "", "name": ""}]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", required=True)
    ap.add_argument("--bitrate", default="48k")
    a = ap.parse_args(argv)
    inv = {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}
    r = inv[a.reading]
    rid, work = r["reading_id"], r["work"]
    dst = OUT / "review" / "task2" / "chapters" / rid
    (dst / "audio").mkdir(parents=True, exist_ok=True)
    turns = json.load(gzip.open(OUT / "task2" / "turns" / work / f"{rid}.json.gz", "rt"))
    voice = json.loads((OUT / "task2" / "voice" / work / f"{rid}.json").read_text())
    vrow = {(x["section"], x["turn"]): x for x in voice["turns"]}
    names = reader_names(r)
    from librivox_mult.task2_cast0 import asr_spans
    from librivox_mult.task2_voice import key_of, quote_labels, reader_of
    role_keys = reader_of(r)
    qlabels: dict = {}
    sups = {}
    with gzip.open(OUT / "stage8" / work / rid / "supervisions_S.jsonl.gz", "rt") as f:
        for line in f:
            s = json.loads(line)
            sups[s["id"]] = s
    stage1: dict = {}
    paths = {s["section"]: s["path"] for s in r["sections"]}
    used_keys: collections.Counter = collections.Counter()
    roles = sorted({ro for c in r.get("cast") or [] for ro in c["roles"]})
    chapters = []
    for sec in turns["sections"]:
        section = sec["section"]
        # AAC in MP4: browsers seek it exactly (MP3 seeking is approximate and drifts in long files)
        m4a = dst / "audio" / f"{section}.m4a"
        if not m4a.exists():
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", paths[section], "-ac", "1", "-c:a", "aac",
                            "-b:a", a.bitrate, "-movflags", "+faststart", str(m4a)], check=True)
            (dst / "audio" / f"{section}.mp3").unlink(missing_ok=True)
        tid = sec["text"]
        if tid not in stage1:
            d1 = json.load(gzip.open(OUT / "stage1" / f"{tid}.json.gz", "rt"))
            play = OUT / "task2" / "play" / f"{tid}.json"
            if play.exists():
                spans = {i: (x["start"], x["end"]) for i, x in enumerate(json.loads(play.read_text())["spans"])}
            else:
                spans = {i: (q["start"], q["end"] if q["closed"] else d1["blocks"][q["block"]]["char_end"])
                         for i, q in enumerate(d1["quotes"]) if q["level"] == 0}
            stage1[tid] = (d1["text"], spans, d1["tokens"])
        T, spans, toks = stage1[tid]

        def mismatches(sup: dict) -> list:
            """Text-vs-wav2vec2 mismatches as [c0, c1, kind, heard] relative to the supervision's char span:
            substituted/deleted reference words, and insertions at the position of the next word."""
            span = sup["custom"].get("src_span")
            if not span:
                return []
            out, words, pending = [], sup["alignment"]["word"], []
            from librivox_mult.pron import same_word
            for kind, _ref, tok, ai in sup["custom"].get("edits", []):
                heard = words[ai]["symbol"] if ai is not None and ai < len(words) else ""
                if tok is None:
                    if kind == "ins":
                        pending.append(heard)
                    continue
                c0, c1 = toks["start"][tok] - span[0], toks["end"][tok] - span[0]
                if pending:
                    out.append([c0, c0, "ins", " ".join(pending)])
                    pending = []
                if kind == "sub" and _ref and heard and same_word(_ref, heard.rstrip("-")):
                    continue   # spelling-only difference (homophone, British/American): nothing different was said
                if kind != "cor":
                    out.append([c0, c1, kind, heard])
            if pending:
                out.append([span[1] - span[0], span[1] - span[0], "ins", " ".join(pending)])
            return out
        sec_narr = (voice.get("narrators", {}).get(section) or {}).get("key", "")
        sec_meta = next(x for x in r["sections"] if x["section"] == section)
        alt = asr_spans(r, sec_meta)

        def asr_of(t0: float, t1: float, verbatim: str) -> dict:
            out = {"wav2vec2": verbatim}
            if "whisperx" in alt:
                out["whisperx"] = " ".join(w for a0, a1, w in alt["whisperx"] if t0 <= (a0 + a1) / 2 <= t1)
            if "vibevoice" in alt:
                mid = (t0 + t1) / 2
                out["vibevoice"] = " ".join(x for a0, a1, x in alt["vibevoice"]
                                            if a0 <= mid <= a1 or (a1 > a0 and (min(a1, t1) - max(a0, t0)) / (a1 - a0) >= 0.5))
            return out
        by_sup = collections.defaultdict(list)
        for ti, t in enumerate(sec["turns"]):
            by_sup[t["sup"]].append((ti, t))
        def words_of(s: dict) -> list:
            return [[w["symbol"], round(w["start"], 2), round(w["start"] + w["duration"], 2)] for w in s["alignment"]["word"]]

        order = sorted((s for s in sups.values() if s["recording_id"] == sec["recording_id"]), key=lambda s: s["start"])
        rows = []
        for s in order:
            tl = by_sup.get(s["id"], [])
            if not tl:
                rows.append({"id": s["id"], "t0": s["start"], "t1": s["start"] + s["duration"], "unit": s["custom"]["unit"],
                             "conf": s["custom"].get("confidence"),
                             "asr": asr_of(s["start"], s["start"] + s["duration"], s["custom"].get("verbatim", "")),
                             "pieces": [{"c0": 0, "c1": len(s["text"]), "txt": s["text"] or "(unreferenced speech)",
                                         "t0": s["start"], "t1": s["start"] + s["duration"],
                                         "key": sec_narr, "near": "", "agree": None, "role": "", "name": ""}],
                             "w": words_of(s)})
                continue
            ps = []
            for p in pieces_of(s, tl, spans, T):
                t = sec["turns"][p["turn"]] if p["turn"] is not None else None
                v = vrow.get((section, p["turn"]), {}) if p["turn"] is not None else {}
                key = v.get("key") or (sec_narr if (t is None or t["quote"] is None) else "")
                if not key and t is not None:
                    # short quote turns have no voice embedding: speaker from the text label
                    if tid not in qlabels:
                        qlabels[tid] = quote_labels(tid)
                    lab = qlabels[tid].get(t["quote"], {})
                    key = key_of(lab.get("role"), lab.get("name", ""), role_keys) or ""
                    v = {"role": lab.get("role"), "name": lab.get("name")}
                used_keys[key] += 1
                ps.append({"c0": p["c0"], "c1": p["c1"], "txt": p["txt"],
                           "t0": t["start"] if t else s["start"], "t1": t["end"] if t else s["start"] + s["duration"],
                           "key": key, "near": v.get("nearest", ""), "agree": v.get("agree"),
                           "role": v.get("role") or ("Narrator" if not t or t["quote"] is None else ""),
                           "name": v.get("name") or ""})
            rows.append({"id": s["id"], "t0": s["start"], "t1": s["start"] + s["duration"], "unit": s["custom"]["unit"],
                         "conf": s["custom"].get("confidence"),
                         "asr": asr_of(s["start"], s["start"] + s["duration"], s["custom"].get("verbatim", "")),
                         "mm": mismatches(s), "pieces": ps,
                         "w": words_of(s)})
        # cover the whole audio file: unaligned stretches (>= GAP s) become their own rows
        rows.sort(key=lambda x: x["t0"])
        dur = next((x["duration"] for x in r["sections"] if x["section"] == section), rows[-1]["t1"] if rows else 0)
        full, prev = [], 0.0
        for x in rows:
            if x["t0"] - prev >= GAP:
                full.append(gap_row(section, prev, x["t0"]))
            full.append(x)
            prev = max(prev, x["t1"])
        if dur - prev >= GAP:
            full.append(gap_row(section, prev, dur))
        rows = full
        for x in rows:
            if x["unit"] == "gap" and alt:
                x["asr"] = asr_of(x["t0"], x["t1"], "")
        chapters.append({"section": section, "title": next((x["title"] for x in r["sections"] if x["section"] == section), ""),
                         "audio": f"audio/{section}.m4a", "rows": rows})
        print(rid, section, len(rows), "rows", flush=True)
    keys = [k for k, _ in used_keys.most_common() if k]
    legend = {k: label(k, names) for k in set(keys) | {x["nearest"] for x in voice["turns"] if x.get("nearest")}}
    readers = sorted(set(names.values()))
    # edits already sent back: kept where their supervision still exists with the same text
    saved = []
    ef = OUT / "review" / "task2" / "chapter_edits" / f"{rid}.jsonl"
    if ef.exists():
        for ln in ef.read_text().splitlines():
            if not ln.strip():
                continue
            o = json.loads(ln)
            sid = o.get("sup") or (o.get("segs") or [{}])[0].get("sup")
            s = sups.get(sid)
            if not s and not str(sid).startswith("gap/"):
                continue
            if s is None:
                saved.append(o)
                continue
            if o["type"] == "text" and s["custom"]["unit"] == "S":
                from rapidfuzz import fuzz
                if fuzz.ratio(o["text"].lower(), s["text"].lower()) < 90:
                    continue  # the sentence changed (re-split); the old correction no longer fits
            saved.append(o)
    page = Path(__file__).with_name("task2_chapter_review.html").read_text()
    import time
    page = (page.replace("__TITLE__", html.escape(f"{rid} {r['title']}") + f" <span class=mut>(build {time.strftime('%Y-%m-%d %H:%M')})</span>")
            .replace("__DATA__", json.dumps({"rid": rid, "chapters": chapters, "keys": keys, "legend": legend,
                                             "readers": readers, "roles": roles, "saved": saved}, ensure_ascii=False).replace("</", "<\\/")))
    (dst / "index.html").write_text(page)
    tgz = OUT / "review" / f"chapters_{rid}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(dst, arcname=f"chapters_{rid}")
    print(tgz, f"{tgz.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
