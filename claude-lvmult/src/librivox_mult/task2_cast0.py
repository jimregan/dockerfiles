"""Task 2: chapter-0 cast lines, one row per spoken line with its reader (for hand correction).

`uv run python -m librivox_mult.task2_cast0 [--reading lv10008 ...]`

For each cast-list section (see `task2_chapter0`), the wav2vec2 words are split into lines:

- a cast line runs to the end of the name after "read by" (or of the role after "reading for",
  "playing", "voicing as"), which ends at the first
  pause of at least NAME_GAP s or after MAX_NAME words; the next line starts after it;
- words before the first cast line (title, LibriVox disclaimer, "Dramatis personae") are split
  at pauses of at least HEAD_GAP s.

Each cast line is matched (rapidfuzz) to the cast entry it names, and prefilled as
`Role, read by Page Name.` with the page's reader as speaker. Header lines get their ASR text and
the cast's Narrator reader (else the coordinator, else the first cast line's reader). The hand-corrected format is Jim's
(`/out/review/cnp.txt`): `text<TAB>speaker[<TAB>notes]`, notes like `norm:url:librivox.org,LibriVox dot org` or
`pron:Rodion,Radion`.

Each line also carries the WhisperX and VibeVoice text for its time span (names are kept as each
engine heard them, without choosing a spelling); `/out/review/task2/reader_name_variants.tsv` lists the
reader name after "read by" per engine. Writes `/out/review/task2/cast0/index.html` (one reading at a time, ▶ per line, editable
text/speaker/notes, Export) and `clips/`.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from rapidfuzz import fuzz

from librivox_mult.task2_chapter0 import CUE, MIN_HITS
from librivox_mult.task2_label import POOLED

OUT = Path("/out")
DST = OUT / "review" / "task2" / "cast0"
NAME_GAP = 0.3
MAX_NAME = 5
HEAD_GAP = 0.35
TAIL_S = 20.0
CUE_GAP = 30.0


def split_lines(words: list[dict], extra_cue_times: list[float] = (),
                pairs: list[tuple[str, str]] = ()) -> list[tuple[int, int, bool]]:
    """(first word, last word exclusive, is_cast_line). `extra_cue_times` are times of "read by"
    found by another ASR engine (WhisperX), for cues wav2vec2 garbled ("to red beelli" for "Two,
    read by Elli")."""
    toks = [re.sub(r"[^a-z']", "", w["word"].lower()) for w in words]
    cues = [i for i in range(len(toks) - 1)
            if (toks[i + 1] == "by" and toks[i] in ("read", "played", "voiced", "performed", "narrated", "recorded"))
            or (toks[i] in ("reading", "playing", "voicing") and toks[i + 1] in ("for", "as", "the"))]
    # "<role> by <reader>" with "read" not said: a bare "by" between a cast role and that role's reader
    for i in range(1, len(toks) - 1):
        if toks[i] == "by" and toks[i - 1] not in ("read", "played", "voiced", "performed", "narrated", "recorded"):
            before, after = " ".join(toks[max(0, i - 4):i]), " ".join(toks[i + 1:i + 4])
            if any(fuzz.partial_ratio(ro.lower(), before) >= 85 and fuzz.partial_ratio(rd.lower(), after) >= 75
                   for ro, rd in pairs) and all(abs(i - 1 - c) > 2 for c in cues):
                cues.append(i - 1)
    for t in extra_cue_times:
        i = min(range(len(words)), key=lambda k: abs(words[k]["start"] - t)) if words else None
        if i is not None and abs(words[i]["start"] - t) < 0.5 and all(abs(i - c) > 2 for c in cues):
            cues.append(i)
    cues.sort()
    # a cast list is one dense block: drop cues more than CUE_GAP s after the previous one
    # (prose later in the chapter: "he was playing", "read by the fire")
    keep = cues[:1]
    for c in cues[1:]:
        if words[c]["start"] - words[keep[-1]]["start"] <= CUE_GAP:
            keep.append(c)
    cues = keep
    out, start = [], 0
    for k, c in enumerate(cues):
        end = c + 2
        limit = MAX_NAME + (3 if toks[c] in ("reading", "playing", "voicing") else 0)
        # stop before the next cue's role; "narrated by X" has no role, so the name may run up to it
        if k + 1 < len(cues):
            stop = cues[k + 1] if toks[cues[k + 1]] == "narrated" else cues[k + 1] - 1
        else:
            stop = len(words)
        while end < min(len(words), stop) and end - (c + 2) < limit:
            if end > c + 2 and words[end]["start"] - words[end - 1]["end"] >= NAME_GAP:
                break
            end += 1
        if start < c:
            out.append((start, end, True))
            start = end
    if not out:
        return []
    first = out[0][0]
    head, h0 = [], 0
    for i in range(1, first + 1):
        if i == first or words[i]["start"] - words[i - 1]["end"] >= HEAD_GAP:
            if h0 < i:
                head.append((h0, i, False))
            h0 = i
    # the first cast line may begin with header words: split at the last long pause before its cue
    s0, e0, _ = out[0]
    gaps = [i for i in range(s0 + 1, cues[0]) if words[i]["start"] - words[i - 1]["end"] >= HEAD_GAP]  # keep >=1 role word
    if gaps:
        head.append((s0, gaps[-1], False))
        out[0] = (gaps[-1], e0, True)
    tail, t0 = [], out[-1][1]
    for i in range(t0 + 1, len(words) + 1):
        if i == len(words) or words[i]["start"] - words[i - 1]["end"] >= HEAD_GAP:
            if words[t0]["start"] - words[out[-1][1] - 1]["end"] > TAIL_S:
                break
            tail.append((t0, i, False))
            t0 = i
    return head + out + tail


def cut(src: str, t0: float, t1: float, name: str) -> str:
    dst = DST / "clips" / name
    if not dst.exists():
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{max(0, t0):.2f}", "-t", f"{t1 - t0:.2f}",
                        "-i", src, "-ac", "1", "-b:a", "64k", str(dst)], check=True)
    return f"clips/{name}"


def asr_spans(r: dict, s: dict) -> dict[str, list[tuple[float, float, str]]]:
    """WhisperX words and VibeVoice segments (original, or the stitched rerun) on the recording timeline."""
    out = {}
    wx = s["asr"].get("whisperx", {})
    if wx.get("present"):
        d = json.load(open(wx["path"]))
        out["whisperx"] = [(w["start"], w["end"], w["word"]) for seg in d["segments"] for w in seg.get("words", [])
                           if "start" in w]
    vv = s["asr"].get("vibevoice", {})
    vp = Path(vv["path"]) if vv.get("present") else OUT / "vibevoice" / r["work"] / r["librivox_slug"] / f"{s['stem']}.json"
    if vp.exists():
        out["vibevoice"] = [(x["Start"], x["End"], x.get("Content", "")) for x in json.load(open(vp))]
    return out


def overlap_text(spans: list[tuple[float, float, str]], t0: float, t1: float, whole: bool) -> str:
    """Text of spans for [t0, t1]: words by midpoint; whole VibeVoice segments that contain the
    line's midpoint or lie mostly inside it (segments are not cut, so they may hold more than the line)."""
    if not whole:
        return " ".join(w for a, b, w in spans if t0 <= (a + b) / 2 <= t1)
    mid = (t0 + t1) / 2
    return " ".join(txt for a, b, txt in spans
                    if a <= mid <= b or (b > a and (min(b, t1) - max(a, t0)) / (b - a) >= 0.5))


def group_intro_lines(r: dict, s: dict, words: list[dict]) -> list[dict]:
    """A "Group" chapter (no reader on the page) whose intro credits several readers, each saying
    their own name (Dracula: "chapter five read by Elizabeth Klett, Arielle Lipshaw, Denny
    Sayers"): the header up to "read by", then one line per name, matched greedily (1-4 words)
    against the reading's readers."""
    toks = [re.sub(r"[^a-z']", "", w["word"].lower()) for w in words[:150]]
    c = next((i for i in range(len(toks) - 1) if toks[i] == "read" and toks[i + 1] == "by"), None)
    if c is None:
        return []
    names = sorted({x["name"] for x in r["readers"]} | {y["name"] for cc in r.get("cast") or [] for y in cc["readers"]})
    spans, i, skipped = [], c + 2, 0
    while i < len(toks) and len(spans) < 12:
        best = None
        for n in range(1, 5):
            if i + n > len(toks):
                break
            cand = " ".join(toks[i:i + n])
            nm = max(names, key=lambda x: fuzz.ratio(x.lower(), cand))
            sc = fuzz.ratio(nm.lower(), cand)
            if sc >= 70 and (best is None or sc > best[2]):
                best = (n, nm, sc)
        if not best:
            # an unknown name (not on the page): take up to 3 words up to the next known name as "?"
            nxt = next((j for j in range(i + 1, min(i + 4, len(toks)))
                        if any(fuzz.ratio(x.lower(), " ".join(toks[j:j + n])) >= 70 for x in names for n in (1, 2, 3))), None)
            if nxt is None or skipped >= 2:
                break
            spans.append((i, nxt, "?"))
            skipped += 1
            i = nxt
            continue
        spans.append((i, i + best[0], best[1]))
        i += best[0]
        while i < len(toks) and toks[i] in ("and",):
            i += 1
    if len(spans) < 2:
        return []
    rows = [{"section": s["section"], "n": 0, "asr": " ".join(toks[:c + 2]), "start": words[0]["start"],
             "end": words[c + 1]["end"], "text": "", "speaker": spans[0][2], "cast_match": None,
             "whisperx": None, "vibevoice": None}]
    rows[0]["text"] = rows[0]["asr"][:1].upper() + rows[0]["asr"][1:] + "."
    # Jim's punctuation for the standard intro (Dracula ch. 5), applied when the words match it
    m = re.match(r"chapter (.+?) of (.+?) this is a libr\w* ?vox recording", rows[0]["asr"])
    if m:
        num, title = m.group(1), m.group(2)
        tmpl = (f"chapter {num} of {title} this is a librivox recording all librivox recordings are in the public domain "
                f"for more information or to volunteer please visit librivox dot org")
        said = re.sub(r"libr\w* ?vox", "librivox", rows[0]["asr"])
        if fuzz.partial_ratio(tmpl, said) >= 90:
            rest = said.split("librivox dot org", 1)[-1].strip()
            rest = re.sub(r"^(.+?) by (\w+ \w+) chapter (.+?) read by$", lambda q: f"{q.group(1).title()} by {q.group(2).title()}. Chapter {q.group(3)}. Read by", rest)
            rows[0]["text"] = (f"Chapter {num} of {title.title()}. This is a LibriVox recording. All LibriVox recordings are in the "
                               f"public domain. For more information, or to volunteer, please visit librivox.org. {rest}")
    for k, (a, b, nm) in enumerate(spans, 1):
        rows.append({"section": s["section"], "n": k, "asr": " ".join(toks[a:b]), "start": words[a]["start"],
                     "end": words[b - 1]["end"], "text": (nm if nm != "?" else " ".join(toks[a:b]).title()) + ".",
                     "speaker": nm, "cast_match": 100,
                     "whisperx": None, "vibevoice": None})
    for row in rows:
        row["clip"] = cut(s["path"], row["start"] - 0.25, row["end"] + 0.35,
                          f"{r['reading_id']}_{s['section']}_{row['start']:.2f}_{row['end']:.2f}.mp3")
    return rows


def reading_lines(r: dict) -> list[dict]:
    out = []
    for s in r["sections"]:
        p = OUT / "w2v" / r["work"] / r["librivox_slug"] / f"{s['stem']}.json"
        if not p.exists():
            continue
        words = json.load(open(p))["words"]
        joined = " ".join(w["word"] for w in words).lower()
        if not s.get("readers") and len(r.get("cast") or []) and not any("narrat" in ro.lower() for c in r["cast"] for ro in c["roles"]):
            gi = group_intro_lines(r, s, words)
            if gi:
                out += gi
                continue
        # short casts (Just So story three: "narrated by" plus two "read by") count "narrated by" too
        if len(CUE.findall(joined)) + len(re.findall(r"\bnarrated by\b", joined)) < MIN_HITS:
            continue
        alt = asr_spans(r, s)
        wx = alt.get("whisperx", [])
        wx_cues = [a for (a, _, w), (_, _, w2) in zip(wx, wx[1:])
                   if re.sub(r"[^a-z]", "", w.lower()) in ("read", "played", "voiced") and re.sub(r"[^a-z]", "", w2.lower()) == "by"]
        lines = split_lines(words, wx_cues, [(ro, x["name"]) for c in r["cast"] for ro in c["roles"] for x in c["readers"]])
        cast = [(role, x["name"]) for c in r["cast"] for role in c["roles"] for x in c["readers"]]
        # WhisperX words go to the line they overlap most (its word times stretch over pauses,
        # so a midpoint can fall into the previous line)
        spans = [(words[a]["start"], words[b - 1]["end"]) for a, b, _ in lines]
        by_line: dict = {}
        for w0, w1, wd in alt.get("whisperx", []):
            ov = [max(0.0, min(w1, t1) - max(w0, t0)) for t0, t1 in spans]
            k = max(range(len(spans)), key=lambda j: (ov[j], -abs((spans[j][0] + spans[j][1]) / 2 - (w0 + w1) / 2))) if spans else None
            if k is not None and (ov[k] > 0 or min(abs(w0 - spans[k][1]), abs(w1 - spans[k][0])) < 0.5):
                by_line.setdefault(k, []).append(wd)
        wx_by_line = {k: " ".join(v) for k, v in by_line.items()}
        rows = []
        for k, (a, b, is_cast) in enumerate(lines):
            asr = " ".join(w["word"] for w in words[a:b]).lower()
            row = {"section": s["section"], "n": k, "asr": asr, "start": words[a]["start"], "end": words[b - 1]["end"],
                   "text": "", "speaker": "", "cast_match": None,
                   "whisperx": wx_by_line.get(k, "") if "whisperx" in alt else None,
                   "vibevoice": overlap_text(alt["vibevoice"], words[a]["start"], words[b - 1]["end"], True)
                   if "vibevoice" in alt else None}
            if is_cast and cast:
                cue = re.split(r"\b(?:read|red|played|voiced|narrated|reading for|playing|voicing)?\s*by\b|\b(?:reading for|playing|voicing)\b", asr, maxsplit=1)
                role_part, name_part = (cue[0].strip(), cue[-1].strip()) if len(cue) > 1 else (asr, "")
                # pooled entries ("Minor characters read by …", 43 readers) have no usable role: score
                # them on the reader name only, and take the role as spoken
                named = [j for j, (ro, _) in enumerate(cast) if not POOLED.search(ro)]
                pooled = [j for j, (ro, _) in enumerate(cast) if POOLED.search(ro)]
                role_hit = max((fuzz.ratio(cast[j][0].lower(), role_part) for j in named), default=0)
                if pooled and role_hit < 75:
                    cand = pooled
                    scores = {j: fuzz.ratio(name_part, cast[j][1].lower()) for j in cand}
                else:
                    cand = named or list(range(len(cast)))
                    scores = {j: fuzz.token_set_ratio(asr, f"{cast[j][0]} read by {cast[j][1]}".lower()) for j in cand}
                j = max(cand, key=scores.__getitem__)
                role, rd = cast[j]
                pooled_line = POOLED.search(role) is not None
                if pooled_line:
                    wx_parts = re.split(r"[,.]?\s*(?:read|played|voiced|narrated)?\s*by\b", row["whisperx"] or "", maxsplit=1)
                    role = wx_parts[0].strip(" .,") or role_part.title()
                    if len(wx_parts) > 1 and wx_parts[1].strip(" .,"):
                        spoken_name = wx_parts[1].strip(" .,")
                    else:
                        spoken_name = name_part.title()
                    if scores[j] < 70:
                        # spoken real name vs pooled usernames: try the run-together spoken name against the
                        # usernames; otherwise leave the speaker open
                        sq = re.sub(r"\W", "", spoken_name).lower()
                        best = max(cand, key=lambda c: fuzz.partial_ratio(re.sub(r"\W", "", cast[c][1]).lower(), sq))
                        rd = cast[best][1] if fuzz.partial_ratio(re.sub(r"\W", "", cast[best][1]).lower(), sq) >= 85 else "?"
                m = re.search(r"\b(reading for|playing|voicing)\b", asr)
                spoken = re.split(r"\b(?:read|played|voiced|narrated)? ?by\b", row["whisperx"] or "", maxsplit=1)[-1].strip(" .,")
                if pooled_line:
                    rd_text = spoken_name
                elif spoken and " " not in rd and re.sub(r"\W", "", spoken).lower() == re.sub(r"\W", "", rd).lower():
                    rd_text = spoken
                else:
                    rd_text = rd
                role = re.sub(r"\s*\([^)]*\)", "", role).strip()
                if asr.startswith("the ") and not role.lower().startswith("the "):
                    role = "The " + role
                verb = next((v for v in ("read by", "played by", "voiced by", "narrated by", "recorded by") if v in asr), "by")
                text = f"{rd_text} {m.group(1)} {role}." if m else f"{role}, {verb} {rd_text}."
                row.update(text=text, speaker=rd, cast_match=round(scores[j]))
            else:
                row["text"] = asr[:1].upper() + asr[1:] + "."
            row["clip"] = cut(s["path"], row["start"] - 0.25, row["end"] + 0.35,
                              f"{r['reading_id']}_{s['section']}_{row['start']:.2f}_{row['end']:.2f}.mp3")
            rows.append(row)
        # a production cast document (role -> forum name -> id), where Jim has one, fills pooled lines
        doc = OUT / "review" / "task2" / "cast_docs" / f"{r['reading_id']}.tsv"
        if doc.exists():
            id2page = {y["id"]: y["name"] for c in r["cast"] for y in c["readers"] if y.get("id")}
            entries = [ln.split("\t") for ln in doc.read_text().splitlines()[1:]]
            for x in rows:
                if x["cast_match"] is None:
                    continue
                spoken_role = re.split(r"[,.]", x["text"])[0].lower().replace("number ", "")
                for wd, dg in (("one", "1"), ("two", "2"), ("three", "3"), ("four", "4")):
                    spoken_role = re.sub(rf"\b{wd}\b", dg, spoken_role)
                sc = lambda e: max(fuzz.ratio(re.sub(r"\s*\(.*?\)", "", e[0]).lower(), spoken_role),
                                   *(fuzz.ratio(part.lower(), spoken_role) for part in e[0].split("/")),
                                   *(fuzz.token_set_ratio(part.lower(), spoken_role) - 5 for part in e[0].split("/")))
                ranked = sorted(entries, key=sc, reverse=True)
                best = ranked[0]
                margin = sc(best) - (sc(ranked[1]) if len(ranked) > 1 else 0)
                if sc(best) >= 72:
                    if best[2]:
                        x["speaker"] = id2page.get(int(best[2]), best[1])
                    # role text as the doc spells it (the part of "A/B" that was spoken)
                    doc_role = max((re.sub(r"\s*\(.*?\)", "", part).strip() for part in best[0].split("/")),
                                   key=lambda part: fuzz.ratio(part.lower(), spoken_role))
                    head = re.split(r"[,.]", x["text"])[0]
                    x["text"] = doc_role + x["text"][len(head):]
        narr = next((x["name"] for c in r["cast"] if any("narrat" in ro.lower() for ro in c["roles"]) for x in c["readers"]), None)
        coord = next((x["name"] for x in r.get("coordinators") or []), None)
        first = next((x["speaker"] for x in rows if x["cast_match"] is not None), "")
        # after the cast list the chapter's narration starts: its reader comes from the audio
        # (task2_voice's per-section narrator), e.g. Lockwood's reader in Wuthering Heights ch. 1
        vf = OUT / "task2" / "voice" / r["work"] / f"{r['reading_id']}.json"
        sec_narr = json.loads(vf.read_text()).get("narrators", {}).get(s["section"], {}).get("key") if vf.exists() else None
        id2name = {f"librivox:{x['id']}": x["name"] for x in r["readers"] if x.get("id")}
        last_cast = max((k for k, x in enumerate(rows) if x["cast_match"] is not None), default=-1)
        # readings with several narrators (Just So: one per story) announce each section's narrator
        # ("Narrated by Beth Thomas"); that announcement decides the narration after it
        narrators = {y["name"] for c in r["cast"] if any("narrat" in ro.lower() for ro in c["roles"]) for y in c["readers"]}
        announced = None
        if len(narrators) > 1:
            for x in rows:
                for txt in (x["whisperx"] or "", x["asr"]):
                    m = re.search(r"\bnarrated by\s+(.+)", txt, re.I)
                    if m:
                        name = " ".join(re.split(r"[.,]", m.group(1))[0].split()[:3]).lower()
                        score = lambda n: max(fuzz.ratio(n.lower(), name),
                                              95 if len(name) >= 3 and n.lower().startswith(name) else 0)
                        best = max(narrators, key=score)
                        if score(best) >= 70:
                            announced = best
                            x["speaker"] = best
                            break
        for k, x in enumerate(rows):
            if x["cast_match"] is None:
                if announced and k > last_cast:
                    x["speaker"] = announced
                    continue
                x["speaker"] = (id2name.get(sec_narr) if k > last_cast and sec_narr in id2name else None) or narr or coord or first
        out += rows
    return out


GOLD = OUT / "review" / "task2" / "cast0_gold"
IN_PROGRESS: set[str] = set()


def apply_gold(rid: str, lines: list[dict]) -> bool:
    """Mark editor lines that Jim has already done (cast0_gold/<rid>.txt): each gold line is
    matched, in order, to the editor line it best fits, and that line shows the gold text,
    speaker and notes, greyed out. Returns whether the reading is complete."""
    f = GOLD / f"{rid}.txt"
    if not f.exists():
        return False
    gold = [ln.split("\t") for ln in f.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower())
    j = 0
    for g in gold:
        best, bs = None, 0
        for k in range(j, min(j + 6, len(lines))):
            sc = fuzz.partial_ratio(norm(g[0])[:60], norm(lines[k]["asr"])[:80]) if lines[k]["asr"] else 0
            if sc > bs:
                best, bs = k, sc
        if best is not None and bs >= 60:
            x = lines[best]
            prev = x.get("gold_text")
            x["gold_text"] = (prev + "\n" + g[0]) if prev else g[0]
            x["gold_speaker"] = g[1] if len(g) > 1 else ""
            x["gold_notes"] = "; ".join(filter(None, [x.get("gold_notes"), g[2] if len(g) > 2 else ""]))
            x["done"] = True
            j = best
    return rid not in IN_PROGRESS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", action="append")
    a = ap.parse_args(argv)
    inv = [json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()]
    (DST / "clips").mkdir(parents=True, exist_ok=True)
    data = {}
    for r in inv:
        if not r.get("dramatic") or (a.reading and r["reading_id"] not in a.reading):
            continue
        lines = reading_lines(r)
        if lines:
            ids = json.loads((OUT / "task2" / "reader_ids.json").read_text()).get(r["reading_id"], {})
            ids.update({x["name"]: x["id"] for x in r["readers"] if x.get("id")})
            complete = apply_gold(r["reading_id"], lines)
            data[r["reading_id"]] = {"title": r["title"], "readers": sorted({x["name"] for x in r["readers"]}), "ids": ids,
                                     "lines": lines, "complete": complete}
            print(r["reading_id"], len(lines), "lines", flush=True)
    var = ["reading_id\tsection\tstart\tpage_speaker\twav2vec2\twhisperx\tvibevoice"]
    after = lambda t: re.split(r"\b(?:read|played|voiced) by\b", t or "", maxsplit=1, flags=re.I)[-1].strip(" .,")
    for rid, v in data.items():
        for x in v["lines"]:
            if x["cast_match"] is not None:
                var.append(f"{rid}\t{x['section']}\t{x['start']:.1f}\t{x['speaker']}\t{after(x['asr'])}\t"
                           f"{after(x['whisperx'])}\t{after(x['vibevoice'])}")
    (OUT / "review" / "task2" / "reader_name_variants.tsv").write_text("\n".join(var) + "\n")
    page = Path(__file__).with_name("task2_cast0.html").read_text().replace(
        "__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (DST / "index.html").write_text(page)
    print(DST / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
