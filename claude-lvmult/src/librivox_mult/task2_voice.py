"""Task 2: match text speaker labels to voices (ECAPA) within a dramatic reading.

`uv run python -m librivox_mult.task2_voice --reading lv10387 [--reading ...]`

Inputs: turns (`task2_turns`), turn embeddings (`task2_ecapa`), and quote labels from every
provider in `/out/task2/labels/` (`task2_label`).

1. Each quote gets a text role: Claude's `role` (99.7% on the hand-checked pilot; the local
   passes 85–96%), or the local majority where Claude has none, and Claude's free-text name. Narration turns are role Narrator.
2. Each role maps to a voice key: the reader for cast roles (the cast list says who reads it,
   so combined roles share a key) and `OTHER:<name>` for unlisted characters, whose reader is
   unknown. NOT_SPEECH, UNKNOWN and group speakers (`is_group`) get no key.
3. A centroid per key with at least MIN_TURNS turns, trimmed to drop the TRIM least typical turns.
4. Every turn is compared with every centroid (leaving the turn out of its own key's centroid).
   `agree` = the nearest centroid is the turn's own key.
   Before that, the narration voice of each section is taken from the audio (`assign_narrators`).
5. Centroid pairs with cosine >= SAME_VOICE are listed as probably the same reader (e.g. an
   unlisted character voiced by a cast member, or one reader voicing two minor characters).

Writes `/out/task2/voice/<work>/<rid>.json` (per turn: key, nearest, sims, agree) and
`/out/review/task2/voice/<rid>_keys.tsv`, `<rid>_pairs.tsv` and `<rid>_disagree.tsv`.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

OUT = Path("/out")
LAB = OUT / "task2" / "labels"
MIN_TURNS = 3
TRIM = 0.2
SAME_VOICE = 0.5
NARR_MATCH = 0.55
NARR_MARGIN = 0.05
ALIAS = 0.6


def norm_name(x: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", x.lower().replace("mr.", "mr").replace("mrs.", "mrs"))).strip()


def quote_labels(text: str) -> dict[int, dict]:
    play = OUT / "task2" / "play" / f"{text}.json"
    if play.exists():
        return {i: {"role": x["role"], "name": x["name"], "votes": {}}
                for i, x in enumerate(json.loads(play.read_text())["spans"])}
    provs = [p for p in sorted(LAB.iterdir()) if p.is_dir() and p.name not in ("requests", "batches") and not p.name.endswith("_v0")]
    by_q: dict = collections.defaultdict(dict)
    for p in provs:
        for f in p.glob(f"{text}-d*.json"):
            for q in json.loads(f.read_text())["quotes"]:
                by_q[q["quote"]][p.name] = q
    out = {}
    for qi, labs in by_q.items():
        roles = collections.Counter(l.get("role") for l in labs.values() if l.get("role"))
        c = labs.get("claude", {})
        role = c.get("role") or (roles.most_common(1)[0][0] if roles else None)
        name = c.get("name") or c.get("other_name") or next((l.get("name") for l in labs.values() if l.get("name")), "")
        out[qi] = {"role": role, "name": name, "votes": dict(roles)}
    return out


def cast_gold(r: dict) -> dict | None:
    p = OUT / "task2" / "cast_gold" / f"{r['reading_id']}.json"
    return json.loads(p.read_text()) if p.exists() else None


def reader_of(r: dict) -> dict[str, str]:
    """Role -> voice key. Jim's chapter-0 gold (task2_cast_gold) is authoritative; each page
    role is matched to the gold role it names (the labels use the page's role spellings), and
    the page's own reader is used only where the gold has no such role."""
    from rapidfuzz import fuzz
    p = OUT / "task2" / "reader_ids.json"
    ids = json.loads(p.read_text()).get(r["reading_id"], {}) if p.exists() else {}
    gold = cast_gold(r)
    out = {}
    for c in r.get("cast") or []:
        key = "+".join(f"librivox:{x['id'] or ids[x['name']]}" if (x["id"] or x["name"] in ids) else x["name"]
                       for x in c["readers"])
        for role in c["roles"]:
            role = role.strip()
            if gold and gold["roles"]:
                exact = [g for g in gold["roles"] if g.lower().removeprefix("the ") == role.lower().removeprefix("the ")]
                best = exact[0] if exact else max(gold["roles"], key=lambda g: (fuzz.token_set_ratio(g.lower(), role.lower()),
                                                                              fuzz.ratio(g.lower(), role.lower())))
                if (exact or fuzz.ratio(best.lower(), role.lower()) >= 85) and gold["roles"][best]:
                    key = "+".join(f"librivox:{i}" for i in gold["roles"][best])
            out.setdefault(role, key)
    if gold:
        for g, gids in gold["roles"].items():
            out.setdefault(g, "+".join(f"librivox:{i}" for i in gids))
    if gold and gold["narrators"]:
        out["Narrator"] = "+".join(f"librivox:{i}" for i in gold["narrators"])
    if "Narrator" not in out:
        out["Narrator"] = next((v for k, v in out.items() if "narrator" in k.lower()), "Narrator")
    return out


GROUP = re.compile(r"\b(two|three|four|both|all|several|some|many|everybody|everyone|crowd|chorus|voices|children|"
                   r"boys|girls|men|women|people|others|jury|jurors|gang|board|company|party)\b|\band\b|^the \w+s$", re.I)


def is_group(name: str) -> bool:
    """Group speakers ("the two young Cratchits", "Both Queens", "the gang") are often split
    between several readers inside one quote, so they get no voice key of their own."""
    return bool(name and GROUP.search(name.strip()))


def key_of(role: str | None, name: str, readers: dict) -> str | None:
    if role in (None, "NOT_SPEECH", "UNKNOWN") or (role == "OTHER" and is_group(name)):
        return None
    if role == "OTHER":
        return f"OTHER:{norm_name(name) or '?'}"
    return readers.get(role, f"role:{role}")


def centroid(E: np.ndarray) -> np.ndarray:
    c = E.mean(0)
    c /= np.linalg.norm(c)
    if len(E) >= 5:
        keep = np.argsort(E @ c)[int(len(E) * TRIM):]
        c = E[keep].mean(0)
        c /= np.linalg.norm(c)
    return c


def assign_narrators(rows: list[dict], E: np.ndarray, sec_readers: dict[str, list[str]]) -> dict:
    """Narration voice per section.

    - When the cast has no Narrator and sections list readers on the LibriVox page (Dracula's
      diarists), the narration belongs to them (in Tom Sawyer the listed section readers are not
      the narrator); with several listed readers each narration turn goes to the nearest of them.
    - "Group" sections (no reader listed): the section's narration centroid is compared with the
      cast readers' centroids (from quotes, and from narration of sections with one listed
      reader). If one matches (cosine >= NARR_MATCH), that reader narrates the section (framed
      and first-person narrators); otherwise the cast's Narrator is kept. OTHER keys are not
      candidates: the narrator often voices unlisted characters and quoted writing, so their
      centroids are the narrator's own voice. The match must also beat, by NARR_MARGIN, the
      section's similarity to the narration of the Group sections that match no reader (the cast
      Narrator's voice).

    Unlisted characters (OTHER keys) whose centroid is close to one reader (cosine >= ALIAS) are
    treated as voiced by that reader when scoring agreement (`alias`)."""
    by_sec = collections.defaultdict(list)
    for i, x in enumerate(rows):
        if x["quote"] is None:
            by_sec[x["section"]].append(i)
    out = {}
    for sec, idx in by_sec.items():
        if len(sec_readers.get(sec, [])) == 1:
            for i in idx:
                rows[i]["key"] = sec_readers[sec][0]
            out[sec] = {"key": sec_readers[sec][0], "source": "page"}
    groups = collections.defaultdict(list)
    for i, x in enumerate(rows):
        if x["key"] and not x["key"].startswith("OTHER:") and (x["quote"] is not None or x["section"] in out):
            groups[x["key"]].append(i)
    keys = [k for k, v in groups.items() if len(v) >= MIN_TURNS]
    if not keys:
        return out
    C = np.array([centroid(E[groups[k]]) for k in keys])
    unmatched = [sec for sec, idx in by_sec.items() if sec not in out and not sec_readers.get(sec)
                 and len(idx) >= MIN_TURNS and float(np.max(C @ centroid(E[idx]))) < NARR_MATCH]
    rest = [i for sec in unmatched for i in by_sec[sec]]
    G = centroid(E[rest]) if len(rest) >= MIN_TURNS else None
    # several narrators and no per-section credits (C&P: Mary J and Piotr Nader): group the sections
    # by their narration voice (2-means on section centroids), one key per group; which group is
    # which narrator is decided later (chapter-0 enrollment)
    narr_key = next((rows[i]["key"] for idx in by_sec.values() for i in idx), None)
    if narr_key and "+" in narr_key and not any(sec_readers.get(sec) for sec in by_sec):
        secs = [sec for sec, idx in sorted(by_sec.items()) if sec not in out and len(idx) >= MIN_TURNS]
        if len(secs) >= 4:
            S = np.array([centroid(E[by_sec[sec]]) for sec in secs])
            n_groups = min(narr_key.count("+") + 1, len(secs))
            cent = S[np.linspace(0, len(secs) - 1, n_groups).astype(int)]
            for _ in range(20):
                lab = np.argmax(S @ cent.T, axis=1)
                cent = np.array([centroid(S[lab == g]) if (lab == g).any() else cent[g] for g in range(n_groups)])
            for sec, g in zip(secs, lab):
                for i in by_sec[sec]:
                    rows[i]["key"] = f"{narr_key}#{g + 1}"
                out[sec] = {"key": f"{narr_key}#{g + 1}", "source": "narrator group"}
    for sec, idx in sorted(by_sec.items()):
        if sec in out or len(idx) < MIN_TURNS:
            continue
        cands = [k for k in sec_readers.get(sec, []) if k in keys]
        if len(cands) >= 2:
            sub = C[[keys.index(k) for k in cands]]
            for i in idx:
                rows[i]["key"] = cands[int(np.argmax(sub @ E[i]))]
            out[sec] = {"key": "+".join(cands), "source": "page, per turn"}
            continue
        sims = C @ centroid(E[idx])
        j = int(np.argmax(sims))
        sc = centroid(E[idx])
        g = float(sc @ G) if G is not None else -1.0
        out[sec] = {"key": rows[idx[0]]["key"], "best_voice": keys[j], "sim": round(float(sims[j]), 3),
                    "narration_sim": round(g, 3), "source": "cast"}
        if sims[j] >= NARR_MATCH and sims[j] >= g + NARR_MARGIN:
            out[sec].update(key=keys[j], source="audio")
            for i in idx:
                rows[i]["key"] = keys[j]
    return out


def process(r: dict) -> dict:
    work, rid = r["work"], r["reading_id"]
    turns = json.load(gzip.open(OUT / "task2" / "turns" / work / f"{rid}.json.gz", "rt"))
    z = np.load(OUT / "task2" / "ecapa" / work / f"{rid}.npz")
    emb = {tuple(int(v) for v in i): e for i, e in zip(z["turn_idx"], z["turn_emb"])}
    readers = reader_of(r)
    labels: dict = {}
    rows = []
    for si, sec in enumerate(turns["sections"]):
        if sec["text"] not in labels:
            labels[sec["text"]] = quote_labels(sec["text"])
        for ti, t in enumerate(sec["turns"]):
            if (si, ti) not in emb:
                continue
            if t["quote"] is None:
                role, name = "Narrator", ""
            else:
                lab = labels[sec["text"]].get(t["quote"], {})
                role, name = lab.get("role"), lab.get("name", "")
            rows.append({"section": sec["section"], "turn": ti, "sup": t["sup"], "start": t["start"], "end": t["end"],
                         "quote": t["quote"], "role": role, "name": name, "key": key_of(role, name, readers),
                         "e": emb[(si, ti)]})
    E = np.array([x["e"] for x in rows])
    has_narrator = any("narrator" in role.lower() for c in r.get("cast") or [] for role in c["roles"])
    sec_readers = {} if has_narrator else {
        s["section"]: [f"librivox:{x['id']}" if x["id"] else x["name"] for x in s["readers"]]
        for s in r["sections"] if s.get("readers")}
    gold = cast_gold(r)
    if gold:
        # per-section narrators (Just So) and Group-chapter readers (Dracula) from Jim's gold
        for sec, v in gold["sections"].items():
            cand = v["narrators"] or v["readers"]
            if cand:
                sec_readers[sec] = [f"librivox:{i}" for i in cand]
    narrators = assign_narrators(rows, E, sec_readers)
    groups = collections.defaultdict(list)
    for i, x in enumerate(rows):
        if x["key"]:
            groups[x["key"]].append(i)
    keys = sorted(k for k, v in groups.items() if len(v) >= MIN_TURNS)
    C = np.array([centroid(E[groups[k]]) for k in keys])
    sims = E @ C.T
    for k_i, k in enumerate(keys):
        idx = groups[k]
        for i in idx:
            rest = [j for j in idx if j != i]
            if len(rest) >= MIN_TURNS - 1:
                sims[i, k_i] = float(E[i] @ centroid(E[rest]))
    CC = C @ C.T
    alias = {}
    readers_k = [b for b, k in enumerate(keys) if not k.startswith("OTHER:")]
    for a, k in enumerate(keys):
        if k.startswith("OTHER:") and readers_k:
            b = max(readers_k, key=lambda b: CC[a, b])
            if CC[a, b] >= ALIAS:
                alias[k] = keys[b]
    res = lambda k: alias.get(k, k)
    for i, x in enumerate(rows):
        j = int(np.argmax(sims[i]))
        x["nearest"], x["nearest_sim"] = keys[j], round(float(sims[i, j]), 3)
        x["own_sim"] = round(float(sims[i, keys.index(x["key"])]), 3) if x["key"] in keys else None
        x["agree"] = res(x["key"]) == res(keys[j]) if x["key"] in keys else None
    pairs = [(keys[a], keys[b], round(float(CC[a, b]), 3)) for a in range(len(keys)) for b in range(a + 1, len(keys))
             if CC[a, b] >= SAME_VOICE]
    stats = {}
    for k in keys:
        idx = groups[k]
        roles = collections.Counter(rows[i]["role"] if rows[i]["role"] != "OTHER" else rows[i]["name"] for i in idx)
        stats[k] = {"n": len(idx), "agree": round(sum(rows[i]["agree"] for i in idx) / len(idx), 3),
                    "roles": dict(roles.most_common(4)),
                    "confused_with": collections.Counter(rows[i]["nearest"] for i in idx if not rows[i]["agree"]).most_common(3)}
    for x in rows:
        del x["e"]
    return {"reading_id": rid, "work": work, "keys": stats, "narrators": narrators, "alias": alias, "pairs": sorted(pairs, key=lambda p: -p[2]), "turns": rows}


def write(res: dict) -> None:
    dst = OUT / "task2" / "voice" / res["work"]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{res['reading_id']}.json").write_text(json.dumps(res, ensure_ascii=False))
    rv = OUT / "review" / "task2" / "voice"
    rv.mkdir(parents=True, exist_ok=True)
    rid = res["reading_id"]
    lines = ["key\tn_turns\tagree\troles\tconfused_with"]
    for k, s in sorted(res["keys"].items(), key=lambda kv: -kv[1]["n"]):
        lines.append(f"{k}\t{s['n']}\t{s['agree']:.2f}\t{json.dumps(s['roles'], ensure_ascii=False)}\t{s['confused_with']}")
    (rv / f"{rid}_keys.tsv").write_text("\n".join(lines) + "\n")
    (rv / f"{rid}_pairs.tsv").write_text("key_a\tkey_b\tcosine\n" + "".join(f"{a}\t{b}\t{c}\n" for a, b, c in res["pairs"]))
    dis = ["section\tstart\tend\tsup\tquote\trole\tname\tkey\town_sim\tnearest\tnearest_sim"]
    for x in res["turns"]:
        if x["agree"] is False:
            dis.append("\t".join(str(x[k]) for k in ("section", "start", "end", "sup", "quote", "role", "name", "key",
                                                    "own_sim", "nearest", "nearest_sim")))
    (rv / f"{rid}_disagree.tsv").write_text("\n".join(dis) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", action="append", required=True)
    a = ap.parse_args(argv)
    inv = {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}
    for rid in a.reading:
        res = process(inv[rid])
        write(res)
        n = [x for x in res["turns"] if x["agree"] is not None]
        print(rid, len(res["turns"]), "turns,", len(res["keys"]), "voice keys, agree",
              f"{sum(x['agree'] for x in n) / max(1, len(n)):.1%} of {len(n)}", len(res["pairs"]), "same-voice pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
