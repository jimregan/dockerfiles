"""Task 2: the authoritative cast of each dramatic reading, from Jim's chapter-0 gold.

`uv run python -m librivox_mult.task2_cast_gold`

Reads `/out/review/task2/cast0_gold/<rid>.txt` (lines `text<TAB>speaker[<TAB>notes]`, `# section NN`
markers) and writes `/out/task2/cast_gold/<rid>.json`:

    {"roles": {role: [librivox ids]}, "narrators": [ids],
     "sections": {section: {"readers": [ids], "narrators": [ids]}}, "unmapped": [names]}

- Cast credits: "Role, read by X." (also "played by", "recorded by", "by", "narrated by"),
  "X reading for Role.", and the split form where the narrator says "Role," and the reader
  says "read by X." on the next line. Several roles in one credit ("A / B", "A, B and C") all
  go to that reader. The reader is the line's speaker.
- "Narrated by X" / "Narration, read by X" / "Narrator, read by X": a narrator (per section
  when inside a `# section` block, else for the whole reading).
- Dracula's Group intros (a bare name line after "... Read by"): that section's readers.

Speaker names map to LibriVox ids through, in order: a `librivox:N` note on the line, the
hand overrides (`reader_id_overrides.tsv`), the reading's page names, `reader_real_names.tsv`,
and names anywhere in the inventory with a single id.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

OUT = Path("/out")
GOLD = OUT / "review" / "task2" / "cast0_gold"
CREDIT = re.compile(r"^(?P<roles>.+?),?\s+(?:read|played|recorded|voiced|narrated)?\s*by\s+(?P<name>.+?)\.?$", re.I)
READING_FOR = re.compile(r"^(?P<name>.+?)\s+(?:reading for|playing|voicing)\s+(?P<roles>.+?)\.?$", re.I)
NARR = re.compile(r"^(?:and\s+)?(?:narrated by|narration,? read by|narrator,? read by|the narrator,? read by)\b", re.I)
HEADER = re.compile(r"librivox recording|cast of characters|dramatis|^end of|^chapter|credits of|^introduction", re.I)


def name_index(inv: list[dict]) -> tuple[dict, dict]:
    """Global name -> id (unique only) and per-reading name -> id."""
    glob: dict = collections.defaultdict(set)
    per: dict = collections.defaultdict(dict)
    for r in inv:
        people = (r["readers"] + [y for s in r["sections"] for y in s["readers"]]
                  + [y for c in r.get("cast") or [] for y in c["readers"]] + (r.get("coordinators") or []))
        for y in people:
            if y.get("id"):
                n = y["name"].strip(" ,.").lower()
                glob[n].add(y["id"])
                per[r["reading_id"]][n] = y["id"]
    rn = OUT / "review" / "task2" / "reader_real_names.tsv"
    if rn.exists():
        for ln in rn.read_text().splitlines()[1:]:
            f = ln.split("\t")
            if len(f) >= 3 and f[1].strip().isdigit():
                for n in (f[0], f[2]):
                    n = re.sub(r"\s*\(.*?\)", "", n).strip(" ,.").lower()
                    if n:
                        glob[n].add(int(f[1]))
    ov = OUT / "review" / "task2" / "reader_id_overrides.tsv"
    if ov.exists():
        for ln in ov.read_text().splitlines()[1:]:
            f = ln.split("\t")
            if len(f) >= 3 and f[2].strip().isdigit():
                per[f[0]][f[1].strip(" ,.").lower()] = int(f[2])
    return {n: next(iter(v)) for n, v in glob.items() if len(v) == 1}, per


def split_roles(s: str) -> list[str]:
    s = re.sub(r"^(?:the role of|the part of)\s+", "", s.strip(), flags=re.I)
    parts = re.split(r"\s*/\s*|,\s*(?:and\s+)?|\s+and\s+(?!the\b)", s)
    return [p.strip(" .") for p in parts if p.strip(" .")]


def parse(rid: str, lines: list[str], glob: dict, per: dict) -> dict:
    out = {"roles": collections.defaultdict(list), "narrators": [], "sections": {}, "unmapped": []}
    sec = None
    pending_role = None
    after_read_by = False

    def lid(speaker: str, notes: str) -> int | None:
        m = re.search(r"librivox:(\d+)", notes)
        if m:
            return int(m.group(1))
        n = speaker.strip(" .,").lower()
        if not n or n == "?":
            return None
        i = per.get(rid, {}).get(n) or glob.get(n)
        if i is None:
            out["unmapped"].append(speaker)
        return i

    def add(d: list, i):
        if i is not None and i not in d:
            d.append(i)

    for ln in lines:
        if ln.startswith("#"):
            m = re.search(r"section (\w+)", ln)
            sec = m.group(1) if m else None
            if sec:
                out["sections"].setdefault(sec, {"readers": [], "narrators": []})
            continue
        f = ln.split("\t")
        text, speaker, notes = f[0].strip(), (f[1] if len(f) > 1 else ""), ("\t".join(f[2:]) if len(f) > 2 else "")
        i = lid(speaker, notes)
        if text.lower().endswith("read by") and HEADER.search(text):
            after_read_by = True
            continue
        nm = re.search(r"(?:narrated by|narration,? read by|narrator,? read by)\s+(.+?)\.?$", text, re.I)
        if NARR.search(text) or (HEADER.search(text) and nm):
            # the narrator named in the credit (the line's speaker may be someone else saying it)
            named = per.get(rid, {}).get(nm.group(1).strip(" .,").lower()) or glob.get(nm.group(1).strip(" .,").lower()) if nm else None
            add(out["sections"][sec]["narrators"] if sec else out["narrators"], named or i)
            continue
        if pending_role and re.match(r"^(?:read|played|recorded|voiced)\s+by\b", text, re.I):
            for role in split_roles(pending_role):
                add(out["roles"][role], i)
            pending_role = None
            continue
        pending_role = None
        m = READING_FOR.match(text)
        if m:
            for role in split_roles(m.group("roles")):
                add(out["roles"][role], i)
            continue
        m = CREDIT.match(text)
        if m and not HEADER.search(text):
            roles = split_roles(m.group("roles"))
            if roles and roles[0].lower() in ("narration", "narrator", "the narrator", "additional narration"):
                add(out["sections"][sec]["narrators"] if sec else out["narrators"], i)
                continue
            for role in roles:
                add(out["roles"][role], i)
            continue
        if text.endswith(",") and not HEADER.search(text):
            pending_role = text.rstrip(",")
            continue
        if after_read_by and sec and re.match(r"^[A-Z][\w.' -]*\.?$", text) and len(text.split()) <= 4:
            add(out["sections"][sec]["readers"], i)
    out["roles"] = dict(out["roles"])
    out["unmapped"] = sorted(set(out["unmapped"]))
    return out


def main(argv: list[str] | None = None) -> int:
    inv = [json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()]
    glob, per = name_index(inv)
    dst = OUT / "task2" / "cast_gold"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(GOLD.glob("lv*.txt")):
        if f.stem.endswith(".prev") or ".prev" in f.name:
            continue
        rid = f.stem
        res = parse(rid, f.read_text().splitlines(), glob, per)
        (dst / f"{rid}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
        n_sec = sum(1 for v in res["sections"].values() if v["readers"] or v["narrators"])
        print(f"{rid}: {len(res['roles'])} roles, {len(res['narrators'])} narrators, {n_sec} sections, "
              f"unmapped {res['unmapped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
