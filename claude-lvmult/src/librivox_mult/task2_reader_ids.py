"""Task 2: LibriVox reader ids for cast readers whose page entry has none.

`uv run python -m librivox_mult.task2_reader_ids`

A reader's id is the one in the page's link to them (`/reader/N` or `people_public.php?peopleid=N`);
speaker text does not matter as long as it maps to that id (Jim, 2026-11-30). Cast readers with no
link are listed with ids that the same name has elsewhere in the inventory, as suggestions only.
Hand-found ids (readers missing from the page HTML) come from `/out/review/task2/reader_id_overrides.tsv`.

Writes `/out/task2/reader_ids.json` ({reading_id: {name: id}}) and
`/out/review/task2/reader_ids.tsv` (every cast reader: id from the page link, or a suggestion / unresolved) for hand completion.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

OUT = Path("/out")


def main(argv: list[str] | None = None) -> int:
    inv = [json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()]
    name2id = collections.defaultdict(set)
    for r in inv:
        people = (r["readers"] + [y for s in r["sections"] for y in s["readers"]]
                  + [y for c in r.get("cast") or [] for y in c["readers"]] + (r.get("coordinators") or []))
        for x in people:
            if x.get("id"):
                name2id[x["name"].strip().lower()].add(x["id"])
    out, rows = {}, ["reading_id\tname\tlibrivox_id\tsource\troles"]
    for r in inv:
        if not r.get("dramatic"):
            continue
        m = out.setdefault(r["reading_id"], {})
        for c in r["cast"]:
            for x in c["readers"]:
                ids = name2id.get(x["name"].strip().lower(), set())
                if x["id"]:
                    rid, src = x["id"], "page"
                else:
                    rid, src = None, ("suggested by name: " + ",".join(map(str, sorted(ids)))) if ids else "unresolved"
                if rid:
                    m[x["name"]] = rid
                rows.append(f"{r['reading_id']}\t{x['name']}\t{rid or ''}\t{src}\t{' / '.join(c['roles'])}")
    ov = OUT / "review" / "task2" / "reader_id_overrides.tsv"
    if ov.exists():
        for line in ov.read_text().splitlines()[1:]:
            rid_, name, lid, src = line.split("\t")[:4]
            out.setdefault(rid_, {})[name] = int(lid)
            rows.append(f"{rid_}\t{name}\t{lid}\thand: {src}\t")
    (OUT / "task2").mkdir(exist_ok=True)
    (OUT / "task2" / "reader_ids.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    (OUT / "review" / "task2" / "reader_ids.tsv").write_text("\n".join(rows) + "\n")
    c = collections.Counter(x.split("\t")[3].split()[0] for x in rows[1:])
    print(dict(c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
