"""Task 2: quote attribution labels from an LLM (Claude via the Batch API, or the local LLM).

    uv run --extra label python -m librivox_mult.task2_label build --reading lv5009 --section 02 ...
    uv run --extra label python -m librivox_mult.task2_label submit --name pilot
    uv run --extra label python -m librivox_mult.task2_label collect --name pilot
    uv run python -m librivox_mult.task2_label local --name pilot --pass 1

Labels belong to the text, not the reading: one request per Stage 1 division (chapter) of a
Gutenberg text. The chapter text goes in with every top-level quote marked `[Qn]`, along with
the cast list's roles. The answer is JSON: speaker, evidence and confidence for each quote.

- `build` writes `/out/task2/labels/requests/<name>.jsonl` (one request per text/division)
  and prints a token and cost estimate. `--reading` without `--section` takes every division
  the reading covers; `--all-dramatic` covers every dramatic text.
- `submit` sends the requests to the Message Batches API (Claude Opus 5.5). The API key is
  read from `--api-key-file` and is never taken from the environment.
- `collect` downloads finished batch results to `/out/task2/labels/claude/<custom_id>.json`.
- `resolve` recomputes `role` in existing label files: the cast role matched from the free-text
  `name`, falling back to the model's `speaker` only for descriptions ("the old gentleman").
- `render` writes `/out/review/task2/labels_inline/<custom_id>.txt`: the chapter text with each
  quote wrapped in `{Qn claude|local-p1|local-p2 (names)}…{/Qn}`, `!!` where they disagree.
- `local` runs the same prompt and schema against `$LLM_BASE_URL` (OpenAI-compatible) and
  writes `/out/task2/labels/local-p<pass>/<custom_id>.json`.

All steps skip work already done unless `--force` is given.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path("/out")
LAB = OUT / "task2" / "labels"
MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000
KEY_FILE = "/run/secrets/anthropic_pipeline_key"
PRICE_IN, PRICE_OUT = 2.0, 10.0
OUT_PER_QUOTE = 50
LOCAL_CTX = 16384
CONTEXT_PARAS = 3
SPECIAL = ["Narrator", "OTHER", "NOT_SPEECH", "UNKNOWN"]
POOLED = re.compile(r"read by|^(minor|various|other)\b", re.I)

SYSTEM = """You attribute direct speech in a novel to the character who speaks it.

The user message gives a cast list (the roles of a dramatic audiobook reading) and one chapter
in which every top-level quotation is marked with an id such as [Q7] just before its opening
quotation mark. For every marked quote, answer:

- name: who speaks it, as the text names or describes them ("Mr. Bumble", "the stationmaster");
  "" for NOT_SPEECH.
- speaker: the cast role that speaks it, spelled exactly as in the cast list. Use
  "Narrator" for quoted material in the narrator's own voice (a first-person narrator's speech
  is the role that narrator is listed as, if it is listed). Use "OTHER" for a character not
  in the cast list (minor characters are not listed), as named in name. Use "NOT_SPEECH" for
  quotation marks that are not anyone's speech (titles, words mentioned, scare quotes, signs).
  Use "UNKNOWN" only if the chapter gives no way to tell. Never map a character to a
  different cast role because the two seem similar: a character not listed is OTHER.
- evidence: "tag" if a speech tag next to the quote names the speaker ("said Marilla"),
  "context" if it follows from turn-taking or content, "guess" otherwise.
- confidence: "high", "medium" or "low".

A quote interrupted by a speech tag is often split into two marked quotes; give both the
same speaker. Answer every id exactly once, in order."""


def schema(roles: list[str]) -> dict:
    item = {"type": "object", "additionalProperties": False,
            "required": ["q", "name", "speaker", "evidence", "confidence"],
            "properties": {"q": {"type": "integer"},
                           "name": {"type": "string"},
                           "speaker": {"type": "string", "enum": roles},
                           "evidence": {"type": "string", "enum": ["tag", "context", "guess"]},
                           "confidence": {"type": "string", "enum": ["high", "medium", "low"]}}}
    return {"type": "object", "additionalProperties": False, "required": ["labels"],
            "properties": {"labels": {"type": "array", "items": item}}}


def cast_roles(readings: list[dict]) -> list[str]:
    roles = []
    for r in readings:
        for c in r.get("cast") or []:
            for role in [" / ".join(c["roles"])] if any("(" in x and ")" not in x for x in c["roles"]) else c["roles"]:
                role = role.strip()
                if role and role.lower() != "narrator" and not POOLED.search(role) and role not in roles:
                    roles.append(role)
    return roles + SPECIAL


def _too_long(n_chars: int, n_quotes: int) -> bool:
    return (n_chars + len(SYSTEM)) / 3.6 + n_quotes * OUT_PER_QUOTE + 1000 > LOCAL_CTX


def chapter_requests(d1: dict, text_id: str, div: int, roles: list[str]) -> list[dict]:
    """One request per chapter; chapters too long for the local LLM's context are split at
    paragraph boundaries into parts (`-pN`), each with the previous CONTEXT_PARAS paragraphs
    unmarked as context."""
    s = d1["text"]
    bidx = [i for i, b in enumerate(d1["blocks"]) if b["division"] == div and b["kind"] != "toc"]
    bset = set(bidx)
    quotes = [(i, q) for i, q in enumerate(d1["quotes"]) if q["level"] == 0 and q["block"] in bset]
    if not quotes:
        return []
    by_block: dict = {}
    for i, q in quotes:
        by_block.setdefault(q["block"], []).append((q["start"], i))
    plain = {bi: re.sub(r"\s*\n\s*", " ", s[d1["blocks"][bi]["char_start"]:d1["blocks"][bi]["char_end"]]).strip() for bi in bidx}
    total = sum(len(plain[bi]) for bi in bidx)
    k = 1
    while k < len(bidx) and _too_long(total / k, len(quotes) / k):
        k += 1
    parts, cur, size = [], [], 0
    for bi in bidx:
        if cur and size + len(plain[bi]) > total / k * 1.05 and len(parts) < k - 1:
            parts.append(cur)
            cur, size = [], 0
        cur.append(bi)
        size += len(plain[bi])
    parts.append(cur)
    out = []
    for pn, part in enumerate(parts, 1):
        qidx, paras = [], []
        for bi in part:
            b, pos, txt = d1["blocks"][bi], d1["blocks"][bi]["char_start"], []
            for start, qi in sorted(by_block.get(bi, [])):
                qidx.append(qi)
                txt += [s[pos:start], f"[Q{len(qidx)}]"]
                pos = start
            txt.append(s[pos:b["char_end"]])
            paras.append(re.sub(r"\s*\n\s*", " ", "".join(txt)).strip())
        if not qidx:
            continue
        ctx = ""
        if pn > 1:
            prev = [plain[bi] for bi in parts[pn - 2][-CONTEXT_PARAS:]]
            ctx = "Preceding paragraphs (context only, not to be labelled):\n\n" + "\n\n".join(prev) + "\n\n"
        user = ("Cast list: " + "; ".join(roles[:-len(SPECIAL)]) + "\n\n" + ctx
                + ("Chapter:" if len(parts) == 1 else f"Chapter, part {pn} of {len(parts)}:") + "\n\n"
                + "\n\n".join(paras) + f"\n\nLabel quotes Q1 to Q{len(qidx)}.")
        cid = f"{text_id}-d{div:03d}" + (f"-p{pn}" if len(parts) > 1 else "")
        out.append({"custom_id": cid, "text": text_id, "division": div, "part": pn, "n_parts": len(parts),
                    "quote_idx": qidx, "roles": roles, "user": user})
    return out


def load_inventory() -> dict:
    return {json.loads(x)["reading_id"]: json.loads(x) for x in (OUT / "inventory.jsonl").read_text().splitlines()}


def divisions_for(r: dict, sections: set[str] | None) -> dict[str, set[int]]:
    s3 = json.load(open(OUT / "stage3" / r["work"] / f"{r['reading_id']}.json"))
    out: dict = {}
    for s in s3["sections"]:
        if s.get("start") is None or (sections and s["section"] not in sections):
            continue
        out.setdefault(s["text"], set()).update(range(s["start"]["division"], s["end"]["division"] + 1))
    return out


def cmd_build(a) -> int:
    inv = load_inventory()
    readings = [r for r in inv.values() if r.get("dramatic")] if a.all_dramatic else [inv[x] for x in a.reading]
    want: dict = {}
    for r in readings:
        if a.all_dramatic:
            for t in r["texts"]:
                want.setdefault(t, {"divs": None, "readings": []})["readings"].append(r)
        else:
            for t, divs in divisions_for(r, set(a.section) if a.section else None).items():
                w = want.setdefault(t, {"divs": set(), "readings": []})
                w["divs"] |= divs
                w["readings"].append(r)
    reqs = []
    for t, w in sorted(want.items()):
        d1 = json.load(gzip.open(OUT / "stage1" / f"{t}.json.gz", "rt"))
        roles = cast_roles(w["readings"])
        divs = w["divs"] if w["divs"] is not None else sorted({b["division"] for b in d1["blocks"]})
        for div in sorted(divs):
            reqs += chapter_requests(d1, t, div, roles)
    dst = LAB / "requests" / f"{a.name}.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(r) + "\n" for r in reqs))
    n_in = sum(len(SYSTEM) + len(r["user"]) for r in reqs) / 4
    n_q = sum(len(r["quote_idx"]) for r in reqs)
    n_out = n_q * OUT_PER_QUOTE
    print(f"{dst}: {len(reqs)} requests, {n_q} quotes, ~{n_in / 1e3:.0f}k input, ~{n_out / 1e3:.0f}k output tokens, "
          f"~${(n_in * PRICE_IN + n_out * PRICE_OUT) / 1e6:.2f} with Batch pricing")
    return 0


def read_requests(name: str) -> list[dict]:
    return [json.loads(x) for x in (LAB / "requests" / f"{name}.jsonl").read_text().splitlines()]


def claude_client(key_file: str):
    import anthropic
    return anthropic.Anthropic(api_key=Path(key_file).read_text().strip())


def cmd_submit(a) -> int:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    state = LAB / "batches" / f"{a.name}.json"
    if state.exists() and not a.force:
        print("already submitted:", json.loads(state.read_text())["batch_id"])
        return 0
    done = LAB / "claude"
    reqs = [r for r in read_requests(a.name) if a.force or not (done / f"{r['custom_id']}.json").exists()]
    if not reqs:
        print("nothing to submit")
        return 0
    system = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    batch = claude_client(a.api_key_file).messages.batches.create(requests=[
        Request(custom_id=r["custom_id"], params=MessageCreateParamsNonStreaming(
            model=MODEL, max_tokens=MAX_TOKENS, system=system,
            thinking={"type": "adaptive"}, output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": schema(r["roles"])}},
            messages=[{"role": "user", "content": r["user"]}])) for r in reqs])
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"batch_id": batch.id, "n": len(reqs), "model": MODEL, "effort": EFFORT,
                                 "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    print("submitted", batch.id, len(reqs), "requests")
    return 0


TITLES = {"mr", "mrs", "miss", "ms", "dr", "doctor", "master", "mister", "sir", "lady", "the", "old", "young", "little"}


def _toks(x: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+", x.lower()) if t not in TITLES]


def _sub(a: list[str], b: list[str]) -> bool:
    return all(any(x == y or (len(x) >= 3 and y.startswith(x)) for y in b) for x in a)


def resolve_role(name: str | None, speaker: str | None, roles: list[str], trust_speaker: bool = False) -> str | None:
    """Cast role for a label. Claude's own mapping is trusted (it handles nicknames and titles:
    "Huck", "Nelly", "the King"). For local models, which map unlisted characters onto cast
    roles, the role comes from the free-text name, and the model's mapping is used only when the
    name is a description ("the old gentleman") rather than a proper name."""
    if trust_speaker or not name:
        return speaker
    nt = _toks(name)
    hits = [r for r in roles[:-len(SPECIAL)] if nt and (_sub(nt, _toks(r)) or _sub(_toks(r), nt))]
    if len(hits) == 1:
        return hits[0]
    if hits:
        return speaker if speaker in hits else "UNKNOWN"
    proper = any(w[:1].isupper() for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in TITLES)
    if proper or speaker in ("UNKNOWN", "NOT_SPEECH"):
        return "Narrator" if speaker == "Narrator" else "OTHER"
    return speaker


def write_labels(dst: Path, rq: dict, raw: str, meta: dict) -> dict:
    labels = json.loads(raw)["labels"]
    by_q = {x["q"]: x for x in labels}
    out = {"custom_id": rq["custom_id"], "text": rq["text"], "division": rq["division"], **meta, "quotes": []}
    for n, qi in enumerate(rq["quote_idx"], 1):
        x = by_q.get(n)
        out["quotes"].append({"quote": qi, "n": n, **({k: x.get(k) for k in ("name", "speaker", "other_name", "evidence", "confidence") if k in x}
                                                      if x else {"speaker": None})})
    for q in out["quotes"]:
        q["role"] = resolve_role(q.get("name", q.get("other_name")), q["speaker"], rq["roles"],
                                 meta.get("provider") == "claude")
    out["missing"] = sum(1 for q in out["quotes"] if q["speaker"] is None)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{rq['custom_id']}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def cmd_collect(a) -> int:
    state = json.loads((LAB / "batches" / f"{a.name}.json").read_text())
    client = claude_client(a.api_key_file)
    b = client.messages.batches.retrieve(state["batch_id"])
    if b.processing_status != "ended":
        print(b.processing_status, b.request_counts)
        return 1
    reqs = {r["custom_id"]: r for r in read_requests(a.name)}
    usage = {"input": 0, "cache_read": 0, "output": 0}
    bad = []
    for res in client.messages.batches.results(state["batch_id"]):
        if res.result.type != "succeeded":
            bad.append((res.custom_id, res.result.type))
            continue
        msg = res.result.message
        u = msg.usage
        usage["input"] += u.input_tokens + (u.cache_creation_input_tokens or 0)
        usage["cache_read"] += u.cache_read_input_tokens or 0
        usage["output"] += u.output_tokens
        if msg.stop_reason != "end_turn":
            bad.append((res.custom_id, msg.stop_reason))
            continue
        text = next(x.text for x in msg.content if x.type == "text")
        write_labels(LAB / "claude", reqs[res.custom_id], text,
                     {"provider": "claude", "model": msg.model, "effort": EFFORT, "batch_id": state["batch_id"],
                      "usage": {"input": u.input_tokens, "output": u.output_tokens}})
    cost = (usage["input"] * PRICE_IN + usage["cache_read"] * PRICE_IN / 10 + usage["output"] * PRICE_OUT) / 1e6
    state.update(usage=usage, cost_usd=round(cost, 2), failed=bad)
    (LAB / "batches" / f"{a.name}.json").write_text(json.dumps(state, indent=1))
    print(f"collected; usage {usage}; ~${cost:.2f}; failed {bad}")
    return 0


def _local_call(base: str, rq: dict, a, lo: int, hi: int) -> tuple[dict | None, dict]:
    user = rq["user"]
    if (lo, hi) != (1, len(rq["quote_idx"])):
        user = user.rsplit("\n\nLabel quotes", 1)[0] + f"\n\nLabel only quotes Q{lo} to Q{hi}."
    room = LOCAL_CTX - int((len(SYSTEM) + len(user)) / 3.6) - 128
    body = {"model": "local", "max_tokens": max(1024, room), "temperature": a.temperature, "seed": a.pass_,
            "chat_template_kwargs": {"enable_thinking": a.thinking},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "labels", "schema": schema(rq["roles"]), "strict": True}}}
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=1800))
    except urllib.error.HTTPError as e:
        return None, {"error": f"HTTP {e.code} {e.read()[:200]!r}"}
    try:
        return json.loads(resp["choices"][0]["message"]["content"]), resp
    except json.JSONDecodeError:
        return None, {"error": resp["choices"][0].get("finish_reason"), "usage": resp.get("usage")}


def cmd_local(a) -> int:
    """Quotes are labelled in one call; if the answer does not fit, in halves (then quarters ...)."""
    base = os.environ.get("LLM_BASE_URL", "http://llm:8000/v1").rstrip("/")
    dst = LAB / f"local-p{a.pass_}"
    for rq in read_requests(a.name):
        if (dst / f"{rq['custom_id']}.json").exists() and not a.force:
            continue
        todo, labels, usage, ok, model = [(1, len(rq["quote_idx"]))], [], [], True, None
        while todo:
            lo, hi = todo.pop(0)
            got, resp = _local_call(base, rq, a, lo, hi)
            if got is None and hi > lo:
                mid = (lo + hi) // 2
                todo[:0] = [(lo, mid), (mid + 1, hi)]
                continue
            if got is None:
                ok = False
                print(rq["custom_id"], f"Q{lo}", "FAILED", resp, flush=True)
                continue
            labels += [x for x in got["labels"] if lo <= x["q"] <= hi]
            usage.append(resp.get("usage"))
            model = resp.get("model")
        out = write_labels(dst, rq, json.dumps({"labels": labels}),
                           {"provider": "local", "model": model, "pass": a.pass_, "usage": usage, "complete": ok})
        print(rq["custom_id"], len(out["quotes"]), "quotes,", out["missing"], "missing", flush=True)
    return 0


def cmd_resolve(a) -> int:
    roles = {r["custom_id"]: r["roles"] for r in read_requests(a.name)}
    for d in sorted(p for p in LAB.iterdir() if p.is_dir() and p.name not in ("requests", "batches")):
        for f in d.glob("*.json"):
            lab = json.loads(f.read_text())
            if lab["custom_id"] not in roles:
                continue
            for q in lab["quotes"]:
                q["role"] = resolve_role(q.get("name", q.get("other_name")), q["speaker"], roles[lab["custom_id"]],
                                         lab.get("provider") == "claude")
            f.write_text(json.dumps(lab, ensure_ascii=False, indent=1))
    return 0


def cmd_render(a) -> int:
    """Chapter text with each quote wrapped as {Qn role1|role2|...}“...”{/Qn}; '!!' marks disagreement."""
    dst = OUT / "review" / "task2" / "labels_inline"
    dst.mkdir(parents=True, exist_ok=True)
    provs = [p for p in sorted(LAB.iterdir()) if p.is_dir() and p.name not in ("requests", "batches") and not p.name.endswith("_v0")]
    cache: dict = {}
    for rq in read_requests(a.name):
        labs = {}
        for p in provs:
            f = p / f"{rq['custom_id']}.json"
            if f.exists():
                labs[p.name] = {q["quote"]: q for q in json.loads(f.read_text())["quotes"]}
        if not labs:
            continue
        if rq["text"] not in cache:
            cache[rq["text"]] = json.load(gzip.open(OUT / "stage1" / f"{rq['text']}.json.gz", "rt"))
        d1 = cache[rq["text"]]
        s, marks = d1["text"], []
        for n, qi in enumerate(rq["quote_idx"], 1):
            q = d1["quotes"][qi]
            end = q["end"] if q["closed"] else d1["blocks"][q["block"]]["char_end"]
            roles = [labs[p][qi].get("role") or labs[p][qi]["speaker"] if qi in labs[p] else "-" for p in labs]
            names = {labs[p][qi].get("name") or labs[p][qi].get("other_name") for p in labs if qi in labs[p]} - {"", None}
            tag = "|".join(roles) + (" !!" if len(set(roles)) > 1 else "") + (f" ({'; '.join(sorted(names))})" if names else "")
            marks += [(q["start"], 0, f"{{Q{n} {tag}}}"), (end, 1, f"{{/Q{n}}}")]
        qs = [d1["quotes"][qi] for qi in rq["quote_idx"]]
        blocks = [b for b in d1["blocks"] if b["division"] == rq["division"] and b["kind"] != "toc"]
        if rq.get("n_parts", 1) > 1:
            blocks = [d1["blocks"][qs[0]["block"]], d1["blocks"][qs[-1]["block"]]]
        lo, hi = blocks[0]["char_start"], blocks[-1]["char_end"]
        out, pos = [], lo
        for c, _, m in sorted(marks):
            out += [s[pos:c], m]
            pos = c
        out.append(s[pos:hi])
        head = f"# {rq['custom_id']}  order: {' | '.join(labs)}\n\n"
        (dst / f"{rq['custom_id']}.txt").write_text(head + "".join(out))
    print(dst)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--reading", action="append", default=[])
    b.add_argument("--section", action="append")
    b.add_argument("--all-dramatic", action="store_true")
    for n in ("submit", "collect"):
        p = sub.add_parser(n)
        p.add_argument("--name", required=True)
        p.add_argument("--api-key-file", default=KEY_FILE)
        p.add_argument("--force", action="store_true")
    sub.add_parser("resolve").add_argument("--name", required=True)
    sub.add_parser("render").add_argument("--name", required=True)
    lo = sub.add_parser("local")
    lo.add_argument("--name", required=True)
    lo.add_argument("--pass", dest="pass_", type=int, default=1)
    lo.add_argument("--temperature", type=float, default=0.7)
    lo.add_argument("--max-tokens", type=int, default=6000)
    lo.add_argument("--thinking", action="store_true")
    lo.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    return {"build": cmd_build, "submit": cmd_submit, "collect": cmd_collect, "local": cmd_local, "resolve": cmd_resolve, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
