"""Chapter review editor, served: edits are saved on the server as you make them.

Serves the built editor bundles under /out/review/task2/chapters/<rid>/ and keeps
/out/review/task2/chapter_edits/<rid>.jsonl as the record. Standard library only.
Meant to be bound to localhost on the host (compose service `review`) and reached through
an ssh tunnel; there is no authentication.

  GET  /                      list of readings with a built editor
  GET  /<rid>/...             the editor and its audio (HTTP Range supported, for seeking)
  GET  /api/<rid>/edits       saved edits (JSON list)
  POST /api/<rid>/edits       {"edits": [...], "removed": [...]}: upsert by key, delete what the editor
                              says was removed; everything else (chapter defaults, language, notes,
                              records the editor couldn't load) is kept, and fields the editor doesn't
                              know (note, basis, voice_style) survive. Changes go to <rid>.history.jsonl.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(os.environ.get("OUT_DIR", "/out"))
CHAPTERS = OUT / "review" / "task2" / "chapters"
EDITS = OUT / "review" / "task2" / "chapter_edits"
BROWSER_TYPES = {"speaker", "merge", "split", "norm", "speaker_span", "text", "boundary"}
RID = re.compile(r"^[A-Za-z0-9_.-]+$")
LOCK = threading.Lock()
MIME = {".html": "text/html; charset=utf-8", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".js": "text/javascript",
        ".css": "text/css", ".json": "application/json", ".wav": "audio/wav", ".ogg": "audio/ogg"}


def key(o: dict) -> tuple:
    t = o["type"]
    if t in ("speaker", "text"):
        return (t, o["sup"], o.get("piece", 0))
    if t in ("norm", "speaker_span", "lang", "mispron", "role_note"):
        return (t, json.dumps(o.get("segs") or [o.get("sup")], sort_keys=True))
    if t == "split":
        return (t, o["sup"], o["char"])
    if t in ("merge", "boundary"):
        return (t, o["sup"])
    if t == "section_default":
        return (t, o["section"])
    return (t, json.dumps(o, sort_keys=True))


def load(rid: str) -> list[dict]:
    p = EDITS / f"{rid}.jsonl"
    return [json.loads(line) for line in p.open()] if p.exists() else []


def store(rid: str, edits: list[dict], removed: list[dict]) -> dict:
    """Upsert the editor's records by key and delete the ones it says were removed; everything
    else (records the editor doesn't manage or couldn't load) is kept."""
    with LOCK:
        old = load(rid)
        by_key = {key(o): o for o in old}
        gone = {key(o) for o in removed if o.get("type") in BROWSER_TYPES}
        upd: dict = {}
        for o in edits:
            if o.get("type") not in BROWSER_TYPES:
                continue
            k = key(o)
            prev = by_key.get(k)
            if prev:   # fields the editor doesn't know about (notes, basis, voice_style) survive
                o = {**{f: v for f, v in prev.items() if f not in o}, **o}
            upd[k] = o
        gone -= set(upd)
        out, added, changed, dropped = [], [], [], []
        for o in old:
            k = key(o)
            if k in gone:
                dropped.append(o)
            elif k in upd:
                if upd[k] != o:
                    changed.append(upd[k])
                out.append(upd.pop(k))
            else:
                out.append(o)
        added = list(upd.values())
        out += added
        if added or changed or dropped:
            EDITS.mkdir(parents=True, exist_ok=True)
            with (EDITS / f"{rid}.history.jsonl").open("a") as h:
                h.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "added": added, "changed": changed,
                                    "removed": dropped}, ensure_ascii=False) + "\n")
            p = EDITS / f"{rid}.jsonl"
            tmp = p.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
            tmp.replace(p)
        return {"total": len(out), "added": len(added), "changed": len(changed), "removed": len(dropped)}


class Handler(BaseHTTPRequestHandler):
    server_version = "review/1"

    def log_message(self, fmt, *args):
        if not self.path.endswith((".mp3", ".m4a")):
            super().log_message(fmt, *args)

    def send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, code: int, obj):
        self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            rids = sorted(p.parent.name for p in CHAPTERS.glob("*/index.html"))
            items = "".join(f'<li><a href="/{html.escape(r)}/">{html.escape(r)}</a></li>' for r in rids)
            return self.send(200, f"<!doctype html><meta charset=utf-8><title>Chapter review</title><ul>{items}</ul>".encode(),
                             MIME[".html"])
        m = re.fullmatch(r"/api/([^/]+)/edits", path)
        if m and RID.match(m.group(1)):
            return self.send_json(200, load(m.group(1)))
        m = re.fullmatch(r"/([^/]+)/(.*)", path)
        if not m or not RID.match(m.group(1)):
            return self.send(404, b"not found", "text/plain")
        rid, rest = m.group(1), m.group(2) or "index.html"
        base = (CHAPTERS / rid).resolve()
        f = (base / rest).resolve()
        if base not in f.parents or not f.is_file():
            return self.send(404, b"not found", "text/plain")
        ctype = MIME.get(f.suffix, "application/octet-stream")
        if f.name == "index.html":
            # live mode: the page takes its saved edits from the server, not from the build
            live = json.dumps({"rid": rid, "saved": load(rid)}, ensure_ascii=False).replace("</", "<\\/")
            body = f.read_bytes().replace(b"<script>", f"<script>window.LIVE = {live};</script>\n<script>".encode(), 1)
            return self.send(200, body, ctype)
        size = f.stat().st_size
        rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if rng and (rng.group(1) or rng.group(2)):
            a = int(rng.group(1)) if rng.group(1) else max(0, size - int(rng.group(2)))
            b = int(rng.group(2)) if rng.group(1) and rng.group(2) else size - 1
            b = min(b, size - 1)
            if a > b:
                return self.send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
            with f.open("rb") as fh:
                fh.seek(a)
                body = fh.read(b - a + 1)
            return self.send(206, body, ctype, {"Content-Range": f"bytes {a}-{b}/{size}", "Accept-Ranges": "bytes"})
        return self.send(200, f.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

    def do_POST(self):
        m = re.fullmatch(r"/api/([^/]+)/edits", self.path.split("?")[0])
        if not m or not RID.match(m.group(1)):
            return self.send(404, b"not found", "text/plain")
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            edits, removed = data["edits"], data.get("removed", [])
            assert isinstance(edits, list) and isinstance(removed, list)
        except Exception as e:  # noqa: BLE001
            return self.send_json(400, {"error": f"bad request: {e}"})
        self.send_json(200, store(m.group(1), edits, removed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"serving {CHAPTERS} on http://{a.host}:{a.port}/", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
