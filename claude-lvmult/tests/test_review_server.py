import json

from librivox_mult import review_server as rs


def test_store_upserts_removes_and_keeps(tmp_path, monkeypatch):
    monkeypatch.setattr(rs, "EDITS", tmp_path)
    old = [{"type": "speaker", "sup": "a", "piece": 0, "speaker": "X", "role": "", "note": "keep me"},
           {"type": "norm", "segs": [{"sup": "a", "start": 0, "end": 2}], "text": "do", "spoken": "doing", "cls": "NONE"},
           {"type": "section_default", "section": "01", "speaker": "mb"},
           {"type": "text", "sup": "b", "piece": 0, "text": "unloadable"}]
    (tmp_path / "r.jsonl").write_text("".join(json.dumps(o) + "\n" for o in old))
    edits = [{"type": "speaker", "sup": "a", "piece": 0, "speaker": "Y", "role": ""},
             {"type": "split", "sup": "a", "char": 4}]
    removed = [old[1]]
    r = rs.store("r", edits, removed)
    got = {rs.key(o): o for o in rs.load("r")}
    assert r == {"total": 4, "added": 1, "changed": 1, "removed": 1}
    assert got[("speaker", "a", 0)] == {"type": "speaker", "sup": "a", "piece": 0, "speaker": "Y", "role": "", "note": "keep me"}
    assert ("section_default", "01") in got and ("text", "b", 0) in got and ("split", "a", 4) in got
    assert not any(k[0] == "norm" for k in got)
    assert (tmp_path / "r.history.jsonl").exists()
