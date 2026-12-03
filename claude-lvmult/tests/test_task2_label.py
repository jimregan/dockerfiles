from librivox_mult.task2_label import SPECIAL, cast_roles, resolve_role, chapter_requests, schema, write_labels


def d1():
    text = "Heading\n“Hi,” said Ann. “Bye.”\nNo quotes here."
    return {"text": text,
            "blocks": [{"division": 1, "kind": "heading", "char_start": 0, "char_end": 7},
                       {"division": 1, "kind": "para", "char_start": 8, "char_end": 30},
                       {"division": 2, "kind": "para", "char_start": 31, "char_end": 46}],
            "quotes": [{"start": 8, "end": 13, "level": 0, "block": 1, "closed": True},
                       {"start": 9, "end": 11, "level": 1, "block": 1, "closed": True},
                       {"start": 24, "end": 30, "level": 0, "block": 1, "closed": True}]}


def test_roles_split_and_narrator_last():
    r = {"cast": [{"roles": ["Ann", "Narrator"]}, {"roles": ["Bob"]}, {"roles": ["Ann"]},
                  {"roles": ["Minor characters read by"]}, {"roles": ["Amy (Amelia", "Ames)"]}]}
    assert cast_roles([r]) == ["Ann", "Bob", "Amy (Amelia / Ames)"] + SPECIAL


def test_chapter_request_marks_top_level_quotes():
    rq = chapter_requests(d1(), "pg1", 1, ["Ann"] + SPECIAL)[0]
    assert rq["custom_id"] == "pg1-d001"
    assert rq["quote_idx"] == [0, 2]
    assert "[Q1]“Hi,” said Ann. [Q2]“Bye.”" in rq["user"]
    assert "Q1 to Q2" in rq["user"]
    assert chapter_requests(d1(), "pg1", 2, ["Ann"] + SPECIAL) == []


def test_schema_enum_and_write_labels(tmp_path):
    s = schema(["Ann"] + SPECIAL)
    assert s["properties"]["labels"]["items"]["properties"]["speaker"]["enum"][0] == "Ann"
    rq = chapter_requests(d1(), "pg1", 1, ["Ann"] + SPECIAL)[0]
    raw = '{"labels": [{"q": 1, "name": "Ann", "speaker": "Ann", "evidence": "tag", "confidence": "high"}]}'
    out = write_labels(tmp_path, rq, raw, {"provider": "test"})
    assert out["quotes"][0]["quote"] == 0 and out["quotes"][0]["speaker"] == "Ann"
    assert out["missing"] == 1 and (tmp_path / "pg1-d001.json").exists()


def test_resolve_role_prefers_name():
    roles = ["Oliver Twist", "Mr Brownlow"] + SPECIAL
    assert resolve_role("Mr. Bumble", "Mr Brownlow", roles) == "OTHER"
    assert resolve_role("Oliver", "OTHER", roles) == "Oliver Twist"
    assert resolve_role("the old gentleman", "Mr Brownlow", roles) == "Mr Brownlow"
    assert resolve_role("", "NOT_SPEECH", roles) == "NOT_SPEECH"


def test_long_chapter_split_with_context(monkeypatch):
    import librivox_mult.task2_label as m
    monkeypatch.setattr(m, "LOCAL_CTX", 2500)
    para = "“Hello there,” said Ann. " * 20
    text, blocks, quotes = "", [], []
    for i in range(6):
        c0 = len(text)
        quotes.append({"start": c0, "end": c0 + 14, "level": 0, "block": i, "closed": True})
        text += para + "\n"
        blocks.append({"division": 1, "kind": "para", "char_start": c0, "char_end": len(text) - 1})
    rqs = m.chapter_requests({"text": text, "blocks": blocks, "quotes": quotes}, "pg1", 1, ["Ann"] + SPECIAL)
    assert len(rqs) > 1 and rqs[1]["custom_id"] == "pg1-d001-p2"
    assert sum(len(r["quote_idx"]) for r in rqs) == 6
    assert "context only" in rqs[1]["user"] and "context only" not in rqs[0]["user"]


def test_resolve_role_trusts_claude_and_prefixes():
    roles = ["Huckleberry Finn", "Ellen Dean"] + SPECIAL
    assert resolve_role("Nelly", "Ellen Dean", roles, trust_speaker=True) == "Ellen Dean"
    assert resolve_role("Huck", "OTHER", roles) == "Huckleberry Finn"
