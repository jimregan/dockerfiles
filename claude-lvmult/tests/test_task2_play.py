from librivox_mult.task2_play import parse, resolve, tag_shape

ROLES = ["Stage Directions", "Lewis Carroll", "Alice", "Tweedle Dee", "Tweedle Dum", "Humpty Dumpty",
         "Cheshire Cat", "Caterpillar", "Red Queen", "White Queen", "Queen of Hearts", "March Hare", "Mad Hatter"]


def test_tag_shape():
    assert tag_shape("Alice") and tag_shape("March Hare and Hatter")
    assert not tag_shape("Oh!") and not tag_shape("CURTAIN") and not tag_shape("[Alice yawns.]")
    assert not tag_shape("Larger Image")


def test_resolve():
    assert resolve("Carroll", ROLES) == "Lewis Carroll"
    assert resolve("Cat", ROLES) == "Cheshire Cat"
    assert resolve("Dum", ROLES) == "Tweedle Dum"
    assert resolve("Queen", ROLES) is None
    assert resolve("March Hare and Hatter", ROLES) is None


def test_parse_speech_and_directions():
    text = "Alice\nHello. [She bows.] Bye.\nCarroll\nHi."
    blocks, pos = [], 0
    for line in text.split("\n"):
        blocks.append({"char_start": pos, "char_end": pos + len(line), "kind": "para", "html": "/body/p"})
        pos += len(line) + 1
    spans = parse({"text": text, "blocks": blocks}, ROLES)
    got = [(s["kind"], s["role"], text[s["start"]:s["end"]].strip()) for s in spans]
    assert got == [("tag", None, "Alice"), ("speech", "Alice", "Hello."), ("direction", "Stage Directions", "[She bows.]"),
                   ("speech", "Alice", "Bye."), ("tag", None, "Carroll"), ("speech", "Lewis Carroll", "Hi.")]
