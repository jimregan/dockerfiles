"""Pronunciation comparison: do two spellings sound the same?

wav2vec2 transcribes letters, so a homophone ("jamb" heard as "jam") or a phonetic spelling
("eye" heard as "ey") shows up as a substitution although nothing different was said.
`same_sound(ref, heard)` is true when some CMUdict pronunciation of the reference word (parts of
a hyphenated word joined) equals some pronunciation of the heard word(s), ignoring stress.
Words missing from CMUdict can be given pronunciations in `LEXICON` by pointing them at words
that are in it ("leiter" -> "lighter", per Jim). `same_word` also accepts British/American
spelling pairs (colour/color, centre/center, realise/realize, travelled/traveled): the texts are
British and wav2vec2 spells American.
"""
from __future__ import annotations

import functools
import itertools
import re

LEXICON = {"leiter": ["lighter"]}


@functools.lru_cache(maxsize=1)
def _dict() -> dict:
    import cmudict
    return cmudict.dict()


@functools.lru_cache(maxsize=50000)
def prons(word: str) -> frozenset[str]:
    """Stress-free phone strings for one word (or a hyphen/space separated compound)."""
    parts = [p for p in re.split(r"[-\s]+", word.lower().strip(".,;:!?\"'’“”()")) if p]
    if not parts:
        return frozenset()
    options = []
    for p in parts:
        p = p.replace("’", "'")
        alts = [p] + LEXICON.get(p, [])
        ps = [" ".join(re.sub(r"\d", "", ph) for ph in pr) for a in alts for pr in _dict().get(a, [])]
        if not ps:
            return frozenset()
        options.append(ps)
    return frozenset(" ".join(c) for c in itertools.product(*options))


# British -> American spelling rewrites (the texts are British; wav2vec2 spells American)
UK_US = [(r"our\b", "or"), (r"ours\b", "ors"), (r"oured\b", "ored"), (r"ouring\b", "oring"), (r"ourite", "orite"),
         (r"([^aeiou])re\b", r"\1er"), (r"([^aeiou])res\b", r"\1ers"), (r"([^aeiou])red\b", r"\1ered"),
         (r"is(e|es|ed|ing|ation)\b", r"iz\1"), (r"ys(e|es|ed|ing)\b", r"yz\1"), (r"ogue\b", "og"),
         (r"ence\b", "ense"), (r"ll(ed|ing|er)\b", r"l\1"), (r"ae", "e"), (r"oe", "e"), (r"\bgrey", "gray"),
         (r"\bplough", "plow"), (r"\bcheque", "check"), (r"\btyre", "tire"), (r"\bkerb", "curb"), (r"\bjewell", "jewel")]


def uk_us_variants(word: str) -> set[str]:
    w = word.lower()
    out = {w}
    for pat, rep in UK_US:
        out |= {re.sub(pat, rep, x) for x in list(out)}
    return out


def same_word(ref: str, heard: str) -> bool:
    """Same spoken word: identical up to British/American spelling, or the same pronunciation."""
    h = heard.lower().strip(".,;:!?\"'’“”()-")
    if h in uk_us_variants(ref.strip(".,;:!?\"'’“”()")):
        return True
    return same_sound(ref, heard)


def same_sound(ref: str, heard: str) -> bool:
    a, b = prons(ref), prons(heard)
    if not a:
        a = frozenset().union(*(prons(v) for v in uk_us_variants(ref)))
    return bool(a and b and a & b)
