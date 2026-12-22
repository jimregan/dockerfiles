"""Modern spellings of archaic hyphenated compounds (Jim, 2026-12-11).

A closed list, not a rule: only compounds now written as one word (or, for "good-morning",
as two). Anything not listed keeps its hyphen (old-fashioned, blood-stained, un-dead).
The Gutenberg text is never changed; supervisions carry the result as `custom.text_modern`
and Stage 4 aligns against the modern form.
"""
from __future__ import annotations

import re

MODERN = {
    "to-night": "tonight", "to-day": "today", "to-morrow": "tomorrow",
    "good-bye": "goodbye", "good-night": "goodnight", "good-morning": "good morning",
    "note-book": "notebook", "note-books": "notebooks", "pocket-book": "pocketbook", "pocket-books": "pocketbooks",
    "day-time": "daytime", "night-time": "nighttime", "cow-boy": "cowboy", "cow-boys": "cowboys",
    "were-wolf": "werewolf", "were-wolves": "werewolves", "grand-daughter": "granddaughter",
    "grand-daughters": "granddaughters", "over-hauled": "overhauled", "gang-plank": "gangplank",
}
_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(MODERN, key=len, reverse=True)) + r")\b", re.I)


def _case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    return dst[0].upper() + dst[1:] if src[:1].isupper() else dst


def modernise(text: str) -> str:
    """Replace listed compounds, keeping the original's capitalisation."""
    return _RE.sub(lambda m: _case(m.group(0), MODERN[m.group(0).lower()]), text)
