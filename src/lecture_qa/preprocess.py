"""Preprocessing: remove caption noise and fillers, keeping each segment's timing.

Punctuation restoration for auto-captions (with word-level timestamp alignment) is
added in Milestone 3.
"""

from __future__ import annotations

import re

from lecture_qa.types import RawSegment

# [Music], [Applause], (laughter), etc.
_NOISE_TAG = re.compile(
    r"[\[(](?:music|applause|laughter|laughs|inaudible|silence|noise)[\])]", re.I
)
_ANY_BRACKET_TAG = re.compile(r"\[[^\]]{0,30}\]")
# Fillers as whole words, with an optional trailing comma: "um, so" -> "so"
_FILLER = re.compile(r"\b(?:um+|uh+|erm|hmm+|uh-huh)\b,?\s*", re.I)
# Immediately repeated words: "the the model" -> "the model"
_REPEAT = re.compile(r"\b(\w+)(?:\s+\1\b)+", re.I)
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:])")


def clean_text(text: str) -> str:
    """Remove noise tags, fillers and stutters from one piece of text."""
    text = _NOISE_TAG.sub(" ", text)
    text = _ANY_BRACKET_TAG.sub(" ", text)
    text = _FILLER.sub("", text)
    text = _REPEAT.sub(r"\1", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return " ".join(text.split())


def clean(segments: list[RawSegment]) -> list[RawSegment]:
    """Clean every segment; drop segments that become empty. Timings are unchanged."""
    out = []
    for seg in segments:
        text = clean_text(seg.text)
        if text and any(ch.isalnum() for ch in text):
            out.append(RawSegment(text, seg.start, seg.end))
    return out
