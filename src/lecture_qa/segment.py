"""Sentence segmentation: list[RawSegment] -> list[Sentence] with interpolated timestamps.

Captions break mid-sentence, so we join all segments into one text, split that into
sentences, and map each sentence's character offsets back to the segment it falls in.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable

from lecture_qa.nlp import get_nlp
from lecture_qa.registry import SEGMENTERS
from lecture_qa.types import RawSegment, Sentence


class _TimeMap:
    """Maps a character offset in the joined text to a time in seconds."""

    def __init__(self, segments: list[RawSegment]) -> None:
        self.segments = segments
        self.offsets: list[int] = []  # start offset of each segment in the joined text
        pos = 0
        for seg in segments:
            self.offsets.append(pos)
            pos += len(seg.text) + 1  # +1 for the joining space
        self.text = " ".join(seg.text for seg in segments)

    def time_at(self, char: int) -> float:
        """Interpolate linearly inside the segment that contains `char`."""
        i = max(bisect.bisect_right(self.offsets, char) - 1, 0)
        seg = self.segments[i]
        frac = min(max((char - self.offsets[i]) / max(len(seg.text), 1), 0.0), 1.0)
        return seg.start + frac * (seg.end - seg.start)


def _split_with(
    segments: list[RawSegment], spans: Callable[[str], list[tuple[int, int]]]
) -> list[Sentence]:
    """Shared logic: `spans(text)` returns (start_char, end_char) for each sentence."""
    if not segments:
        return []
    tmap = _TimeMap(segments)
    sentences: list[Sentence] = []
    for start_char, end_char in spans(tmap.text):
        text = tmap.text[start_char:end_char].strip()
        if not text:
            continue
        sentences.append(
            Sentence(
                text=text,
                start=round(tmap.time_at(start_char), 2),
                end=round(tmap.time_at(max(end_char - 1, start_char)), 2),
                idx=len(sentences),
            )
        )
    return sentences


@SEGMENTERS.register("spacy")
def split_spacy(segments: list[RawSegment]) -> list[Sentence]:
    """Split with spaCy's dependency-parser sentence boundaries (en_core_web_sm)."""
    nlp = get_nlp()

    def spans(text: str) -> list[tuple[int, int]]:
        doc = nlp(text)
        return [(s.start_char, s.end_char) for s in doc.sents]

    return _split_with(segments, spans)


def split(segments: list[RawSegment], method: str = "spacy") -> list[Sentence]:
    """Stage interface: split segments into timestamped sentences."""
    return SEGMENTERS.get(method)(segments)
