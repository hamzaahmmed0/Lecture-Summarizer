"""Uses the installed spaCy model (a local package, no network)."""

import pytest

from lecture_qa.segment import split
from lecture_qa.types import RawSegment


def test_sentence_spanning_two_captions_gets_interpolated_times():
    segs = [
        RawSegment("Today we study sorting. Merge sort", 10.0, 14.0),
        RawSegment("splits the array in half.", 14.0, 16.0),
    ]
    sents = split(segs)
    assert [s.text for s in sents] == [
        "Today we study sorting.",
        "Merge sort splits the array in half.",
    ]
    assert sents[0].start == 10.0
    # "Merge sort" starts 24/34 of the way into the first 4-second caption.
    assert sents[1].start == pytest.approx(10.0 + 4.0 * 24 / 34, abs=0.01)
    assert sents[1].end == pytest.approx(16.0, abs=0.1)
    assert [s.idx for s in sents] == [0, 1]


def test_plain_text_keeps_zero_times():
    sents = split([RawSegment("One sentence here. And another one.", 0.0, 0.0)])
    assert len(sents) == 2
    assert all(s.start == s.end == 0.0 for s in sents)


def test_empty_input():
    assert split([]) == []
