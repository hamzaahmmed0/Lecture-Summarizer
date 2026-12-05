"""Timestamp alignment for punctuation restoration (uses a fake predictor, no model)."""

import pytest

from lecture_qa.punctuate import needs_punctuation, punctuation_density, restore
from lecture_qa.segment import split
from lecture_qa.types import RawSegment

# Auto-caption style: no punctuation, sentence boundaries fall mid-segment.
SEGMENTS = [
    RawSegment("so today we talk about sorting merge", 0.0, 4.0),
    RawSegment("sort splits the array in half", 4.0, 7.0),
    RawSegment("what is the running time", 7.0, 9.0),
]


def fake_predictor(marks: dict[str, str]):
    """Predict a mark after each word listed in `marks` (keyed by lowercase word)."""

    def predict(words: list[str]) -> list[str]:
        return [marks.get(w.lower(), "0") for w in words]

    return predict


PREDICT = fake_predictor({"sorting": ".", "half": ".", "time": "?", "so": ","})


def test_words_stay_in_their_segments_with_original_times():
    out = restore(SEGMENTS, PREDICT)
    assert [(s.start, s.end) for s in out] == [(s.start, s.end) for s in SEGMENTS]

    # Same words per segment, ignoring punctuation and case.
    def bare(t):
        return [w.strip(".,?").lower() for w in t.split()]

    assert [bare(s.text) for s in out] == [bare(s.text) for s in SEGMENTS]


def test_marks_and_capitalization():
    out = restore(SEGMENTS, PREDICT)
    assert out[0].text == "So, today we talk about sorting. Merge"
    assert out[1].text == "sort splits the array in half."
    assert out[2].text == "What is the running time?"


def test_sentences_after_restoration_get_interpolated_timestamps():
    sents = split(restore(SEGMENTS, PREDICT))
    assert [s.text for s in sents] == [
        "So, today we talk about sorting.",
        "Merge sort splits the array in half.",
        "What is the running time?",
    ]
    # "Merge" starts at char 33 of the 38-char restored first segment (0-4 s).
    assert sents[1].start == pytest.approx(4.0 * 33 / 38, abs=0.01)
    assert sents[2].start == 7.0


def test_existing_punctuation_is_replaced_but_numbers_kept():
    segs = [RawSegment("pi is 3.14, roughly. ok", 0.0, 2.0)]
    out = restore(segs, fake_predictor({"roughly": "."}))
    assert out[0].text == "Pi is 3.14 roughly. Ok."


def test_predictor_length_mismatch_is_an_error():
    with pytest.raises(ValueError):
        restore(SEGMENTS, lambda words: ["0"])


def test_density_heuristic():
    assert needs_punctuation(SEGMENTS)
    manual = [RawSegment("This is punctuated. So is this one. Yes.", 0.0, 3.0)]
    assert punctuation_density(manual) > 0.2
    assert not needs_punctuation(manual)


@pytest.mark.slow
def test_real_model_splits_unpunctuated_captions():
    from lecture_qa.punctuate import DEFAULT_MODEL, model_predictor

    segs = [
        RawSegment("today we are going to talk about hash tables a hash table", 0.0, 5.0),
        RawSegment("stores key value pairs what happens when two keys collide", 5.0, 9.0),
    ]
    out = restore(segs, model_predictor(DEFAULT_MODEL))
    assert [(s.start, s.end) for s in out] == [(0.0, 5.0), (5.0, 9.0)]
    assert len(split(out)) >= 2
