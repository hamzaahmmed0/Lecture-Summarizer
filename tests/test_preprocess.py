from lecture_qa.preprocess import clean, clean_text
from lecture_qa.types import RawSegment


def test_removes_noise_tags_fillers_and_stutters():
    assert clean_text("[Music] So um, the the model uh learns.") == "So the model learns."


def test_keeps_words_that_contain_filler_letters():
    assert clean_text("Umbrella and uhuru are fine.") == "Umbrella and uhuru are fine."


def test_clean_drops_empty_segments_and_keeps_timing():
    segs = [RawSegment("[Applause]", 0.0, 2.0), RawSegment("um okay okay so", 2.0, 4.0)]
    assert clean(segs) == [RawSegment("okay so", 2.0, 4.0)]
