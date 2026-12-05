import pytest

from lecture_qa.ingest import (
    IngestError,
    extract_video_id,
    load,
    load_file,
    load_text,
    parse_subtitles,
)

SRT = """1
00:00:01,000 --> 00:00:04,000
Welcome to <i>the</i> lecture.

2
00:00:04,500 --> 00:00:08,250
Today we cover
gradient descent.
"""

VTT = """WEBVTT
Kind: captions

NOTE this is a comment

intro
00:01.000 --> 00:04.000 align:start position:0%
Hello <c>everyone</c>.

01:02:03.500 --> 01:02:05.000
Late cue.
"""


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=HtSuA80QTyo",
        "https://youtube.com/watch?feature=share&v=HtSuA80QTyo",
        "https://youtu.be/HtSuA80QTyo?t=42",
        "https://www.youtube.com/embed/HtSuA80QTyo",
        "https://www.youtube.com/shorts/HtSuA80QTyo",
    ],
)
def test_extract_video_id(url):
    assert extract_video_id(url) == "HtSuA80QTyo"


def test_extract_video_id_rejects_other_urls():
    assert extract_video_id("https://example.com/watch?v=HtSuA80QTyo") is None


def test_parse_srt():
    segs = parse_subtitles(SRT)
    assert [s.text for s in segs] == ["Welcome to the lecture.", "Today we cover gradient descent."]
    assert (segs[0].start, segs[0].end) == (1.0, 4.0)
    assert (segs[1].start, segs[1].end) == (4.5, 8.25)


def test_parse_vtt_skips_header_notes_and_tags():
    segs = parse_subtitles(VTT)
    assert [s.text for s in segs] == ["Hello everyone.", "Late cue."]
    assert segs[1].start == pytest.approx(3723.5)


def test_overlapping_cues_are_clamped():
    srt = "1\n00:00:00,000 --> 00:00:05,000\na\n\n2\n00:00:03,000 --> 00:00:06,000\nb\n"
    segs = parse_subtitles(srt)
    assert segs[0].end == 3.0


def test_plain_text_has_zero_timestamps():
    segs = load_text("First line.\n\n  Second   line. \n")
    assert [s.text for s in segs] == ["First line.", "Second line."]
    assert all(s.start == s.end == 0.0 for s in segs)


def test_empty_text_is_an_error():
    with pytest.raises(IngestError):
        load_text("  \n ")


def test_load_dispatches_files_and_text(tmp_path):
    path = tmp_path / "lec.srt"
    path.write_text(SRT, encoding="utf-8")
    assert load(str(path))[0].start == 1.0
    assert load_file(path)[1].text.startswith("Today")
    assert load("Just some pasted words.")[0].text == "Just some pasted words."
