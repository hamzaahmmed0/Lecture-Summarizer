import pytest

from eval.lecture_set import (
    QAItem,
    find_answer_times,
    load_lecture_set,
    load_qa,
    save_qa,
    save_transcript,
)
from lecture_qa.types import RawSegment

SEGMENTS = [
    RawSegment("So the running time is", 10.0, 14.0),
    RawSegment("theta of n log n, okay?", 14.0, 18.0),
    RawSegment("Merge sort. Theta of n log n again.", 18.0, 22.0),
]


def test_find_answer_times_across_caption_boundary_and_punctuation():
    times = find_answer_times(SEGMENTS, "Theta of N log N")
    assert times == [14.0, 18.0 + 4.0 * 2 / 8]  # "Theta" is word 3 of 8
    assert find_answer_times(SEGMENTS, "running time is theta") == [10.0 + 4.0 * 2 / 5]
    assert find_answer_times(SEGMENTS, "quick sort") == []


def test_qa_roundtrip(tmp_path):
    items = [QAItem("What is it?", ["n log n"], 14.0), QAItem("Who is the TA?", [], None)]
    save_qa(tmp_path / "qa.jsonl", items)
    assert load_qa(tmp_path / "qa.jsonl") == items
    assert [q.answerable for q in items] == [True, False]


def test_bad_qa_line_reports_line_number(tmp_path):
    path = tmp_path / "qa.jsonl"
    path.write_text('{"question": "ok", "answers": []}\n{"question": "missing answers"}\n')
    with pytest.raises(ValueError, match=":2:"):
        load_qa(path)


def test_load_lecture_set(tmp_path):
    lec = tmp_path / "lec1"
    lec.mkdir()
    save_transcript(lec / "transcript.json", SEGMENTS, "abc123def45")
    (lec / "summary.txt").write_text("# comment\nMerge sort runs in n log n.\n\n")
    save_qa(lec / "qa.jsonl", [QAItem("q?", ["merge sort"], 18.0)])
    (tmp_path / "not_a_lecture").mkdir()
    [example] = load_lecture_set(tmp_path)
    assert example.id == "lec1"
    assert example.video_id == "abc123def45"
    assert example.segments == SEGMENTS
    assert example.summary == ["Merge sort runs in n log n."]
    assert example.qa[0].answer_start_time == 18.0


def test_load_lecture_set_filters_by_split(tmp_path):
    import json

    for lec_id in ("dev_a", "test_a", "test_b"):
        (tmp_path / lec_id).mkdir()
        save_transcript(tmp_path / lec_id / "transcript.json", SEGMENTS, None)
    (tmp_path / "splits.json").write_text(
        json.dumps({"dev": ["dev_a"], "test": ["test_a", "test_b"]}), encoding="utf-8"
    )
    assert [lec.id for lec in load_lecture_set(tmp_path, "test")] == ["test_a", "test_b"]
    assert [lec.id for lec in load_lecture_set(tmp_path, "dev")] == ["dev_a"]
    assert len(load_lecture_set(tmp_path)) == 3
    with pytest.raises(ValueError):
        load_lecture_set(tmp_path, "train")
