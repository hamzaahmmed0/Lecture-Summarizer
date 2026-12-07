import pytest

from eval.metrics import (
    normalize_answer,
    retrieval_hit,
    rouge,
    squad_v2_scores,
    summarize_squad,
    timestamp_hit,
    token_f1,
)
from eval.run import error_type
from lecture_qa.types import Chunk, Sentence


def test_normalize_answer_matches_official_rules():
    assert normalize_answer("The  Theta(n log n)!") == "thetan log n"
    assert normalize_answer("an apple, a pear") == "apple pear"


def test_squad_exact_and_f1():
    em, f1 = squad_v2_scores("theta n m complexity", ["Theta n m", "theta(nm)"])
    assert em == 0.0
    assert f1 == pytest.approx(2 * (3 / 4) * 1.0 / (3 / 4 + 1.0))
    assert squad_v2_scores("the merge sort", ["Merge sort."]) == (1.0, 1.0)


def test_unanswerable_needs_empty_prediction():
    assert squad_v2_scores("", []) == (1.0, 1.0)
    assert squad_v2_scores("something", []) == (0.0, 0.0)
    assert squad_v2_scores("", ["log n"]) == (0.0, 0.0)


def test_token_f1_no_overlap():
    assert token_f1("binary search", "hash table") == 0.0


def test_summarize_squad_splits_has_and_no_answer():
    rows = [
        {"em": 1.0, "f1": 1.0, "answerable": True},
        {"em": 0.0, "f1": 0.5, "answerable": True},
        {"em": 1.0, "f1": 1.0, "answerable": False},
    ]
    out = summarize_squad(rows)
    assert out["n"] == 3
    assert out["HasAns_exact"] == 50.0
    assert out["HasAns_f1"] == 75.0
    assert out["NoAns_exact"] == 100.0


def test_rouge_identical_is_one_and_disjoint_is_zero():
    ref = ["Merge sort splits the array.", "Each half is sorted recursively."]
    assert rouge(ref, ref)["rouge1"] == pytest.approx(1.0)
    assert rouge(["Completely unrelated words here."], ref)["rouge2"] == 0.0


def _chunk(text: str, start: float, end: float) -> Chunk:
    return Chunk.from_sentences([Sentence(text, start, end, 0)])


def test_retrieval_hit_uses_text_and_time():
    early = _chunk("The complexity is theta n.", 0.0, 60.0)
    late = _chunk("Here the complexity is theta n again.", 600.0, 660.0)
    assert retrieval_hit([early], ["Theta N"])
    assert not retrieval_hit([early], ["theta n"], answer_time=630.0)  # right words, wrong place
    assert retrieval_hit([early, late], ["theta n"], answer_time=630.0)
    assert not retrieval_hit([early], ["log n"])


def test_timestamp_hit():
    assert timestamp_hit(100.0, 110.0)
    assert not timestamp_hit(100.0, 130.0)


@pytest.mark.parametrize(
    ("answerable", "answered", "em", "hit", "expected"),
    [
        (True, True, 1.0, True, "correct"),
        (False, False, 1.0, None, "correct"),
        (False, True, 0.0, None, "false_answer"),
        (True, True, 0.0, False, "retrieval_miss"),
        (True, False, 0.0, True, "false_no_answer"),
        (True, True, 0.0, True, "reader_error"),
    ],
)
def test_error_type(answerable, answered, em, hit, expected):
    assert error_type(answerable, answered, em, hit) == expected


def test_markdown_report_tables_have_consistent_columns():
    from eval.run import markdown_report

    qa_block = {
        "scores": summarize_squad([{"em": 1.0, "f1": 1.0, "answerable": True}]),
        "recall_at": {"1": 0.5, "3": 1.0, "5": 1.0, "10": 1.0},  # str keys, as after JSON
        "timestamp_within_15s": float("nan"),
        "timestamp_n": 0,
        "error_types": {"correct": 1},
    }
    res = {
        "timestamp": "t",
        "config_path": "configs/default.yaml",
        "seed": 13,
        "config": {
            "retriever": {"name": "bm25", "top_k": 5},
            "qa": {"model": "m", "null_score_diff_threshold": 0.0},
        },
        "cnndm": {
            "n": 2,
            "k": 3,
            "methods": {"lead": {"rouge1": 0.4, "rouge2": 0.2, "rougeLsum": 0.35}},
        },
        "lectures": {
            "n_lectures": 1,
            "summarization": {"textrank": {"rouge1": 0.3, "rouge2": 0.1, "rougeLsum": 0.3}},
            "qa": {"bm25": qa_block, "tfidf": {**qa_block, "error_types": {"retrieval_miss": 1}}},
        },
    }
    report = markdown_report(res)
    for block in report.split("\n\n"):
        rows = [ln for ln in block.splitlines() if ln.startswith("|")]
        if rows:  # every row of a table has the same number of cells
            assert len({row.count("|") for row in rows}) == 1, block
    assert "| 30.0 |" in report
    assert "| tfidf | 50.0 | 100.0 | 100.0 | 100.0 |" in report
    assert "| retrieval_miss | 0 | 1 |" in report
