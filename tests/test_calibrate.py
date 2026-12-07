"""Threshold calibration on tiny hand-made predictions (no model, no network)."""

import math

import pytest

from eval.calibrate import (
    bootstrap_ci,
    calibrate,
    choose_threshold,
    curve,
    default_grid,
    flips,
    leave_one_lecture_out,
    margin,
    score,
    smooth,
    svg_chart,
)


def row(lecture, margin_, answerable=True, span="merge sort", split="test", hit=True):
    return {
        "lecture": lecture,
        "split": split,
        "question": f"q{margin_}{answerable}",
        "gold": ["merge sort"] if answerable else [],
        "answerable": answerable,
        "span": span,
        "margin": margin_,
        "retrieval_hit": hit if answerable else None,
    }


def test_grid_and_margin():
    assert default_grid() == [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert margin(0.2, 0.1) == pytest.approx(math.log(2))
    assert margin(0.0, 0.5) == -math.inf


def test_answer_only_above_threshold():
    r = row("a", -1.0)
    assert score([r], 0.0)[0]["answered"] is False  # margin -1 < 0: "not covered"
    assert score([r], -1.5)[0] == {
        "answerable": True,
        "answered": True,
        "em": 1.0,
        "f1": 1.0,
        "outcome": "correct",
    }
    assert score([r], -1.0)[0]["answered"] is False  # strict ">" as in qa.answer
    assert score([r], 0.0)[0]["outcome"] == "false_no_answer"


def test_curve_trades_hasans_for_noans():
    rows = [row("a", -0.5), row("a", -1.0, answerable=False, span="x")]
    pts = {p["threshold"]: p for p in curve(rows, [-2.0, -0.75, 0.0])}
    assert (pts[-2.0]["HasAns_f1"], pts[-2.0]["NoAns_exact"]) == (100.0, 0.0)
    assert (pts[-0.75]["HasAns_f1"], pts[-0.75]["NoAns_exact"]) == (100.0, 100.0)
    assert (pts[0.0]["HasAns_f1"], pts[0.0]["NoAns_exact"]) == (0.0, 100.0)


def test_smooth_uses_fewer_neighbours_at_edges():
    assert smooth([0, 3, 6, 9]) == [1.5, 3.0, 6.0, 7.5]
    assert smooth([1, 2], window=0) == [1, 2]


def _pts(f1s, noans=None, grid=None):
    grid = grid or [-1.0, -0.5, 0.0, 0.5, 1.0][: len(f1s)]
    noans = noans or [100.0] * len(f1s)
    return [
        {"threshold": t, "f1": f, "NoAns_exact": n}
        for t, f, n in zip(grid, f1s, noans, strict=True)
    ]


def test_choose_prefers_plateau_over_spike():
    # A lone spike at -1.0 vs a broad plateau at 0.0..1.0: smoothing picks the plateau's middle.
    chosen = choose_threshold(_pts([80, 50, 75, 75, 75]))
    assert chosen["threshold"] == 0.5


def test_choose_ties_go_to_zero_and_guardrail_applies():
    assert choose_threshold(_pts([70, 70, 70, 70, 70]))["threshold"] == 0.0
    # Best F1 at -1/-0.5 but NoAns there is below 80%: not allowed.
    chosen = choose_threshold(_pts([90, 90, 60, 50, 40], noans=[50, 70, 80, 90, 100]))
    assert chosen["threshold"] == 0.0 and chosen["guardrail_met"]
    # Nobody passes: fall back to the best NoAns accuracy, flagged.
    chosen = choose_threshold(_pts([90, 80], noans=[10, 20]))
    assert chosen["threshold"] == -0.5 and not chosen["guardrail_met"]


def test_leave_one_lecture_out_never_tunes_on_held_out():
    # Lecture "a" alone would want a very low threshold; "b" and "c" want 0.
    rows = [row("a", -2.5)] + [row(lec, m) for lec in "bc" for m in (0.6, 0.8)]
    rows += [row(lec, -0.2, answerable=False, span="x") for lec in "bc"]
    folds, per_row = leave_one_lecture_out(rows, default_grid(), 0.8, 1)
    by = {f["held_out"]: f["threshold"] for f in folds}
    assert by["a"] > -2.5  # tuned only on b, c: does not rescue a's question
    assert per_row[0] == by["a"]
    assert all(per_row[i] == by[r["lecture"]] for i, r in enumerate(rows))


def test_flips_classify_changes():
    rows = [
        row("a", -1.0),  # answerable, now answered -> fixed
        row("a", -1.0, span="wrong"),  # answered but wrong
        row("a", -1.0, answerable=False, span="x"),  # broken unanswerable
        row("a", 2.0),  # unchanged
    ]
    res = flips(rows, score(rows, 0.0), score(rows, -2.0))
    assert res["counts"] == {
        "fixed_false_no_answer": 1,
        "answered_but_still_wrong": 1,
        "broken_unanswerable": 1,
        "fixed_false_answer": 0,
        "lost_answer": 0,
    }


def test_bootstrap_is_paired_and_reproducible():
    rows = [row("a", -1.0)] * 5 + [row("a", 1.0)] * 5
    b, a = score(rows, 0.0), score(rows, -2.0)
    res = bootstrap_ci(b, a, n_resamples=200, seed=1)
    assert res == bootstrap_ci(b, a, n_resamples=200, seed=1)
    assert res["f1_before"] == 50.0 and res["f1_after"] == 100.0
    lo, hi = res["diff_ci"]
    assert 0 < lo <= res["diff"] <= hi
    assert res["f1_before_ci"][0] <= 50.0 <= res["f1_before_ci"][1]


def test_calibrate_end_to_end_and_chart():
    rows = [row(lec, m) for lec in "abcd" for m in (-1.2, 0.7, 1.5)]
    rows += [row(lec, -2.0, answerable=False, span="x", split="dev") for lec in "abcd"]
    res = calibrate(rows, default_grid(), 0.8, 1, seed=13)
    assert len(res["folds"]) == 4
    assert res["final"]["threshold"] == -1.5  # rescues -1.2, keeps unanswerables at -2.0
    assert res["final_in_sample"]["after"]["f1"] == 100.0
    assert res["cv_all"]["flips"]["counts"]["fixed_false_no_answer"] == 4
    svg = svg_chart(res["curves"]["all"], res["final"]["threshold"], 0.8)
    assert svg.startswith("<svg") and "NoAns accuracy" in svg
