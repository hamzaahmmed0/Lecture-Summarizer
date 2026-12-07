"""Calibrate the reader's "no answer" threshold (qa.null_score_diff_threshold).

    python -m eval.calibrate                          # run the reader once, then calibrate
    python -m eval.calibrate --predictions results/calibration_<ts>_predictions.jsonl
                                                      # re-analyse saved predictions (no model)

Why this can be done offline: `qa.answer` always picks the most probable span first and
only then decides "answer or not" by comparing
    margin = log(P(span) / P(no answer))
with the threshold. The span does not depend on the threshold, so one reader run per
question gives (span, margin), and any threshold t is just "answer iff margin > t". The
score at every threshold is therefore exactly what the app would produce with it.

Method (agreed in CLAUDE.md, M7-A):
  * grid of thresholds (default -3..+3, step 0.5);
  * leave-one-lecture-out cross-validation over all lectures: tune on the others, score
    the held-out one, rotate. Every lecture's score comes from a threshold that never saw
    its questions;
  * choosing a threshold: F1 smoothed over neighbouring grid points (a plateau, not a lucky
    spike), only among thresholds whose NoAns accuracy >= --min-noans (guardrail so the
    app does not start inventing answers); the middle of the best plateau; ties -> closest
    to 0 (the model's own SQuAD 2.0 decision);
  * the final app threshold is tuned on all lectures;
  * before/after on the same questions: flipped questions and a paired bootstrap 95% CI.

Writes results/calibration_<ts>.json, .md, .svg (curves) and _predictions.jsonl.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from eval.lecture_set import LECTURES_DIR, load_lecture_set
from eval.metrics import retrieval_hit, squad_v2_scores, summarize_squad
from eval.run import RESULTS_DIR, _relative, error_type

logger = logging.getLogger("eval.calibrate")

BASELINE = 0.0  # the model's own decision, = the threshold used in M4-M6


def default_grid(lo: float = -3.0, hi: float = 3.0, step: float = 0.5) -> list[float]:
    """Thresholds lo, lo+step, ..., hi (rounded so 0.5 steps compare exactly)."""
    n = int(round((hi - lo) / step))
    return [round(lo + i * step, 6) for i in range(n + 1)]


def margin(confidence: float, no_answer_prob: float) -> float:
    """log(P(span) / P(no answer)), computed exactly as in lecture_qa.qa.answer."""
    if confidence <= 0:
        return -math.inf
    return math.log(confidence / max(no_answer_prob, 1e-12))


# --- 1. Run the reader once per question -----------------------------------------------


def collect_predictions(config_path: str, lectures_dir: Path) -> list[dict]:
    """Retrieve + read every question of every lecture once; keep the best span and margin."""
    from lecture_qa.config import load_config
    from lecture_qa.pipeline import ask, build_lecture

    cfg = load_config(config_path)
    splits = json.loads((lectures_dir / "splits.json").read_text())
    split_of = {lec: name for name, ids in splits.items() for lec in ids}
    rows: list[dict] = []
    for lec in load_lecture_set(lectures_dir, "all"):
        lecture = build_lecture(lec.segments, cfg, lec.video_id)
        answer_time_known = lecture.has_timestamps
        for item in lec.qa:
            result = ask(item.question, lecture, cfg)
            ans = result.answer
            span = ans.chunk.text[ans.char_start : ans.char_end].strip() if ans.chunk else ""
            m = margin(ans.confidence, ans.no_answer_prob)
            # Sanity check: our offline rule reproduces the reader's own decision.
            if ans.chunk and (m > cfg.qa.null_score_diff_threshold) != ans.is_answerable:
                raise RuntimeError(
                    f"Offline decision disagrees with qa.answer on {item.question!r}"
                )
            when = item.answer_start_time if answer_time_known else None
            hit = (
                retrieval_hit([c for c, _ in result.retrieved], item.answers, when)
                if item.answerable
                else None
            )
            rows.append(
                {
                    "lecture": lec.id,
                    "split": split_of.get(lec.id, "?"),
                    "question": item.question,
                    "gold": item.answers,
                    "answerable": item.answerable,
                    "span": span,
                    "confidence": ans.confidence,
                    "no_answer_prob": ans.no_answer_prob,
                    "margin": m,
                    "retrieval_hit": hit,
                }
            )
        logger.info("Lecture %s: %d questions read", lec.id, len(lec.qa))
    return rows


# --- 2. Scoring at a threshold ---------------------------------------------------------


def score_row(row: dict, threshold: float) -> dict:
    """EM/F1 of one question if the app used `threshold`."""
    answered = row["margin"] > threshold
    prediction = row["span"] if answered else ""
    em, f1 = squad_v2_scores(prediction, row["gold"])
    return {
        "answerable": row["answerable"],
        "answered": answered,
        "em": em,
        "f1": f1,
        "outcome": error_type(row["answerable"], answered, em, row["retrieval_hit"]),
    }


def score(rows: list[dict], thresholds: float | list[float]) -> list[dict]:
    """Score every row; `thresholds` is one value or one value per row (cross-validation)."""
    if not isinstance(thresholds, list):
        thresholds = [thresholds] * len(rows)
    return [score_row(r, t) for r, t in zip(rows, thresholds, strict=True)]


def curve(rows: list[dict], grid: list[float]) -> list[dict]:
    """SQuAD v2 scores (in %) at each threshold of the grid."""
    return [{"threshold": t, **summarize_squad(score(rows, t))} for t in grid]


def smooth(values: list[float], window: int = 1) -> list[float]:
    """Mean over each point and its `window` neighbours on each side (fewer at the edges)."""
    out = []
    for i in range(len(values)):
        part = values[max(0, i - window) : i + window + 1]
        out.append(sum(part) / len(part))
    return out


def _runs(indices: list[int]) -> list[list[int]]:
    """Group sorted indices into runs of consecutive values: [1,2,5] -> [[1,2],[5]]."""
    runs: list[list[int]] = []
    for i in indices:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def choose_threshold(points: list[dict], min_noans: float = 0.8, window: int = 1) -> dict:
    """Pick the middle of the best F1 plateau among thresholds that pass the guardrail.

    `points` is a curve (see `curve`). Returns the chosen threshold and why.
    """
    thresholds = [p["threshold"] for p in points]
    smoothed = smooth([p["f1"] for p in points], window)
    noans = [p["NoAns_exact"] for p in points]
    allowed = [i for i, x in enumerate(noans) if math.isnan(x) or x >= 100 * min_noans - 1e-9]
    guardrail_met = bool(allowed)
    if not allowed:  # nothing passes: take the thresholds with the best NoAns accuracy
        best_noans = max(noans)
        allowed = [i for i, x in enumerate(noans) if x >= best_noans - 1e-9]
    best = max(smoothed[i] for i in allowed)
    top = [i for i in allowed if smoothed[i] >= best - 1e-9]
    middles = []
    for run in _runs(top):
        middles += sorted({run[(len(run) - 1) // 2], run[len(run) // 2]})
    i = min(middles, key=lambda j: (abs(thresholds[j]), -points[j]["f1"], thresholds[j]))
    return {
        "threshold": thresholds[i],
        "smoothed_f1": smoothed[i],
        "f1": points[i]["f1"],
        "NoAns_exact": points[i]["NoAns_exact"],
        "guardrail_met": guardrail_met,
        "plateau": [thresholds[j] for j in top],
    }


# --- 3. Cross-validation, flips, bootstrap ---------------------------------------------


def leave_one_lecture_out(
    rows: list[dict], grid: list[float], min_noans: float, window: int
) -> tuple[list[dict], list[float]]:
    """Tune on all lectures but one, apply to the held-out one, for every lecture.

    Returns one fold summary per lecture and, per row, the threshold it was scored with.
    """
    lectures = list(dict.fromkeys(r["lecture"] for r in rows))
    folds = []
    per_row = [math.nan] * len(rows)
    for held_out in lectures:
        tune = [r for r in rows if r["lecture"] != held_out]
        test_idx = [i for i, r in enumerate(rows) if r["lecture"] == held_out]
        chosen = choose_threshold(curve(tune, grid), min_noans, window)
        t = chosen["threshold"]
        for i in test_idx:
            per_row[i] = t
        test = [rows[i] for i in test_idx]
        folds.append(
            {
                "held_out": held_out,
                "threshold": t,
                "tuning_choice": chosen,
                "held_out_before": summarize_squad(score(test, BASELINE)),
                "held_out_after": summarize_squad(score(test, t)),
            }
        )
    return folds, per_row


def flips(rows: list[dict], before: list[dict], after: list[dict]) -> dict:
    """Which questions changed their answer/no-answer decision, and was that good?"""
    out = {
        "fixed_false_no_answer": [],  # answerable, now answered, F1 went up
        "answered_but_still_wrong": [],  # answerable, now answered, F1 still 0
        "broken_unanswerable": [],  # unanswerable, was "not covered", now answered
        "fixed_false_answer": [],  # unanswerable, was answered, now "not covered"
        "lost_answer": [],  # answerable, was answered, now "not covered"
    }
    for r, b, a in zip(rows, before, after, strict=True):
        if b["answered"] == a["answered"]:
            continue
        q = {
            "lecture": r["lecture"],
            "question": r["question"],
            "span": r["span"],
            "gold": r["gold"],
            "margin": round(r["margin"], 3),
            "f1_before": b["f1"],
            "f1_after": a["f1"],
        }
        if r["answerable"] and a["answered"]:
            key = "fixed_false_no_answer" if a["f1"] > b["f1"] else "answered_but_still_wrong"
        elif r["answerable"]:
            key = "lost_answer"
        else:
            key = "broken_unanswerable" if a["answered"] else "fixed_false_answer"
        out[key].append(q)
    return {"counts": {k: len(v) for k, v in out.items()}, "questions": out}


def bootstrap_ci(
    before: list[dict], after: list[dict], n_resamples: int = 1000, seed: int = 13
) -> dict:
    """Paired bootstrap over questions: 95% CIs for F1 before, after and the difference.

    Questions are resampled with replacement and both thresholds are scored on the same
    resample, so the CI of the difference accounts for the pairing.
    """
    f1_b = np.array([s["f1"] for s in before]) * 100
    f1_a = np.array([s["f1"] for s in after]) * 100
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(f1_b), size=(n_resamples, len(f1_b)))
    mb, ma = f1_b[idx].mean(axis=1), f1_a[idx].mean(axis=1)
    diff = ma - mb

    def ci(x: np.ndarray) -> list[float]:
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {
        "n": len(f1_b),
        "n_resamples": n_resamples,
        "seed": seed,
        "f1_before": float(f1_b.mean()),
        "f1_before_ci": ci(mb),
        "f1_after": float(f1_a.mean()),
        "f1_after_ci": ci(ma),
        "diff": float(f1_a.mean() - f1_b.mean()),
        "diff_ci": ci(diff),
        "p_diff_le_0": float((diff <= 0).mean()),
    }


def outcome_counts(scored: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in scored:
        counts[s["outcome"]] = counts.get(s["outcome"], 0) + 1
    return dict(sorted(counts.items()))


def before_after(rows: list[dict], thresholds: float | list[float], seed: int) -> dict:
    b, a = score(rows, BASELINE), score(rows, thresholds)
    return {
        "before": summarize_squad(b),
        "after": summarize_squad(a),
        "outcomes_before": outcome_counts(b),
        "outcomes_after": outcome_counts(a),
        "flips": flips(rows, b, a),
        "bootstrap": bootstrap_ci(b, a, seed=seed),
    }


def calibrate(
    rows: list[dict], grid: list[float], min_noans: float, window: int, seed: int
) -> dict:
    """The whole analysis on saved predictions (no model needed)."""
    folds, cv_thresholds = leave_one_lecture_out(rows, grid, min_noans, window)
    final = choose_threshold(curve(rows, grid), min_noans, window)
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    test_rows = [rows[i] for i in test_idx]
    lectures = list(dict.fromkeys(r["lecture"] for r in rows))
    return {
        "grid": grid,
        "min_noans": min_noans,
        "smoothing_window": window,
        "seed": seed,
        "n_questions": len(rows),
        "folds": folds,
        "final": final,
        "curves": {
            "all": curve(rows, grid),
            **{lec: curve([r for r in rows if r["lecture"] == lec], grid) for lec in lectures},
        },
        # Honest estimate: every question scored with a threshold tuned without its lecture.
        "cv_all": before_after(rows, cv_thresholds, seed),
        "cv_test": before_after(test_rows, [cv_thresholds[i] for i in test_idx], seed),
        # In-sample: the final threshold was tuned on these same questions (optimistic).
        "final_in_sample": before_after(rows, final["threshold"], seed),
    }


# --- 4. Report -------------------------------------------------------------------------


def _f(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"


def _t(x: float) -> str:
    return f"{x:+.1f}"


def _ba_rows(label: str, ba: dict) -> list[str]:
    b, a, bs = ba["before"], ba["after"], ba["bootstrap"]
    lo, hi = bs["diff_ci"]
    return [
        f"| {label} | {b['n']} | {_f(b['exact'])} → {_f(a['exact'])} | {_f(b['f1'])} → "
        f"{_f(a['f1'])} | {_f(b['HasAns_f1'])} → {_f(a['HasAns_f1'])} | "
        f"{_f(b['NoAns_exact'])} → {_f(a['NoAns_exact'])} | {bs['diff']:+.1f} "
        f"[{lo:+.1f}, {hi:+.1f}] |"
    ]


def markdown_report(res: dict) -> str:
    final = res["final"]["threshold"]
    out = [
        f"# Threshold calibration ({res['timestamp']})",
        "",
        f"Reader `{res['qa_model']}`, predictions `{res['predictions']}` "
        f"({res['n_questions']} questions, reader run once each). Grid "
        f"{_t(res['grid'][0])}..{_t(res['grid'][-1])}; F1 smoothed over ±"
        f"{res['smoothing_window']} grid step; guardrail NoAns acc ≥ "
        f"{100 * res['min_noans']:.0f}%; ties → closest to 0. Answer iff "
        "log(P(span)/P(no answer)) > threshold.",
        "",
        "## Leave-one-lecture-out cross-validation",
        "",
        "| held-out lecture | threshold (tuned on the other 3) | n | F1 at 0.0 | F1 at tuned "
        "| NoAns at 0.0 | NoAns at tuned |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in res["folds"]:
        b, a = f["held_out_before"], f["held_out_after"]
        out.append(
            f"| {f['held_out']} | {_t(f['threshold'])} | {b['n']} | {_f(b['f1'])} | "
            f"{_f(a['f1'])} | {_f(b['NoAns_exact'])} | {_f(a['NoAns_exact'])} |"
        )
    out += [
        "",
        f"**Final threshold (tuned on all lectures): {_t(final)}** "
        f"(smoothed F1 {res['final']['smoothed_f1']:.1f}, plateau "
        f"{', '.join(_t(t) for t in res['final']['plateau'])}).",
        "",
        "## Before (0.0) → after, same questions",
        "",
        "Δ F1 = paired bootstrap mean difference with 95% CI "
        f"({res['cv_all']['bootstrap']['n_resamples']} resamples, seed {res['seed']}).",
        "",
        "| questions | n | EM | F1 | HasAns F1 | NoAns acc | Δ F1 [95% CI] |",
        "|---|---|---|---|---|---|---|",
        *_ba_rows("all 4 lectures, cross-validated thresholds", res["cv_all"]),
        *_ba_rows("test lectures only, cross-validated", res["cv_test"]),
        *_ba_rows(f"all 4 lectures, final {_t(final)} (in-sample)", res["final_in_sample"]),
        "",
        "Cross-validated rows are the honest estimate (no question influenced its own "
        "threshold); the in-sample row is optimistic.",
        "",
        "| flipped questions | cross-validated | final (in-sample) |",
        "|---|---|---|",
    ]
    cv, fin = res["cv_all"]["flips"]["counts"], res["final_in_sample"]["flips"]["counts"]
    out += [f"| {k} | {cv[k]} | {fin[k]} |" for k in cv]
    out += ["", "| outcome | at 0.0 | cross-validated | final (in-sample) |", "|---|---|---|---|"]
    keys = sorted(
        set(res["cv_all"]["outcomes_before"])
        | set(res["cv_all"]["outcomes_after"])
        | set(res["final_in_sample"]["outcomes_after"])
    )
    for k in keys:
        out.append(
            f"| {k} | {res['cv_all']['outcomes_before'].get(k, 0)} | "
            f"{res['cv_all']['outcomes_after'].get(k, 0)} | "
            f"{res['final_in_sample']['outcomes_after'].get(k, 0)} |"
        )
    lectures = [k for k in res["curves"] if k != "all"]
    out += [
        "",
        "## Curves vs threshold (all lectures pooled; per-lecture F1)",
        "",
        "| threshold | F1 | smoothed F1 | HasAns F1 | NoAns acc | "
        + " | ".join(f"F1 {lec}" for lec in lectures)
        + " |",
        "|---|---|---|---|---|" + "---|" * len(lectures),
    ]
    pooled = res["curves"]["all"]
    sm = smooth([p["f1"] for p in pooled], res["smoothing_window"])
    for i, p in enumerate(pooled):
        per = " | ".join(_f(res["curves"][lec][i]["f1"]) for lec in lectures)
        out.append(
            f"| {_t(p['threshold'])} | {_f(p['f1'])} | {_f(sm[i])} | {_f(p['HasAns_f1'])} | "
            f"{_f(p['NoAns_exact'])} | {per} |"
        )
    out += ["", f"Chart: `{res['chart']}`.", ""]
    return "\n".join(out)


SERIES = (  # (key, label, colour): categorical slots 1-3 of the default palette
    ("f1", "F1", "#257de0"),
    ("HasAns_f1", "HasAns F1", "#f47230"),
    ("NoAns_exact", "NoAns accuracy", "#00b894"),
)


def svg_chart(points: list[dict], chosen: float, min_noans: float) -> str:
    """Line chart of F1, HasAns F1 and NoAns accuracy vs threshold (static SVG, no deps)."""
    w, h, left, right, top, bottom = 640, 360, 48, 120, 32, 44
    pw, ph = w - left - right, h - top - bottom
    ts = [p["threshold"] for p in points]

    def x(t: float) -> float:
        return left + (t - ts[0]) / (ts[-1] - ts[0]) * pw

    def y(v: float) -> float:
        return top + (1 - v / 100) * ph

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        'font-family="Arial, Helvetica, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{left}" y="18" fill="#191919" font-size="13">'
        "Lecture QA vs no-answer threshold (4 lectures pooled, %)</text>",
    ]
    for v in range(0, 101, 20):
        s.append(
            f'<line x1="{left}" x2="{left + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
            'stroke="#e6e6e6" stroke-width="1"/>'
        )
        s.append(
            f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#666666">{v}</text>'
        )
    for t in ts:
        if float(t).is_integer():
            s.append(
                f'<text x="{x(t):.1f}" y="{top + ph + 16}" text-anchor="middle" '
                f'fill="#666666">{t:+.0f}</text>'
            )
    s.append(
        f'<text x="{left + pw / 2}" y="{h - 6}" text-anchor="middle" fill="#666666">'
        "threshold on log(P(span) / P(no answer))</text>"
    )
    gy = y(100 * min_noans)
    s.append(
        f'<line x1="{left}" x2="{left + pw}" y1="{gy:.1f}" y2="{gy:.1f}" '
        'stroke="#666666" stroke-width="1" stroke-dasharray="2 3"/>'
    )
    s.append(
        f'<text x="{left + pw}" y="{gy + 14:.1f}" text-anchor="end" fill="#666666">NoAns guardrail '
        f"{100 * min_noans:.0f}%</text>"
    )
    for t, label, dy in ((BASELINE, "0.0 (before)", 10), (chosen, f"{chosen:+.1f} (chosen)", 24)):
        s.append(
            f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{top + ph}" '
            'stroke="#191919" stroke-width="1" stroke-dasharray="4 3"/>'
        )
        s.append(f'<text x="{x(t) + 3:.1f}" y="{top + dy}" fill="#191919">{label}</text>')
        if t == chosen == BASELINE:
            break
    for key, label, colour in SERIES:
        pts = [(x(p["threshold"]), y(p[key])) for p in points if not math.isnan(p[key])]
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        s.append(
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2" '
            'stroke-linejoin="round"/>'
        )
        for p, (px, py) in zip(points, pts, strict=False):
            s.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{colour}" '
                f'stroke="#ffffff" stroke-width="2"><title>{label} at '
                f"{p['threshold']:+.1f}: {p[key]:.1f}</title></circle>"
            )
        lx, ly = pts[-1]
        s.append(f'<text x="{lx + 8:.1f}" y="{ly + 4:.1f}" fill="#191919">{label}</text>')
    s.append("</svg>")
    return "\n".join(s)


def main() -> None:
    from lecture_qa.config import DEFAULT_CONFIG_PATH, load_config

    parser = argparse.ArgumentParser(description="Calibrate the no-answer threshold.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--lectures", default=str(LECTURES_DIR))
    parser.add_argument(
        "--predictions", default="", help="saved _predictions.jsonl (skip the model)"
    )
    parser.add_argument("--grid", default="-3,3,0.5", help="lo,hi,step")
    parser.add_argument(
        "--min-noans",
        type=float,
        default=0.8,
        help="guardrail: minimum NoAns accuracy (judgment call)",
    )
    parser.add_argument("--window", type=int, default=1, help="F1 smoothing: neighbours per side")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "huggingface_hub", "lecture_qa.qa", "lecture_qa.retrieve.bm25"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(exist_ok=True)
    cfg = load_config(args.config)
    if args.predictions:
        pred_path = Path(args.predictions)
        rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines()]
    else:
        # Thresholds don't change which span is read, only the decision (see module doc).
        rows = collect_predictions(args.config, Path(args.lectures))
        pred_path = RESULTS_DIR / f"calibration_{stamp}_predictions.jsonl"
        pred_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    lo, hi, step = (float(v) for v in args.grid.split(","))
    res = {
        "timestamp": stamp,
        "config_path": _relative(args.config),
        "qa_model": cfg.qa.model,
        "predictions": _relative(str(pred_path)),
        **calibrate(rows, default_grid(lo, hi, step), args.min_noans, args.window, args.seed),
    }
    chart = RESULTS_DIR / f"calibration_{stamp}.svg"
    chart.write_text(
        svg_chart(res["curves"]["all"], res["final"]["threshold"], args.min_noans), encoding="utf-8"
    )
    res["chart"] = _relative(str(chart))
    (RESULTS_DIR / f"calibration_{stamp}.json").write_text(json.dumps(res, indent=2))
    report = markdown_report(res)
    (RESULTS_DIR / f"calibration_{stamp}.md").write_text(report, encoding="utf-8")
    print(report)
    logger.info("Saved results/calibration_%s.{json,md,svg}", stamp)


if __name__ == "__main__":
    main()
