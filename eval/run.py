"""Evaluation harness.

    python -m eval.run --config configs/default.yaml               # lecture test set only
    python -m eval.run --squad 500 --cnndm 1000                    # + public benchmarks

Writes results/<timestamp>.json, results/<timestamp>.md (tables for the report) and
results/errors/<timestamp>_*.jsonl (failure cases for error analysis).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from eval.lecture_set import LECTURES_DIR, LectureExample, load_lecture_set
from eval.metrics import (
    retrieval_hit,
    rouge,
    squad_v2_scores,
    summarize_squad,
    timestamp_hit,
)
from lecture_qa import qa
from lecture_qa.config import DEFAULT_CONFIG_PATH, Config, load_config
from lecture_qa.pipeline import ask, build_lecture
from lecture_qa.segment import split
from lecture_qa.summarize import summarize
from lecture_qa.types import Chunk, RawSegment, Sentence

logger = logging.getLogger("eval.run")
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CNNDM_FILE = {"test": "3.0.0/test-00000-of-00001.parquet"}
SQUAD_FILE = {"validation": "squad_v2/validation-00000-of-00001.parquet"}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _qa_kwargs(cfg: Config) -> dict:
    q = cfg.qa
    return {
        "model_name": q.model,
        "max_seq_len": q.max_seq_len,
        "doc_stride": q.doc_stride,
        "max_answer_len": q.max_answer_len,
        "null_score_diff_threshold": q.null_score_diff_threshold,
    }


# --- Lecture test set ------------------------------------------------------------------


def error_type(answerable: bool, predicted_answer: bool, em: float, hit: bool | None) -> str:
    """Which stage is to blame for a wrong answer."""
    if em == 1.0:
        return "correct"
    if not answerable:
        return "false_answer"  # answered a question the lecture does not cover
    if not hit:
        return "retrieval_miss"  # the answer was not in the retrieved chunks
    if not predicted_answer:
        return "false_no_answer"  # answer was retrieved, but the reader said "not covered"
    return "reader_error"  # answer was retrieved, but the reader picked a different span


def eval_lectures(cfg: Config, lectures: list[LectureExample]) -> tuple[dict, list[dict]]:
    summ_rows, qa_rows = [], []
    for lec in lectures:
        t0 = time.perf_counter()
        lecture = build_lecture(lec.segments, cfg, lec.video_id)
        if lec.summary:
            k = len(lec.summary)  # match the reference length so ROUGE compares like with like
            for method in (cfg.summarizer.name, "lead"):
                params = cfg.summarizer.params if method == cfg.summarizer.name else {}
                points = summarize(lecture.sentences, k, method=method, **params)
                summ_rows.append(
                    {
                        "lecture": lec.id,
                        "method": method,
                        "k": k,
                        **rouge([s.text for s in points], lec.summary),
                    }
                )
        for item in lec.qa:
            result = ask(item.question, lecture, cfg)
            ans = result.answer
            prediction = ans.text if ans.is_answerable else ""
            em, f1 = squad_v2_scores(prediction, item.answers)
            hit = (
                retrieval_hit(
                    [c for c, _ in result.retrieved],
                    item.answers,
                    item.answer_start_time if lecture.has_timestamps else None,
                )
                if item.answerable
                else None
            )
            ts_ok = None
            if (
                item.answerable
                and ans.is_answerable
                and item.answer_start_time is not None
                and lecture.has_timestamps
            ):
                ts_ok = timestamp_hit(ans.start, item.answer_start_time)
            qa_rows.append(
                {
                    "lecture": lec.id,
                    "question": item.question,
                    "gold": item.answers,
                    "prediction": prediction,
                    "answerable": item.answerable,
                    "em": em,
                    "f1": f1,
                    "retrieval_hit": hit,
                    "timestamp_ok": ts_ok,
                    "confidence": round(ans.confidence, 4),
                    "no_answer_prob": round(ans.no_answer_prob, 4),
                    "best_span": ans.chunk.text[ans.char_start : ans.char_end] if ans.chunk else "",
                    "pred_time": ans.start,
                    "gold_time": item.answer_start_time,
                    "retrieved": [(round(c.start, 1), round(s, 3)) for c, s in result.retrieved],
                    "error_type": error_type(item.answerable, ans.is_answerable, em, hit),
                }
            )
        logger.info("Lecture %s done in %.0fs", lec.id, time.perf_counter() - t0)

    hits = [r["retrieval_hit"] for r in qa_rows if r["retrieval_hit"] is not None]
    ts = [r["timestamp_ok"] for r in qa_rows if r["timestamp_ok"] is not None]
    by_type: dict[str, int] = {}
    for r in qa_rows:
        by_type[r["error_type"]] = by_type.get(r["error_type"], 0) + 1
    methods = sorted({r["method"] for r in summ_rows})
    summary = {
        "n_lectures": len(lectures),
        "summarization": {
            m: {
                key: _mean([r[key] for r in summ_rows if r["method"] == m])
                for key in ("rouge1", "rouge2", "rougeLsum")
            }
            for m in methods
        },
        "qa": summarize_squad(qa_rows) if qa_rows else {},
        f"retrieval_recall@{cfg.retriever.top_k}": _mean([float(h) for h in hits]),
        "timestamp_within_15s": _mean([float(t) for t in ts]),
        "timestamp_n": len(ts),
        "error_types": by_type,
        "per_lecture_summaries": summ_rows,
    }
    return summary, qa_rows


# --- Public benchmarks -----------------------------------------------------------------


def eval_squad(cfg: Config, n: int, seed: int) -> tuple[dict, list[dict]]:
    """Reader only: each SQuAD paragraph is given as a single chunk (no retrieval)."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", data_files=SQUAD_FILE, split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    rows = []
    for i, ex in enumerate(ds):
        chunk = Chunk.from_sentences([Sentence(ex["context"], 0.0, 0.0, 0)])
        ans = qa.answer(ex["question"], [chunk], **_qa_kwargs(cfg))
        prediction = ans.text if ans.is_answerable else ""
        golds = ex["answers"]["text"]
        em, f1 = squad_v2_scores(prediction, golds)
        rows.append(
            {
                "id": ex["id"],
                "question": ex["question"],
                "gold": golds,
                "prediction": prediction,
                "answerable": bool(golds),
                "em": em,
                "f1": f1,
            }
        )
        if (i + 1) % 100 == 0:
            logger.info("SQuAD %d/%d", i + 1, len(ds))
    return summarize_squad(rows), rows


def eval_cnndm(cfg: Config, n: int, k: int, seed: int) -> dict:
    from datasets import load_dataset

    ds = load_dataset("abisee/cnn_dailymail", data_files=CNNDM_FILE, split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    methods = [cfg.summarizer.name, "lead"]
    scores: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    for i, ex in enumerate(ds):
        sentences = split([RawSegment(ex["article"], 0.0, 0.0)], method=cfg.segmenter.name)
        reference = [h.strip() for h in ex["highlights"].split("\n") if h.strip()]
        for m in methods:
            params = cfg.summarizer.params if m == cfg.summarizer.name else {}
            points = summarize(sentences, k, method=m, **params)
            scores[m].append(rouge([s.text for s in points], reference))
        if (i + 1) % 100 == 0:
            logger.info("CNN/DM %d/%d", i + 1, len(ds))
    return {
        "n": len(ds),
        "k": k,
        **{
            m: {key: _mean([s[key] for s in rows]) for key in ("rouge1", "rouge2", "rougeLsum")}
            for m, rows in scores.items()
        },
    }


# --- Report ----------------------------------------------------------------------------


def _relative(path: str) -> str:
    """Path relative to the project root when possible (keeps reports machine-independent)."""
    root = RESULTS_DIR.parent
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return path


def _pct(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def _num(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"


def markdown_report(res: dict) -> str:
    out = [
        f"# Evaluation results ({res['timestamp']})",
        "",
        f"Config: `{res['config_path']}`; summarizer `{res['config']['summarizer']['name']}`, "
        f"retriever `{res['config']['retriever']['name']}`, QA model "
        f"`{res['config']['qa']['model']}`, null threshold "
        f"{res['config']['qa']['null_score_diff_threshold']}.",
        "",
    ]

    summ_rows = []
    if "cnndm" in res:
        c = res["cnndm"]
        for m in (res["config"]["summarizer"]["name"], "lead"):
            summ_rows.append((f"CNN/DailyMail (n={c['n']}, k={c['k']})", m, c[m]))
    lec = res.get("lectures")
    if lec and lec["summarization"]:
        for m, s in lec["summarization"].items():
            summ_rows.append(
                (f"Lectures (n={lec['n_lectures']}, k = no. of reference points)", m, s)
            )
    if summ_rows:
        out += [
            "## Summarization (ROUGE F1, %)",
            "",
            "| dataset | method | ROUGE-1 | ROUGE-2 | ROUGE-Lsum |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {d} | {m} | {_pct(s['rouge1'])} | {_pct(s['rouge2'])} | {_pct(s['rougeLsum'])} |"
            for d, m, s in summ_rows
        ]
        out.append("")

    qa_rows = []
    if "squad" in res:
        qa_rows.append(("SQuAD 2.0 dev (reader only)", res["squad"], "–", "–"))
    if lec and lec["qa"]:
        k = res["config"]["retriever"]["top_k"]
        qa_rows.append(
            (
                "Lectures (retrieve + read)",
                lec["qa"],
                _pct(lec[f"retrieval_recall@{k}"]),
                f"{_pct(lec['timestamp_within_15s'])} (n={lec['timestamp_n']})",
            )
        )
    if qa_rows:
        k = res["config"]["retriever"]["top_k"]
        out += [
            "## Question answering (SQuAD v2 metrics, %)",
            "",
            f"| dataset | n | EM | F1 | HasAns EM | HasAns F1 | NoAns acc | recall@{k} "
            "| timestamp ≤15 s |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        out += [
            f"| {d} | {q['n']} | {_num(q['exact'])} | {_num(q['f1'])} | "
            f"{_num(q['HasAns_exact'])} | {_num(q['HasAns_f1'])} | {_num(q['NoAns_exact'])} "
            f"| {r} | {t} |"
            for d, q, r, t in qa_rows
        ]
        out.append("")
    if lec and lec["error_types"]:
        out += ["## Lecture QA outcomes", "", "| outcome | count |", "|---|---|"]
        out += [f"| {t} | {n} |" for t, n in sorted(lec["error_types"].items())]
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--lectures", default=str(LECTURES_DIR), help="test set folder")
    parser.add_argument("--squad", type=int, default=0, help="SQuAD 2.0 dev sample size")
    parser.add_argument("--cnndm", type=int, default=0, help="CNN/DailyMail test sample size")
    parser.add_argument("--cnndm-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--no-lectures", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles use cp1252
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in (
        "httpx",
        "httpx2",
        "huggingface_hub",
        "lecture_qa.retrieve.bm25",
        "lecture_qa.qa",
        "datasets",
        "absl",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res: dict = {
        "timestamp": stamp,
        "config_path": _relative(args.config),
        "config": asdict(cfg),
        "seed": args.seed,
    }
    errors: dict[str, list[dict]] = {}

    if not args.no_lectures:
        lectures = load_lecture_set(Path(args.lectures))
        if not lectures:
            logger.warning("No lectures found under %s", args.lectures)
        else:
            res["lectures"], rows = eval_lectures(cfg, lectures)
            errors["lectures"] = [r for r in rows if r["error_type"] != "correct"]
    if args.squad:
        res["squad"], rows = eval_squad(cfg, args.squad, args.seed)
        errors["squad"] = [r for r in rows if r["em"] < 1.0]
    if args.cnndm:
        res["cnndm"] = eval_cnndm(cfg, args.cnndm, args.cnndm_k, args.seed)

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "errors").mkdir(exist_ok=True)
    (RESULTS_DIR / f"{stamp}.json").write_text(json.dumps(res, indent=2, default=str))
    report = markdown_report(res)
    (RESULTS_DIR / f"{stamp}.md").write_text(report, encoding="utf-8")
    for name, rows in errors.items():
        path = RESULTS_DIR / "errors" / f"{stamp}_{name}.jsonl"
        path.write_text("".join(json.dumps(r, default=str) + "\n" for r in rows), encoding="utf-8")
    print(report)
    logger.info("Saved results/%s.json, results/%s.md and results/errors/", stamp, stamp)


if __name__ == "__main__":
    main()
