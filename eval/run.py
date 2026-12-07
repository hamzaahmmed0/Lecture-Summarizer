"""Evaluation harness.

    python -m eval.run                                  # lecture test set, all summarizers
    python -m eval.run --split dev                      # the dev lecture (for tuning)
    python -m eval.run --retrievers all                 # + compare every retriever
    python -m eval.run --squad 500 --cnndm 1000         # + public benchmarks
    python -m eval.run --summarizers textrank,lead      # only some methods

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
from dataclasses import asdict, replace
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
from lecture_qa.registry import RETRIEVERS, SUMMARIZERS, Registry
from lecture_qa.retrieve import retrieve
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


def _median(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _summarizer_params(cfg: Config, method: str) -> dict:
    """Content-based summarizers share the config's params; Lead takes none."""
    return {} if method == "lead" else dict(cfg.summarizer.params)


def _with_retriever(cfg: Config, name: str) -> Config:
    return replace(cfg, retriever=replace(cfg.retriever, name=name))


RECALL_KS = (1, 3, 5, 10)
SUMMARY_KEYS = ("rouge1", "rouge2", "rougeLsum")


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


def _qa_row(lec_id: str, item, lecture, cfg: Config) -> dict:
    """Run retrieve + read for one question and score it."""
    t0 = time.perf_counter()
    result = ask(item.question, lecture, cfg)
    seconds = time.perf_counter() - t0
    ans = result.answer
    prediction = ans.text if ans.is_answerable else ""
    em, f1 = squad_v2_scores(prediction, item.answers)
    answer_time = item.answer_start_time if lecture.has_timestamps else None
    hit = (
        retrieval_hit([c for c, _ in result.retrieved], item.answers, answer_time)
        if item.answerable
        else None
    )
    ts_ok = None
    if item.answerable and ans.is_answerable and answer_time is not None:
        ts_ok = timestamp_hit(ans.start, answer_time)
    return {
        "lecture": lec_id,
        "retriever": cfg.retriever.name,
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
        "seconds": round(seconds, 3),
    }


def eval_lectures(
    cfg: Config,
    lectures: list[LectureExample],
    summarizers: list[str],
    retrievers: list[str],
) -> tuple[dict, list[dict]]:
    """Score every summarizer and every retriever (+ the reader) on the same lectures."""
    summ_rows: list[dict] = []
    qa_rows: list[dict] = []
    recall_hits: dict[str, dict[int, list[float]]] = {
        r: {k: [] for k in RECALL_KS} for r in retrievers
    }
    for lec in lectures:
        t0 = time.perf_counter()
        lecture = build_lecture(lec.segments, cfg, lec.video_id)
        if lec.summary:
            k = len(lec.summary)  # match the reference length so ROUGE compares like with like
            for method in summarizers:
                points = summarize(
                    lecture.sentences, k, method=method, **_summarizer_params(cfg, method)
                )
                summ_rows.append(
                    {
                        "lecture": lec.id,
                        "method": method,
                        "k": k,
                        **rouge([s.text for s in points], lec.summary),
                    }
                )
        answer_time_known = lecture.has_timestamps
        for r in retrievers:
            # Retrieval-only recall curve (cheap: no reader needed).
            for item in lec.qa:
                if not item.answerable:
                    continue
                ranked = retrieve(item.question, lecture.chunks, max(RECALL_KS), method=r)
                when = item.answer_start_time if answer_time_known else None
                for k in RECALL_KS:
                    hit = retrieval_hit([c for c, _ in ranked[:k]], item.answers, when)
                    recall_hits[r][k].append(float(hit))
            # Full retrieve + read.
            cfg_r = _with_retriever(cfg, r)
            qa_rows += [_qa_row(lec.id, item, lecture, cfg_r) for item in lec.qa]
        logger.info("Lecture %s done in %.0fs", lec.id, time.perf_counter() - t0)

    qa_by_retriever = {}
    for r in retrievers:
        rows = [row for row in qa_rows if row["retriever"] == r]
        ts = [row["timestamp_ok"] for row in rows if row["timestamp_ok"] is not None]
        by_type: dict[str, int] = {}
        for row in rows:
            by_type[row["error_type"]] = by_type.get(row["error_type"], 0) + 1
        qa_by_retriever[r] = {
            "scores": summarize_squad(rows) if rows else {},
            "recall_at": {k: _mean(recall_hits[r][k]) for k in RECALL_KS},
            "timestamp_within_15s": _mean([float(t) for t in ts]),
            "timestamp_n": len(ts),
            "error_types": by_type,
            # median, so the one-off model load on the first question doesn't skew it
            "seconds_per_question": _median([row["seconds"] for row in rows]),
        }
    summary = {
        "n_lectures": len(lectures),
        "summarization": {
            m: {key: _mean([r[key] for r in summ_rows if r["method"] == m]) for key in SUMMARY_KEYS}
            for m in summarizers
            if any(r["method"] == m for r in summ_rows)
        },
        "qa": qa_by_retriever,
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
        t0 = time.perf_counter()
        ans = qa.answer(ex["question"], [chunk], **_qa_kwargs(cfg))
        seconds = time.perf_counter() - t0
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
                "seconds": round(seconds, 3),
            }
        )
        if (i + 1) % 100 == 0:
            logger.info("SQuAD %d/%d", i + 1, len(ds))
    scores = summarize_squad(rows)
    scores["seconds_per_question"] = _median([row["seconds"] for row in rows])
    return scores, rows


def eval_cnndm(cfg: Config, n: int, k: int, seed: int, summarizers: list[str]) -> dict:
    """ROUGE of each summarizer on the same sample of CNN/DailyMail test articles."""
    from datasets import load_dataset

    ds = load_dataset("abisee/cnn_dailymail", data_files=CNNDM_FILE, split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    scores: dict[str, list[dict[str, float]]] = {m: [] for m in summarizers}
    for i, ex in enumerate(ds):
        sentences = split([RawSegment(ex["article"], 0.0, 0.0)], method=cfg.segmenter.name)
        reference = [h.strip() for h in ex["highlights"].split("\n") if h.strip()]
        for m in summarizers:
            points = summarize(sentences, k, method=m, **_summarizer_params(cfg, m))
            scores[m].append(rouge([s.text for s in points], reference))
        if (i + 1) % 100 == 0:
            logger.info("CNN/DM %d/%d", i + 1, len(ds))
    return {
        "n": len(ds),
        "k": k,
        "methods": {
            m: {key: _mean([s[key] for s in rows]) for key in SUMMARY_KEYS}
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


def _is_missing(x: float | None) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _pct(x: float | None) -> str:
    return "–" if _is_missing(x) else f"{100 * x:.1f}"


def _num(x: float | None) -> str:
    return "–" if _is_missing(x) else f"{x:.1f}"


def _sec(x: float | None) -> str:
    return "–" if _is_missing(x) else f"{x:.2f}"


def _recall(recall_at: dict, k: int) -> float | None:
    # JSON round-trips turn int keys into strings; accept both.
    return recall_at.get(k, recall_at.get(str(k)))


def markdown_report(res: dict) -> str:
    cfg = res["config"]
    top_k = cfg["retriever"]["top_k"]
    out = [
        f"# Evaluation results ({res['timestamp']})",
        "",
        f"Config: `{res['config_path']}`; QA model `{cfg['qa']['model']}`, null threshold "
        f"{cfg['qa']['null_score_diff_threshold']}, retrieval top_k {top_k}, seed {res['seed']}.",
        "",
    ]
    lec = res.get("lectures")
    lec_name = f"Lectures ({res['split']})" if "split" in res else "Lectures"

    summ_rows = []
    if "cnndm" in res:
        c = res["cnndm"]
        summ_rows += [
            (f"CNN/DailyMail (n={c['n']}, k={c['k']})", m, s) for m, s in c["methods"].items()
        ]
    if lec and lec["summarization"]:
        label = f"{lec_name}, n={lec['n_lectures']}, k = no. of reference points"
        summ_rows += [(label, m, s) for m, s in lec["summarization"].items()]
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
        qa_rows.append(
            (
                "SQuAD 2.0 dev",
                "– (reader only)",
                res["squad"],
                "–",
                "–",
                _sec(res["squad"].get("seconds_per_question")),
            )
        )
    if lec:
        for r, q in lec["qa"].items():
            if q["scores"]:
                qa_rows.append(
                    (
                        lec_name,
                        r,
                        q["scores"],
                        _pct(_recall(q["recall_at"], top_k)),
                        f"{_pct(q['timestamp_within_15s'])} (n={q['timestamp_n']})",
                        _sec(q.get("seconds_per_question")),
                    )
                )
    if qa_rows:
        out += [
            "## Question answering (SQuAD v2 metrics, %)",
            "",
            f"| dataset | retriever | n | EM | F1 | HasAns EM | HasAns F1 | NoAns acc "
            f"| recall@{top_k} | timestamp ≤15 s | s/question |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        out += [
            f"| {d} | {r} | {q['n']} | {_num(q['exact'])} | {_num(q['f1'])} | "
            f"{_num(q['HasAns_exact'])} | {_num(q['HasAns_f1'])} | {_num(q['NoAns_exact'])} "
            f"| {rec} | {ts} | {sec} |"
            for d, r, q, rec, ts, sec in qa_rows
        ]
        out.append("")

    if lec and lec["qa"]:
        out += [
            "## Lecture retrieval recall (answer inside the top k passages, %)",
            "",
            "| retriever | " + " | ".join(f"recall@{k}" for k in RECALL_KS) + " |",
            "|---|" + "---|" * len(RECALL_KS),
        ]
        out += [
            f"| {r} | " + " | ".join(_pct(_recall(q["recall_at"], k)) for k in RECALL_KS) + " |"
            for r, q in lec["qa"].items()
        ]
        out.append("")
        retrievers = list(lec["qa"])
        outcomes = sorted({t for q in lec["qa"].values() for t in q["error_types"]})
        out += [
            "## Lecture QA outcomes (number of questions)",
            "",
            "| outcome | " + " | ".join(retrievers) + " |",
            "|---|" + "---|" * len(retrievers),
        ]
        out += [
            f"| {t} | "
            + " | ".join(str(lec["qa"][r]["error_types"].get(t, 0)) for r in retrievers)
            + " |"
            for t in outcomes
        ]
        out.append("")
    return "\n".join(out)


def _names(value: str, registry: Registry, default: list[str]) -> list[str]:
    """Parse a comma-separated list of implementation names ('all' = every registered one)."""
    if not value:
        return default
    names = registry.names() if value == "all" else [v.strip() for v in value.split(",")]
    for name in names:
        registry.get(name)  # fail early with the list of valid names
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation harness.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--lectures", default=str(LECTURES_DIR), help="test set folder")
    parser.add_argument(
        "--split", default="test", choices=["test", "dev", "all"], help="see splits.json"
    )
    parser.add_argument("--squad", type=int, default=0, help="SQuAD 2.0 dev sample size")
    parser.add_argument("--cnndm", type=int, default=0, help="CNN/DailyMail test sample size")
    parser.add_argument("--cnndm-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--no-lectures", action="store_true")
    parser.add_argument(
        "--summarizers", default="all", help="comma-separated names, or 'all' (default)"
    )
    parser.add_argument(
        "--retrievers",
        default="",
        help="comma-separated names or 'all'; default: the config's retriever",
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles use cp1252
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in (
        "httpx",
        "httpx2",
        "huggingface_hub",
        "lecture_qa.retrieve.bm25",
        "lecture_qa.retrieve.tfidf",
        "lecture_qa.qa",
        "datasets",
        "absl",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    summarizers = _names(args.summarizers, SUMMARIZERS, [cfg.summarizer.name, "lead"])
    retrievers = _names(args.retrievers, RETRIEVERS, [cfg.retriever.name])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    res: dict = {
        "timestamp": stamp,
        "config_path": _relative(args.config),
        "config": asdict(cfg),
        "seed": args.seed,
        "summarizers": summarizers,
        "retrievers": retrievers,
        "split": args.split,
    }
    errors: dict[str, list[dict]] = {}

    if not args.no_lectures:
        lectures = load_lecture_set(Path(args.lectures), args.split)
        if not lectures:
            logger.warning("No lectures found under %s", args.lectures)
        else:
            res["lectures"], rows = eval_lectures(cfg, lectures, summarizers, retrievers)
            errors["lectures"] = [r for r in rows if r["error_type"] != "correct"]
    if args.squad:
        res["squad"], rows = eval_squad(cfg, args.squad, args.seed)
        errors["squad"] = [r for r in rows if r["em"] < 1.0]
    if args.cnndm:
        res["cnndm"] = eval_cnndm(cfg, args.cnndm, args.cnndm_k, args.seed, summarizers)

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
