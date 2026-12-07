"""CPU speed of QA readers on identical input.

    python -m eval.speed                       # RoBERTa vs our DistilBERT, test lectures
    python -m eval.speed --models a,b --n 30

For every question the passages are retrieved once (BM25, top_k from the config) and each
model then reads exactly the same passages. Models are timed in alternation, question by
question, so background load on the computer affects both equally. Reports the median
seconds per question and writes results/speed_<timestamp>.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import statistics
import time
from datetime import datetime

import torch

from eval.lecture_set import load_lecture_set
from eval.run import RESULTS_DIR
from lecture_qa import qa
from lecture_qa.config import load_config
from lecture_qa.pipeline import build_lecture
from lecture_qa.retrieve import retrieve

logger = logging.getLogger("eval.speed")
DEFAULT_MODELS = "deepset/roberta-base-squad2,models/distilbert-base-uncased-squad2"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--models", default=DEFAULT_MODELS, help="comma-separated")
    parser.add_argument("--split", default="test", choices=["test", "dev", "all"])
    parser.add_argument("--n", type=int, default=30, help="questions to time")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    models = args.models.split(",")
    kwargs = {
        "max_seq_len": cfg.qa.max_seq_len,
        "doc_stride": cfg.qa.doc_stride,
        "max_answer_len": cfg.qa.max_answer_len,
        "null_score_diff_threshold": cfg.qa.null_score_diff_threshold,
    }

    # The same (question, passages) pairs for every model.
    jobs = []
    for lec in load_lecture_set(split=args.split):
        lecture = build_lecture(lec.segments, cfg, lec.video_id)
        for item in lec.qa:
            ranked = retrieve(
                item.question, lecture.chunks, cfg.retriever.top_k, method=cfg.retriever.name
            )
            jobs.append((item.question, [c for c, _ in ranked]))
    jobs = jobs[:: max(1, len(jobs) // args.n)][: args.n]  # spread over all lectures

    for m in models:  # load + warm up, so loading time is not counted
        qa.answer(jobs[0][0], jobs[0][1], model_name=m, **kwargs)

    times: dict[str, list[float]] = {m: [] for m in models}
    for i, (question, chunks) in enumerate(jobs):
        for m in models:
            t0 = time.perf_counter()
            qa.answer(question, chunks, model_name=m, **kwargs)
            times[m].append(time.perf_counter() - t0)
        if (i + 1) % 10 == 0:
            logger.info("%d/%d questions", i + 1, len(jobs))

    result = {
        "n_questions": len(jobs),
        "split": args.split,
        "top_k": cfg.retriever.top_k,
        "seconds_per_question": {
            m: {
                "median": round(statistics.median(t), 3),
                "mean": round(statistics.mean(t), 3),
                "min": round(min(t), 3),
                "max": round(max(t), 3),
            }
            for m, t in times.items()
        },
        "environment": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "processor": platform.processor(),
            "platform": platform.platform(),
        },
    }
    if len(models) == 2:
        a, b = (result["seconds_per_question"][m]["median"] for m in models)
        result["speedup_second_vs_first"] = round(a / b, 2)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS_DIR / f"speed_{stamp}.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    logger.info("Saved %s", out.relative_to(RESULTS_DIR.parent))


if __name__ == "__main__":
    main()
