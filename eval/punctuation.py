"""Evaluate punctuation restoration against human-written captions.

Manual captions are punctuated by people, so they serve as ground truth: we strip the
punctuation, restore it with a model, and compare per-word labels.

    python -m eval.punctuation --video HtSuA80QTyo --models \
        oliverguhr/fullstop-punctuation-multilingual-base \
        oliverguhr/fullstop-punctuation-multilang-large
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from lecture_qa import ingest, preprocess
from lecture_qa.punctuate import SENTENCE_END, model_predictor, restore
from lecture_qa.types import RawSegment

logger = logging.getLogger(__name__)
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def word_labels(segments: list[RawSegment]) -> list[str]:
    """Per-word label from trailing punctuation: 'END' (. ? !), 'COMMA' or 'O'."""
    labels = []
    for seg in segments:
        for word in seg.text.split():
            core = word.rstrip(".,;:!?-\"')")
            if not any(ch.isalnum() for ch in core):
                continue  # standalone "--" etc. are not words for the model either
            tail = word[len(core) :]
            if any(m in tail for m in SENTENCE_END):
                labels.append("END")
            elif "," in tail:
                labels.append("COMMA")
            else:
                labels.append("O")
    return labels


def prf(gold: list[str], pred: list[str], label: str) -> dict[str, float]:
    tp = sum(g == p == label for g, p in zip(gold, pred, strict=True))
    n_pred = sum(p == label for p in pred)
    n_gold = sum(g == label for g in gold)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def evaluate(segments: list[RawSegment], model_name: str) -> dict[str, object]:
    gold = word_labels(segments)
    predict = model_predictor(model_name)  # load before timing
    t0 = time.perf_counter()
    restored = restore(segments, predict)
    seconds = time.perf_counter() - t0
    pred = word_labels(restored)
    if len(pred) != len(gold):
        raise RuntimeError(f"word count changed: {len(gold)} -> {len(pred)}")
    return {
        "model": model_name,
        "words": len(gold),
        "seconds": round(seconds, 1),
        "sentence_end": prf(gold, pred, "END"),
        "comma": prf(gold, pred, "COMMA"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", required=True, help="YouTube id with MANUAL captions")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--max-words", type=int, default=0, help="0 = whole lecture")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    segments = preprocess.clean(ingest.load_youtube(f"https://youtu.be/{args.video}"))
    if args.max_words:
        kept, n = [], 0
        for seg in segments:
            if n >= args.max_words:
                break
            kept.append(seg)
            n += len(seg.text.split())
        segments = kept

    results = [evaluate(segments, m) for m in args.models]
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"punctuation_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"video": args.video, "results": results}, indent=2))

    print(f"\nPunctuation restoration vs manual captions ({args.video})\n")
    print("| model | words | CPU s | sentence-end P / R / F1 | comma P / R / F1 |")
    print("|---|---|---|---|---|")
    for r in results:
        se, co = r["sentence_end"], r["comma"]
        print(
            f"| {r['model'].split('/')[-1]} | {r['words']} | {r['seconds']} "
            f"| {se['precision']} / {se['recall']} / {se['f1']} "
            f"| {co['precision']} / {co['recall']} / {co['f1']} |"
        )
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
