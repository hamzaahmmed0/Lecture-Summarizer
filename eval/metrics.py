"""Evaluation metrics: ROUGE, SQuAD v2 EM/F1, retrieval recall@k, timestamp accuracy.

The SQuAD v2 functions follow the official evaluation script
(https://rajpurkar.github.io/SQuAD-explorer/, evaluate-v2.0.py) line for line, so our
numbers are comparable with published results without downloading the script at runtime.
"""

from __future__ import annotations

import collections
import re
import string
from functools import lru_cache

from rouge_score import rouge_scorer

from lecture_qa.types import Chunk

# --- ROUGE -----------------------------------------------------------------------------

ROUGE_TYPES = ("rouge1", "rouge2", "rougeLsum")


@lru_cache(maxsize=1)
def _scorer() -> rouge_scorer.RougeScorer:
    return rouge_scorer.RougeScorer(list(ROUGE_TYPES), use_stemmer=True)


def rouge(prediction: list[str], reference: list[str]) -> dict[str, float]:
    """ROUGE-1/2/Lsum F1 between two summaries given as lists of sentences.

    rougeLsum splits on newlines, so each key point / highlight is one line; this is the
    standard way CNN/DailyMail results are reported.
    """
    scores = _scorer().score("\n".join(reference), "\n".join(prediction))
    return {name: scores[name].fmeasure for name in ROUGE_TYPES}


# --- SQuAD v2 (official script logic) --------------------------------------------------

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation, articles and extra whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _tokens(s: str) -> list[str]:
    return normalize_answer(s).split() if s else []


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_toks, gold_toks = _tokens(prediction), _tokens(gold)
    if not pred_toks or not gold_toks:
        # If either is no-answer, F1 is 1 if they agree, 0 otherwise.
        return float(pred_toks == gold_toks)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_toks)
    recall = overlap / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def squad_v2_scores(prediction: str, gold_answers: list[str]) -> tuple[float, float]:
    """(EM, F1) for one question: max over gold answers. Empty gold list = unanswerable,
    and the prediction must then be "" (no answer) to score 1."""
    golds = [a for a in gold_answers if normalize_answer(a)] or [""]
    em = max(exact_match(prediction, g) for g in golds)
    f1 = max(token_f1(prediction, g) for g in golds)
    return em, f1


def summarize_squad(rows: list[dict]) -> dict[str, float | int]:
    """Aggregate per-question rows {'em','f1','answerable'} into the usual report numbers."""

    def mean(xs: list[float]) -> float:
        return 100.0 * sum(xs) / len(xs) if xs else float("nan")

    has = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    return {
        "n": len(rows),
        "exact": mean([r["em"] for r in rows]),
        "f1": mean([r["f1"] for r in rows]),
        "HasAns_n": len(has),
        "HasAns_exact": mean([r["em"] for r in has]),
        "HasAns_f1": mean([r["f1"] for r in has]),
        "NoAns_n": len(no),
        "NoAns_exact": mean([r["em"] for r in no]),
    }


# --- Retrieval and timestamps ----------------------------------------------------------


def retrieval_hit(
    retrieved: list[Chunk],
    gold_answers: list[str],
    answer_time: float | None = None,
    tolerance: float = 5.0,
) -> bool:
    """Was a gold answer inside the retrieved chunks?

    A chunk counts if its text contains a gold answer (after SQuAD normalization) and, when
    we know when the answer is said, the chunk's time span covers that moment (+- tolerance
    seconds, since sentence times are interpolated). The time check stops a common phrase
    like "theta n" from counting as a hit in an unrelated part of the lecture.
    """
    golds = [normalize_answer(a) for a in gold_answers if normalize_answer(a)]
    for chunk in retrieved:
        text = normalize_answer(chunk.text)
        if not any(g in text for g in golds):
            continue
        if answer_time is None or chunk.start - tolerance <= answer_time <= chunk.end + tolerance:
            return True
    return False


def timestamp_hit(predicted: float, gold: float, tolerance: float = 15.0) -> bool:
    """Is the answer's timestamp link within `tolerance` seconds of the gold moment?"""
    return abs(predicted - gold) <= tolerance
