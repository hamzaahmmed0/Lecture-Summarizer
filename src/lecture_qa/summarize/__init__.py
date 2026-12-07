"""Extractive summarization: summarize(sentences, k) -> key-point sentences.

Every summarizer only has to *score* sentences; candidate filtering, redundancy removal
and chronological ordering are shared here so variants are compared fairly.
"""

from __future__ import annotations

import re

import numpy as np

from lecture_qa.registry import SUMMARIZERS
from lecture_qa.types import Sentence

_WORD = re.compile(r"\w+")


def default_k(n_sentences: int, ratio: float = 0.05, min_k: int = 5, max_k: int = 15) -> int:
    """Number of key points that scales with lecture length: clamp(n * ratio, min_k, max_k)."""
    return int(min(max(round(n_sentences * ratio), min_k), max_k))


def candidates(sentences: list[Sentence], min_tokens: int) -> list[Sentence]:
    """Sentences long enough to be a key point."""
    return [s for s in sentences if len(_WORD.findall(s.text)) >= min_tokens]


def select_diverse(
    scores: np.ndarray, similarity: np.ndarray, k: int, redundancy_threshold: float
) -> list[int]:
    """Greedy pick by score, skipping items too similar to anything already picked."""
    chosen: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if len(chosen) == k:
            break
        if all(similarity[i, j] <= redundancy_threshold for j in chosen):
            chosen.append(int(i))
    return chosen


def summarize(
    sentences: list[Sentence], k: int, method: str = "textrank", **params: object
) -> list[Sentence]:
    """Stage interface: return k key-point sentences in chronological order."""
    return SUMMARIZERS.get(method)(sentences, k, **params)


# Import implementations so they register themselves.
from lecture_qa.summarize import centroid, lead, lexrank, textrank  # noqa: E402, F401
