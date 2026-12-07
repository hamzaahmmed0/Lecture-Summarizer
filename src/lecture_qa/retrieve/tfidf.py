"""TF-IDF cosine retrieval, the classic vector-space baseline to compare BM25 against.

Uses the same lemmatized, stopword-free tokens as BM25, so the only difference between the
two is the scoring function: BM25 saturates repeated terms and normalizes by chunk length,
while TF-IDF cosine compares the direction of the two term-weight vectors.
"""

from __future__ import annotations

import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from lecture_qa.registry import RETRIEVERS
from lecture_qa.retrieve import normalize
from lecture_qa.types import Chunk

logger = logging.getLogger(__name__)


def _identity(tokens: list[str]) -> list[str]:
    return tokens


@RETRIEVERS.register("tfidf")
def tfidf(question: str, chunks: list[Chunk], top_k: int = 5) -> list[tuple[Chunk, float]]:
    """Score every chunk by TF-IDF cosine similarity with the question; return the top_k."""
    if not chunks:
        return []
    corpus = [list(normalize(c.text)) or ["<empty>"] for c in chunks]
    vectorizer = TfidfVectorizer(analyzer=_identity, sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus)
    query = list(normalize(question))
    if query:
        scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    else:
        scores = [0.0] * len(chunks)
    ranked = sorted(zip(chunks, map(float, scores), strict=True), key=lambda p: -p[1])[:top_k]
    logger.info(
        "TF-IDF query=%s top=%s", query, [(f"{c.start:.0f}s", round(s, 3)) for c, s in ranked]
    )
    return ranked
