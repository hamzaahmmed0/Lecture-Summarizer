"""BM25 (Okapi) retrieval with rank_bm25 over lemmatized, stopword-free tokens."""

from __future__ import annotations

import logging
import math

from rank_bm25 import BM25Okapi

from lecture_qa.registry import RETRIEVERS
from lecture_qa.retrieve import normalize
from lecture_qa.types import Chunk

logger = logging.getLogger(__name__)


class LuceneIdfBM25(BM25Okapi):
    """BM25Okapi with Lucene's always-positive IDF: log(1 + (N - n + 0.5) / (n + 0.5)).

    The classic Robertson IDF, log((N - n + 0.5) / (n + 0.5)), is negative for terms in
    more than half the passages. That is common here: chunks overlap by 50% and a lecture
    repeats its topic word everywhere, so matching it would *lower* a passage's score.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        n_docs = self.corpus_size
        for word, freq in nd.items():
            self.idf[word] = math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / max(len(self.idf), 1)


@RETRIEVERS.register("bm25")
def bm25(question: str, chunks: list[Chunk], top_k: int = 5) -> list[tuple[Chunk, float]]:
    """Score every chunk against the question with BM25 and return the top_k."""
    if not chunks:
        return []
    corpus = [list(normalize(c.text)) or ["<empty>"] for c in chunks]
    index = LuceneIdfBM25(corpus)
    query = list(normalize(question))
    scores = index.get_scores(query) if query else [0.0] * len(chunks)
    ranked = sorted(zip(chunks, map(float, scores), strict=True), key=lambda p: -p[1])[:top_k]
    logger.info(
        "BM25 query=%s top=%s",
        query,
        [(f"{c.start:.0f}s", round(s, 2)) for c, s in ranked],
    )
    return ranked
