"""Retrieval: retrieve(question, chunks, top_k) -> [(chunk, score), ...] best first."""

from __future__ import annotations

from functools import lru_cache

from lecture_qa.nlp import get_nlp
from lecture_qa.registry import RETRIEVERS
from lecture_qa.types import Chunk


@lru_cache(maxsize=8192)
def normalize(text: str) -> tuple[str, ...]:
    """Lowercased lemmas without stopwords/punctuation. Used for matching only;
    chunks keep their original text. Cached so each chunk is processed once."""
    doc = get_nlp()(text)
    return tuple(
        tok.lemma_.lower()
        for tok in doc
        if not (tok.is_stop or tok.is_punct or tok.is_space) and tok.lemma_.strip()
    )


def retrieve(
    question: str, chunks: list[Chunk], top_k: int = 5, method: str = "bm25"
) -> list[tuple[Chunk, float]]:
    """Stage interface: the top_k chunks most relevant to the question, best first."""
    return RETRIEVERS.get(method)(question, chunks, top_k)


# Import implementations so they register themselves.
from lecture_qa.retrieve import bm25, tfidf  # noqa: E402, F401
