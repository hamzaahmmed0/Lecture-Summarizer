"""TextRank (Mihalcea & Tarau, 2004) with TF-IDF cosine sentence similarity."""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from lecture_qa.registry import SUMMARIZERS
from lecture_qa.summarize import candidates, select_diverse
from lecture_qa.types import Sentence

logger = logging.getLogger(__name__)


def tfidf_similarity(texts: list[str]) -> np.ndarray:
    """Pairwise cosine similarity of TF-IDF sentence vectors (English stopwords removed)."""
    vectors = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(texts)
    return cosine_similarity(vectors)


@SUMMARIZERS.register("textrank")
def textrank(
    sentences: list[Sentence],
    k: int,
    min_tokens: int = 6,
    redundancy_threshold: float = 0.5,
) -> list[Sentence]:
    """Rank sentences by PageRank on the similarity graph; return top-k chronologically."""
    pool = candidates(sentences, min_tokens)
    if len(pool) <= k:
        return pool
    try:
        sim = tfidf_similarity([s.text for s in pool])
    except ValueError:  # every sentence was only stopwords
        return pool[:k]

    graph_weights = sim.copy()
    np.fill_diagonal(graph_weights, 0.0)  # no self-loops
    graph = nx.from_numpy_array(graph_weights)
    try:
        ranks = nx.pagerank(graph, weight="weight", max_iter=200)
    except nx.PowerIterationFailedConvergence:
        logger.warning("PageRank did not converge; falling back to weighted degree")
        ranks = dict(enumerate(graph_weights.sum(axis=1)))
    scores = np.array([ranks[i] for i in range(len(pool))])

    chosen = select_diverse(scores, sim, k, redundancy_threshold)
    return sorted((pool[i] for i in chosen), key=lambda s: s.idx)
