"""LexRank (Erkan & Radev, 2004), the thresholded version.

Like TextRank, sentences are nodes and centrality is computed with PageRank. The difference:
TextRank (our implementation) keeps a *weighted* edge between every pair of sentences, so
many weak similarities add up; LexRank only connects sentences whose cosine similarity is
above a threshold and treats every edge equally, so a sentence is central when it is clearly
similar to many others. 0.1 is the threshold recommended in the paper (not tuned by us).
"""

from __future__ import annotations

import logging

import networkx as nx
import numpy as np

from lecture_qa.registry import SUMMARIZERS
from lecture_qa.summarize import candidates, select_diverse
from lecture_qa.summarize.textrank import tfidf_similarity
from lecture_qa.types import Sentence

logger = logging.getLogger(__name__)

LEXRANK_THRESHOLD = 0.1  # Erkan & Radev (2004)


@SUMMARIZERS.register("lexrank")
def lexrank(
    sentences: list[Sentence],
    k: int,
    min_tokens: int = 6,
    redundancy_threshold: float = 0.5,
    similarity_threshold: float = LEXRANK_THRESHOLD,
) -> list[Sentence]:
    """PageRank on the unweighted graph of clearly similar sentences; top-k in order."""
    pool = candidates(sentences, min_tokens)
    if len(pool) <= k:
        return pool
    try:
        sim = tfidf_similarity([s.text for s in pool])
    except ValueError:  # every sentence was only stopwords
        return pool[:k]

    adjacency = (sim > similarity_threshold).astype(float)
    np.fill_diagonal(adjacency, 0.0)
    graph = nx.from_numpy_array(adjacency)
    try:
        ranks = nx.pagerank(graph, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        logger.warning("PageRank did not converge; falling back to degree")
        ranks = dict(enumerate(adjacency.sum(axis=1)))
    scores = np.array([ranks[i] for i in range(len(pool))])

    chosen = select_diverse(scores, sim, k, redundancy_threshold)
    return sorted((pool[i] for i in chosen), key=lambda s: s.idx)
