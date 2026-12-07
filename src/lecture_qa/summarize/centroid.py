"""TF-IDF centroid summarizer (Radev et al., 2004 style).

A sentence's score is its cosine similarity to the centroid (average TF-IDF vector) of all
candidate sentences: sentences that share the lecture's most characteristic words score
highest. No graph, so it is the simplest content-based baseline to compare TextRank against.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from lecture_qa.registry import SUMMARIZERS
from lecture_qa.summarize import candidates, select_diverse
from lecture_qa.types import Sentence


@SUMMARIZERS.register("tfidf_centroid")
def tfidf_centroid(
    sentences: list[Sentence],
    k: int,
    min_tokens: int = 6,
    redundancy_threshold: float = 0.5,
) -> list[Sentence]:
    """Rank sentences by cosine similarity to the TF-IDF centroid; return top-k in order."""
    pool = candidates(sentences, min_tokens)
    if len(pool) <= k:
        return pool
    try:
        vectors = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(
            [s.text for s in pool]
        )
    except ValueError:  # every sentence was only stopwords
        return pool[:k]
    centroid = np.asarray(vectors.mean(axis=0))
    scores = cosine_similarity(vectors, centroid).ravel()
    chosen = select_diverse(scores, cosine_similarity(vectors), k, redundancy_threshold)
    return sorted((pool[i] for i in chosen), key=lambda s: s.idx)
