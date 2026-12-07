import pytest

from lecture_qa.retrieve import normalize, retrieve
from lecture_qa.types import Chunk, Sentence


def _chunk(text: str, t: float) -> Chunk:
    return Chunk.from_sentences([Sentence(text, t, t + 5, int(t))])


CHUNKS = [
    _chunk("Merge sort divides the array and merges sorted halves.", 0),
    _chunk("A hash table maps keys to buckets using a hash function.", 10),
    _chunk("Dijkstra's algorithm finds shortest paths in weighted graphs.", 20),
]


def test_normalize_lemmatizes_and_drops_stopwords():
    assert normalize("The tables were hashing keys") == ("table", "hash", "key")


@pytest.mark.parametrize("method", ["bm25", "tfidf"])
def test_ranks_the_relevant_chunk_first(method):
    ranked = retrieve("How do hash tables store keys?", CHUNKS, top_k=2, method=method)
    assert len(ranked) == 2
    assert ranked[0][0].start == 10
    assert ranked[0][1] > ranked[1][1]


@pytest.mark.parametrize("method", ["bm25", "tfidf"])
def test_scores_are_never_negative_for_common_terms(method):
    # "sort" appears in every chunk: classic Okapi IDF would make it negative.
    chunks = [_chunk(f"Sorting lecture part {i} about sort order.", i) for i in range(3)]
    assert all(score >= 0 for _, score in retrieve("sort", chunks, top_k=3, method=method))


@pytest.mark.parametrize("method", ["bm25", "tfidf"])
def test_question_of_only_stopwords_does_not_crash(method):
    assert len(retrieve("what is it?", CHUNKS, top_k=3, method=method)) == 3
