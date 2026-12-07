import pytest

from lecture_qa.summarize import default_k, summarize
from lecture_qa.types import Sentence

TEXTS = [
    "Okay let's start.",  # too short: never a key point
    "Neural networks learn weights by minimizing a loss function with gradient descent.",
    "Gradient descent updates the network weights in the direction that reduces the loss.",
    "Gradient descent updates the network weights in the direction that reduces loss.",  # dup
    "The lecture also mentioned that the room will change next week for exams.",
    "Backpropagation computes the gradient of the loss with respect to every weight.",
    "Choosing the learning rate for gradient descent controls how fast the loss decreases.",
]


def _sents():
    return [Sentence(t, float(i * 10), float(i * 10 + 9), i) for i, t in enumerate(TEXTS)]


def test_default_k_scales_and_clamps():
    assert default_k(20) == 5
    assert default_k(200) == 10
    assert default_k(2000) == 15


CONTENT_METHODS = ["textrank", "lexrank", "tfidf_centroid"]


@pytest.mark.parametrize("method", CONTENT_METHODS)
def test_returns_chronological_central_sentences(method):
    out = summarize(_sents(), k=3, method=method)
    assert len(out) == 3
    assert [s.idx for s in out] == sorted(s.idx for s in out)
    assert 0 not in {s.idx for s in out}  # short sentence filtered
    assert 4 not in {s.idx for s in out}  # off-topic sentence is least central


@pytest.mark.parametrize("method", CONTENT_METHODS)
def test_skips_near_duplicates(method):
    out = summarize(_sents(), k=4, method=method, redundancy_threshold=0.5)
    assert not {2, 3} <= {s.idx for s in out}


@pytest.mark.parametrize("method", CONTENT_METHODS)
def test_fewer_candidates_than_k_returns_all(method):
    out = summarize(_sents()[:2], k=5, method=method)
    assert [s.idx for s in out] == [1]


def test_lead_takes_the_first_k_sentences():
    assert [s.idx for s in summarize(_sents(), k=2, method="lead")] == [0, 1]
