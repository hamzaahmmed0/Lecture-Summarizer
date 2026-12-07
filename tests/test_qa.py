import numpy as np
import pytest

from lecture_qa.qa import NOT_COVERED, answer, best_span, select_model_inputs
from lecture_qa.types import Chunk, Sentence

# Token layout for the span tests: [CLS] q q [SEP] c c c c [SEP]
MASK = np.array([False, False, False, False, True, True, True, True, False])


def _logits(peaks: dict[int, float]) -> np.ndarray:
    x = np.zeros(len(MASK))
    for i, v in peaks.items():
        x[i] = v
    return x


def test_best_span_picks_highest_start_end_pair_in_context():
    cand = best_span(_logits({5: 5.0, 1: 9.0}), _logits({6: 5.0, 2: 9.0}), MASK)
    assert (cand.start_token, cand.end_token) == (5, 6)  # question tokens are ignored
    assert cand.prob > cand.null_prob


def test_best_span_reports_no_answer_probability_from_cls():
    cand = best_span(_logits({0: 8.0, 5: 1.0}), _logits({0: 8.0, 6: 1.0}), MASK)
    assert cand.null_prob > 0.9
    assert cand.prob < cand.null_prob


def test_best_span_respects_order_and_max_length():
    cand = best_span(_logits({7: 5.0, 4: 1.0}), _logits({5: 5.0, 7: 1.0}), MASK, max_answer_len=2)
    assert cand.start_token <= cand.end_token
    assert cand.end_token - cand.start_token + 1 <= 2


class _DistilBertLike:
    def forward(self, input_ids=None, attention_mask=None, **kwargs): ...


class _BertLike:
    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, **kwargs): ...


def test_select_model_inputs_drops_token_type_ids_for_distilbert():
    enc = {"input_ids": 1, "attention_mask": 2, "token_type_ids": 3, "offset_mapping": 4}
    assert set(select_model_inputs(enc, _DistilBertLike())) == {"input_ids", "attention_mask"}
    assert set(select_model_inputs(enc, _BertLike())) == {
        "input_ids",
        "attention_mask",
        "token_type_ids",
    }


@pytest.mark.slow
def test_roberta_answers_and_maps_timestamp():
    sents = [
        Sentence("Today we talk about sorting algorithms.", 0.0, 4.0, 0),
        Sentence("Merge sort runs in n log n time in the worst case.", 4.0, 9.0, 1),
        Sentence("Quick sort is usually faster in practice.", 9.0, 12.0, 2),
    ]
    chunk = Chunk.from_sentences(sents)
    ans = answer("What is the worst case running time of merge sort?", [chunk])
    assert ans.is_answerable
    assert "n log n" in ans.text
    assert ans.start == 4.0
    unanswerable = answer("Who invented the telephone?", [chunk])
    assert unanswerable.text == NOT_COVERED
