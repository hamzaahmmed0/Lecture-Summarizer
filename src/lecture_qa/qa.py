"""Extractive QA: find the best answer span in the retrieved chunks, or say "not covered".

Works with any SQuAD 2.0-style model (AutoModelForQuestionAnswering), e.g.
deepset/roberta-base-squad2 or our fine-tuned DistilBERT; only the model name changes.

How the decision works, per window of max_seq_len tokens:
  * the model gives a start logit and an end logit for every token;
  * softmax over (context tokens + the [CLS]/<s> token at index 0) turns them into
    probabilities;
  * P(no answer) = P(start=CLS) * P(end=CLS);  P(span i..j) = P(start=i) * P(end=j).
We take the most probable span across all windows of all retrieved chunks, and answer
only if  log(P(span) / P(no answer)) > null_score_diff_threshold  in its own window.
That log-ratio equals (start+end logit of the span) - (start+end logit of CLS), the
standard SQuAD 2.0 decision; threshold 0.0 means "trust the model's own choice", a
negative threshold makes it answer more often. Calibrated on the lecture dev set.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from lecture_qa.types import Answer, Chunk

logger = logging.getLogger(__name__)

NOT_COVERED = "This doesn't seem to be covered in the lecture."


@dataclass(frozen=True)
class SpanCandidate:
    start_token: int
    end_token: int
    prob: float  # P(start) * P(end)
    null_prob: float  # P(no answer) in the same window


@lru_cache(maxsize=2)
def load_model(name: str) -> tuple[AutoTokenizer, AutoModelForQuestionAnswering]:
    """Load tokenizer + model once per process (name can be a Hub id or a local path)."""
    logger.info("Loading QA model %s", name)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForQuestionAnswering.from_pretrained(name).eval()
    return tokenizer, model


QA_INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")


def select_model_inputs(enc: Mapping, model: object) -> dict:
    """The tokenizer outputs that this model's forward() actually takes.

    Needed because the distilbert-base-uncased tokenizer still emits `token_type_ids`
    (inherited from BERT), but DistilBERT has no segment embeddings: its forward() has no
    such argument and would silently swallow it via **kwargs. RoBERTa takes neither.
    """
    params = inspect.signature(model.forward).parameters
    return {k: enc[k] for k in QA_INPUT_NAMES if k in enc and k in params}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def best_span(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    context_mask: np.ndarray,
    max_answer_len: int = 30,
    n_best: int = 20,
) -> SpanCandidate | None:
    """Most probable span inside the context for one window.

    `context_mask[t]` is True for context tokens. Index 0 must be the CLS token, which
    represents "no answer". Returns None if the window has no context tokens.
    """
    allowed = context_mask.copy()
    allowed[0] = True  # keep CLS in the softmax so it competes with real spans
    p_start = _softmax(np.where(allowed, start_logits, -np.inf))
    p_end = _softmax(np.where(allowed, end_logits, -np.inf))
    null_prob = float(p_start[0] * p_end[0])

    ctx = np.flatnonzero(context_mask)
    if ctx.size == 0:
        return None
    top_starts = ctx[np.argsort(-p_start[ctx])[:n_best]]
    top_ends = ctx[np.argsort(-p_end[ctx])[:n_best]]
    best: SpanCandidate | None = None
    for i in top_starts:
        for j in top_ends:
            if j < i or j - i + 1 > max_answer_len:
                continue
            prob = float(p_start[i] * p_end[j])
            if best is None or prob > best.prob:
                best = SpanCandidate(int(i), int(j), prob, null_prob)
    return best


def answer(
    question: str,
    chunks: list[Chunk],
    model_name: str = "deepset/roberta-base-squad2",
    max_seq_len: int = 384,
    doc_stride: int = 128,
    max_answer_len: int = 30,
    null_score_diff_threshold: float = 0.0,
) -> Answer:
    """Stage interface: best answer span over the given chunks, with its timestamp."""
    if not chunks:
        return Answer(NOT_COVERED, False, 0.0, 1.0)
    tokenizer, model = load_model(model_name)

    # Long chunks are split into overlapping windows (doc_stride tokens of overlap).
    enc = tokenizer(
        [question] * len(chunks),
        [c.text for c in chunks],
        truncation="only_second",
        max_length=max_seq_len,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    window_to_chunk = enc.pop("overflow_to_sample_mapping").tolist()
    offsets = enc.pop("offset_mapping").tolist()
    model_inputs = select_model_inputs(enc, model)
    with torch.inference_mode():
        out = model(**model_inputs)
    start_logits = out.start_logits.numpy()
    end_logits = out.end_logits.numpy()

    best: tuple[SpanCandidate, int] | None = None  # (span, window index)
    for w in range(len(window_to_chunk)):
        seq_ids = enc.sequence_ids(w)
        context_mask = np.array([sid == 1 for sid in seq_ids])
        cand = best_span(start_logits[w], end_logits[w], context_mask, max_answer_len)
        if cand and (best is None or cand.prob > best[0].prob):
            best = (cand, w)

    if best is None:
        return Answer(NOT_COVERED, False, 0.0, 1.0)
    cand, w = best
    chunk = chunks[window_to_chunk[w]]
    char_start = offsets[w][cand.start_token][0]
    char_end = offsets[w][cand.end_token][1]
    text = chunk.text[char_start:char_end].strip()
    sentence = chunk.sentence_at(char_start)
    margin = float(np.log(cand.prob / max(cand.null_prob, 1e-12))) if cand.prob > 0 else -np.inf
    answerable = margin > null_score_diff_threshold
    logger.info(
        "QA q=%r span=%r p=%.3f p_null=%.3f margin=%.2f answerable=%s",
        question,
        text,
        cand.prob,
        cand.null_prob,
        margin,
        answerable,
    )
    return Answer(
        text=text if answerable else NOT_COVERED,
        is_answerable=answerable,
        confidence=cand.prob,
        no_answer_prob=cand.null_prob,
        start=sentence.start,
        end=sentence.end,
        chunk=chunk,
        char_start=char_start,
        char_end=char_end,
        sentence=sentence,
    )
