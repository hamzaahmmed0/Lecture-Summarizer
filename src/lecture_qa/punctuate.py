"""Punctuation restoration for auto-generated captions, keeping every word's timestamp.

Auto-captions have no punctuation, so sentence splitting fails. We use the
"fullstop" token-classification models by Oliver Guhr (the models behind the
deepmultilingualpunctuation package, which no longer works with transformers 5).
The model predicts one label per word: "0" (nothing) or a mark to append after it.

Timestamp alignment: the model never adds, drops or changes words, so we keep a
word -> source segment index, predict labels for the whole lecture's word list, then
re-attach each word (with its new punctuation) to the segment it came from. Segments keep
their start/end times, and segment.py interpolates sentence times within them as usual.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from functools import lru_cache

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from lecture_qa.types import RawSegment

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "oliverguhr/fullstop-punctuation-multilingual-base"
SENTENCE_END = (".", "?", "!")
# Existing marks are removed before prediction: all trailing marks, plus inner marks that
# are not inside numbers (so 3.14 and 1,000 survive).
_TRAILING_PUNCT = re.compile(r"[.,;:!?]+$")
_EXISTING_PUNCT = re.compile(r"(?<!\d)[.,;:!?](?!\d)")
# The models' "-" label marks a dash-like pause; a comma reads better in key points.
_LABEL_TO_MARK = {"0": "", ".": ".", ",": ",", "?": "?", "-": ",", ":": ":"}

Predictor = Callable[[list[str]], list[str]]


def punctuation_density(segments: list[RawSegment]) -> float:
    """Sentence-ending marks per word. Manual captions ~0.05-0.1, auto-captions ~0."""
    words = sum(len(s.text.split()) for s in segments)
    marks = sum(s.text.count(m) for s in segments for m in SENTENCE_END)
    return marks / max(words, 1)


def needs_punctuation(segments: list[RawSegment], min_density: float = 0.02) -> bool:
    """True if the text has too few sentence-ending marks to split into sentences."""
    return punctuation_density(segments) < min_density


# --- Model -----------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load(model_name: str) -> tuple[AutoTokenizer, AutoModelForTokenClassification]:
    logger.info("Loading punctuation model %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name).eval()
    return tokenizer, model


def model_predictor(
    model_name: str = DEFAULT_MODEL, window: int = 200, overlap: int = 40
) -> Predictor:
    """Return predict(words) -> one label per word, using a sliding window of words.

    Words near a window's right edge lack right context, so for each window we only keep
    labels up to `window - overlap` words; the next window re-predicts the rest.
    """
    tokenizer, model = _load(model_name)
    id2label = model.config.id2label

    def predict(words: list[str]) -> list[str]:
        labels = ["0"] * len(words)
        step = window - overlap
        for start in range(0, len(words), step):
            batch = words[start : start + window]
            enc = tokenizer(
                batch,
                is_split_into_words=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.inference_mode():
                pred = model(**enc).logits[0].argmax(-1).tolist()
            # Label of a word = label of its LAST subtoken (the mark goes after the word).
            word_label: dict[int, str] = {}
            for tok_idx, word_idx in enumerate(enc.word_ids(0)):
                if word_idx is not None:
                    word_label[word_idx] = id2label[pred[tok_idx]]
            is_last = start + window >= len(words)
            keep = len(batch) if is_last else step
            for i in range(keep):
                labels[start + i] = word_label.get(i, "0")
            if is_last:
                break
        return labels

    return predict


# --- Restoration -----------------------------------------------------------------------


def restore(segments: list[RawSegment], predict: Predictor) -> list[RawSegment]:
    """Re-punctuate all segments; each segment keeps its own words and its timing."""
    words: list[str] = []
    owner: list[int] = []  # owner[i] = index of the segment word i came from
    for seg_idx, seg in enumerate(segments):
        for word in seg.text.split():
            word = _EXISTING_PUNCT.sub("", _TRAILING_PUNCT.sub("", word))
            if word:
                words.append(word)
                owner.append(seg_idx)
    if not words:
        return segments

    labels = predict(words)
    if len(labels) != len(words):
        raise ValueError(f"Predictor returned {len(labels)} labels for {len(words)} words")

    rebuilt: list[list[str]] = [[] for _ in segments]
    capitalize_next = True
    for word, label, seg_idx in zip(words, labels, owner, strict=True):
        if word == "i":
            word = "I"
        if capitalize_next:
            word = word[:1].upper() + word[1:]
        mark = _LABEL_TO_MARK.get(label, "")
        rebuilt[seg_idx].append(word + mark)
        capitalize_next = mark in SENTENCE_END
    if not rebuilt[owner[-1]][-1].endswith(SENTENCE_END):
        rebuilt[owner[-1]][-1] += "."  # close the final sentence

    return [
        RawSegment(" ".join(ws), seg.start, seg.end)
        for ws, seg in zip(rebuilt, segments, strict=True)
        if ws
    ]
