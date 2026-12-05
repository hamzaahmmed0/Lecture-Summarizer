"""Chunking: group consecutive sentences into overlapping ~size-word passages for QA."""

from __future__ import annotations

from lecture_qa.types import Chunk, Sentence


def _n_words(sentence: Sentence) -> int:
    return len(sentence.text.split())


def make_chunks(sentences: list[Sentence], size: int = 300, stride: int = 150) -> list[Chunk]:
    """Sentence-aligned sliding window.

    Each chunk takes whole sentences until it reaches `size` words; the next chunk starts
    at the first sentence at least `stride` words after the current start. With
    stride = size / 2 neighbouring chunks overlap by about 50%.
    """
    if stride <= 0 or size <= 0:
        raise ValueError("size and stride must be positive")
    lengths = [_n_words(s) for s in sentences]
    chunks: list[Chunk] = []
    start = 0
    while start < len(sentences):
        end, words = start, 0
        while end < len(sentences) and (words < size or end == start):
            words += lengths[end]
            end += 1
        chunks.append(Chunk.from_sentences(sentences[start:end]))
        if end == len(sentences):
            break
        # Advance by ~stride words, but always by at least one sentence.
        nxt, skipped = start, 0
        while nxt < end - 1 and skipped < stride:
            skipped += lengths[nxt]
            nxt += 1
        start = max(nxt, start + 1)
    return chunks
