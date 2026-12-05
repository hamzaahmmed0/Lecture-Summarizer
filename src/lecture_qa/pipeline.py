"""End-to-end pipeline wiring the stages together according to a Config.

ingest -> preprocess -> segment -+-> summarize -> key points
                                 +-> chunk -> retrieve -> qa -> answer
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from lecture_qa import ingest, preprocess, punctuate, qa
from lecture_qa.chunk import make_chunks
from lecture_qa.config import Config
from lecture_qa.retrieve import retrieve
from lecture_qa.segment import split
from lecture_qa.summarize import default_k, summarize
from lecture_qa.types import Answer, Chunk, RawSegment, Sentence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Lecture:
    """A processed lecture, ready for summarization and questions."""

    sentences: list[Sentence]
    chunks: list[Chunk]
    video_id: str | None = None  # set for YouTube input, used for timestamp links

    @property
    def has_timestamps(self) -> bool:
        return any(s.end > 0 for s in self.sentences)


@dataclass(frozen=True)
class QAResult:
    answer: Answer
    retrieved: list[tuple[Chunk, float]]  # for the debug panel and error analysis


def restore_punctuation_if_needed(segments: list[RawSegment], cfg: Config) -> list[RawSegment]:
    """Apply the punctuation model according to cfg.punctuation.mode."""
    p = cfg.punctuation
    if p.mode not in {"auto", "always", "never"}:
        raise ValueError(f"punctuation.mode must be auto, always or never, not {p.mode!r}")
    density = punctuate.punctuation_density(segments)
    run = p.mode == "always" or (p.mode == "auto" and density < p.min_density)
    logger.info("Punctuation density %.3f -> restore=%s", density, run)
    if not run:
        return segments
    return punctuate.restore(segments, punctuate.model_predictor(p.model, p.window, p.overlap))


def build_lecture(segments: list[RawSegment], cfg: Config, video_id: str | None = None) -> Lecture:
    """preprocess (clean + punctuation) -> segment -> chunk."""
    cleaned = restore_punctuation_if_needed(preprocess.clean(segments), cfg)
    sentences = split(cleaned, method=cfg.segmenter.name)
    chunks = make_chunks(sentences, cfg.chunking.size_words, cfg.chunking.stride_words)
    logger.info(
        "Lecture: %d segments -> %d sentences -> %d chunks",
        len(segments),
        len(sentences),
        len(chunks),
    )
    return Lecture(sentences, chunks, video_id)


def load_lecture(source: str, cfg: Config) -> Lecture:
    """ingest + build_lecture for a URL, file path or raw text."""
    return build_lecture(ingest.load(source), cfg, ingest.extract_video_id(source))


def key_points(lecture: Lecture, cfg: Config, k: int | None = None) -> list[Sentence]:
    """Extractive summary; k defaults to a value scaled by lecture length."""
    s = cfg.summarizer
    if k is None:
        k = default_k(len(lecture.sentences), s.ratio, s.min_k, s.max_k)
    return summarize(lecture.sentences, k, method=s.name, **s.params)


def ask(question: str, lecture: Lecture, cfg: Config) -> QAResult:
    """retrieve -> qa."""
    retrieved = retrieve(question, lecture.chunks, cfg.retriever.top_k, cfg.retriever.name)
    q = cfg.qa
    ans = qa.answer(
        question,
        [chunk for chunk, _ in retrieved],
        model_name=q.model,
        max_seq_len=q.max_seq_len,
        doc_stride=q.doc_stride,
        max_answer_len=q.max_answer_len,
        null_score_diff_threshold=q.null_score_diff_threshold,
    )
    return QAResult(ans, retrieved)


def format_time(seconds: float) -> str:
    """75.3 -> '1:15', 3725 -> '1:02:05'."""
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def timestamp_url(video_id: str | None, seconds: float) -> str | None:
    """Link that opens the YouTube video at `seconds`."""
    return f"https://youtu.be/{video_id}?t={int(seconds)}" if video_id else None
