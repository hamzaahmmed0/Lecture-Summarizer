"""Typed configuration loaded from YAML (configs/default.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


@dataclass
class PunctuationConfig:
    mode: str = "auto"  # auto | always | never
    model: str = "oliverguhr/fullstop-punctuation-multilingual-base"
    min_density: float = 0.02
    window: int = 200
    overlap: int = 40


@dataclass
class SegmenterConfig:
    name: str = "spacy"


@dataclass
class SummarizerConfig:
    name: str = "textrank"
    ratio: float = 0.05
    min_k: int = 5
    max_k: int = 15
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkingConfig:
    size_words: int = 300
    stride_words: int = 150


@dataclass
class RetrieverConfig:
    name: str = "bm25"
    top_k: int = 5


@dataclass
class QAConfig:
    model: str = "deepset/roberta-base-squad2"
    max_seq_len: int = 384
    doc_stride: int = 128
    max_answer_len: int = 30
    null_score_diff_threshold: float = 0.0


@dataclass
class Config:
    punctuation: PunctuationConfig = field(default_factory=PunctuationConfig)
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    summarizer: SummarizerConfig = field(default_factory=SummarizerConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    qa: QAConfig = field(default_factory=QAConfig)


_SECTIONS = {
    "punctuation": PunctuationConfig,
    "segmenter": SegmenterConfig,
    "summarizer": SummarizerConfig,
    "chunking": ChunkingConfig,
    "retriever": RetrieverConfig,
    "qa": QAConfig,
}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load a YAML config. Unknown sections or keys raise an error (catches typos)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    return Config(**{name: cls(**(raw.get(name) or {})) for name, cls in _SECTIONS.items()})
