"""Shared spaCy pipeline, loaded once per process."""

from __future__ import annotations

import logging
from functools import lru_cache

import spacy
from spacy.language import Language

logger = logging.getLogger(__name__)

SPACY_MODEL = "en_core_web_sm"


@lru_cache(maxsize=1)
def get_nlp() -> Language:
    """en_core_web_sm without NER (unused, and the slowest component we'd otherwise run)."""
    logger.info("Loading spaCy model %s", SPACY_MODEL)
    nlp = spacy.load(SPACY_MODEL, exclude=["ner"])
    nlp.max_length = 2_000_000  # a 3-hour lecture is well under this
    return nlp
