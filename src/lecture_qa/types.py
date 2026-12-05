"""Core data model. Timestamps travel with the text through every stage.

Plain-text input with no timing info uses start = end = 0.0; the UI hides timestamps then.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Separator used to join sentences into chunk text. Chunk.sentence_at relies on it,
# so always build chunks through Chunk.from_sentences.
SENTENCE_SEP = " "


@dataclass(frozen=True)
class RawSegment:
    """One caption/transcript segment as it comes from the source."""

    text: str
    start: float  # seconds
    end: float  # seconds


@dataclass(frozen=True)
class Sentence:
    text: str
    start: float  # seconds
    end: float  # seconds
    idx: int  # position in lecture


@dataclass(frozen=True)
class Chunk:
    text: str
    sentences: list[Sentence]  # for mapping answer char offsets back to time
    start: float
    end: float

    @classmethod
    def from_sentences(cls, sentences: list[Sentence]) -> Chunk:
        """Build a chunk whose text is the sentences joined by SENTENCE_SEP."""
        if not sentences:
            raise ValueError("A chunk needs at least one sentence")
        text = SENTENCE_SEP.join(s.text for s in sentences)
        return cls(text, list(sentences), sentences[0].start, sentences[-1].end)

    def sentence_at(self, char_offset: int) -> Sentence:
        """Return the sentence that contains character `char_offset` of self.text."""
        pos = 0
        for sent in self.sentences:
            end = pos + len(sent.text)
            if char_offset < end:
                return sent
            pos = end + len(SENTENCE_SEP)
        return self.sentences[-1]


@dataclass(frozen=True)
class Answer:
    """Result of extractive QA over retrieved chunks."""

    text: str  # the answer span, or the "not covered" message
    is_answerable: bool
    confidence: float  # probability of the chosen span, in [0, 1]
    no_answer_prob: float  # probability the model gave to "no answer" in that window
    start: float = 0.0  # timestamp of the sentence containing the answer
    end: float = 0.0
    chunk: Chunk | None = None  # the passage the span came from (for the "context" view)
    char_start: int = -1  # span offsets inside chunk.text
    char_end: int = -1
    sentence: Sentence | None = field(default=None)
