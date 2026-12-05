import pytest

from lecture_qa.types import Chunk, Sentence


def _sents() -> list[Sentence]:
    return [
        Sentence("Gradient descent minimizes loss.", 0.0, 3.0, 0),
        Sentence("The learning rate controls the step size.", 3.0, 7.5, 1),
        Sentence("Too large a rate diverges.", 7.5, 10.0, 2),
    ]


def test_from_sentences_joins_text_and_spans_time():
    chunk = Chunk.from_sentences(_sents())
    assert chunk.text.startswith("Gradient descent minimizes loss. The learning")
    assert (chunk.start, chunk.end) == (0.0, 10.0)


def test_sentence_at_maps_char_offsets_back_to_sentences():
    chunk = Chunk.from_sentences(_sents())
    assert chunk.sentence_at(0).idx == 0
    assert chunk.sentence_at(chunk.text.index("learning rate")).idx == 1
    assert chunk.sentence_at(chunk.text.index("diverges")).idx == 2
    # The separator space between sentences belongs to the next sentence.
    boundary = len(_sents()[0].text)
    assert chunk.sentence_at(boundary).idx == 1


def test_empty_chunk_rejected():
    with pytest.raises(ValueError):
        Chunk.from_sentences([])
