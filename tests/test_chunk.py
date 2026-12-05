from lecture_qa.chunk import make_chunks
from lecture_qa.types import Sentence


def _sents(n: int, words: int = 10) -> list[Sentence]:
    return [Sentence(" ".join([f"w{i}"] * words), float(i), float(i + 1), i) for i in range(n)]


def test_chunks_cover_everything_with_overlap():
    sents = _sents(20)  # 200 words
    chunks = make_chunks(sents, size=50, stride=25)
    covered = {s.idx for c in chunks for s in c.sentences}
    assert covered == set(range(20))
    assert all(len(c.sentences) == 5 for c in chunks[:-1])
    # ~50% overlap: consecutive chunks share sentences
    assert set(chunks[0].sentences) & set(chunks[1].sentences)
    assert chunks[1].sentences[0].idx == 3  # advanced by >= 25 words (3 sentences)


def test_chunk_times_come_from_sentences():
    chunk = make_chunks(_sents(4), size=1000, stride=500)[0]
    assert (chunk.start, chunk.end) == (0.0, 4.0)


def test_long_sentence_still_progresses():
    sents = [Sentence("x " * 500, 0.0, 1.0, 0), Sentence("short one", 1.0, 2.0, 1)]
    chunks = make_chunks(sents, size=300, stride=150)
    assert [len(c.sentences) for c in chunks] == [1, 1]


def test_empty():
    assert make_chunks([]) == []
