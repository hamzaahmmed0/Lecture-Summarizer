"""API tests with a fake pipeline: no model downloads, no network.

The fake stands in for the real pipeline (ingest + models); these tests check only the API
layer: JSON fields, status codes, timestamp links, context splitting and the lecture store.
"""

import pytest
from fastapi.testclient import TestClient

from api import server
from lecture_qa import ingest
from lecture_qa.pipeline import Lecture, QAResult
from lecture_qa.types import Answer, Chunk, Sentence

S1 = Sentence("Merge sort splits the list in half.", 10.0, 14.0, 0)
S2 = Sentence("It then merges the sorted halves.", 14.0, 18.5, 1)
CHUNK = Chunk.from_sentences([S1, S2])


class FakePipeline:
    qa_model = "fake/reader"

    def __init__(self):
        self.answerable = True
        self.loaded = []

    def warm_up(self):
        pass

    def load(self, source, url, text, upload):
        self.loaded.append((source, url, text, upload.read_text() if upload else None))
        if source == "youtube" and "blocked" in url:
            raise ingest.IngestError("YouTube blocked the transcript request from this server.")
        if source == "text" and not text.strip():
            raise ingest.IngestError("The transcript is empty.")
        if source == "youtube":
            return Lecture([S1, S2], [CHUNK], "abc123")
        if source == "text":  # pasted text has no timing
            untimed = [Sentence(s.text, 0.0, 0.0, s.idx) for s in (S1, S2)]
            return Lecture(untimed, [Chunk.from_sentences(untimed)], None)
        return Lecture([S1, S2], [CHUNK], None)  # caption file: timed, but no video

    def key_points(self, lecture):
        return lecture.sentences[:1]

    def ask(self, question, lecture):
        chunk = lecture.chunks[0]
        start = chunk.text.index("Merge sort")
        ans = Answer(
            text="Merge sort" if self.answerable else "This doesn't seem to be covered.",
            is_answerable=self.answerable,
            confidence=0.8,
            no_answer_prob=0.1,
            start=lecture.sentences[0].start,
            end=lecture.sentences[0].end,
            chunk=chunk,
            char_start=start,
            char_end=start + len("Merge sort"),
            sentence=lecture.sentences[0],
        )
        return QAResult(ans, [(chunk, 3.5)])


@pytest.fixture
def fake():
    return FakePipeline()


@pytest.fixture
def client(fake):
    server.app.dependency_overrides[server.get_pipeline] = lambda: fake
    server.store = server.LectureStore()
    with TestClient(server.app) as c:
        yield c
    server.app.dependency_overrides.clear()


def _youtube(client):
    return client.post("/api/lecture", data={"source": "youtube", "url": "https://youtu.be/abc123"})


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok", "qa_model": "fake/reader"}


def test_youtube_lecture_has_timestamp_links(client):
    r = _youtube(client)
    assert r.status_code == 200
    body = r.json()
    assert body["video_id"] == "abc123" and body["has_timestamps"] is True
    assert (body["n_sentences"], body["n_chunks"]) == (2, 1)
    assert body["key_points"] == [
        {"text": S1.text, "start": 10.0, "end": 14.0, "url": "https://youtu.be/abc123?t=10"}
    ]


def test_pasted_text_hides_timestamps(client):
    body = client.post("/api/lecture", data={"source": "text", "text": "Some lecture."}).json()
    assert body["has_timestamps"] is False and body["video_id"] is None
    assert body["key_points"][0]["url"] is None


def test_upload_file_is_passed_to_pipeline(client, fake):
    files = {"file": ("lecture.srt", b"1\n00:00:01,000 --> 00:00:02,000\nHi\n", "text/plain")}
    r = client.post("/api/lecture", data={"source": "file"}, files=files)
    assert r.status_code == 200
    assert fake.loaded[-1][0] == "file" and "Hi" in fake.loaded[-1][3]
    assert r.json()["key_points"][0]["url"] is None  # timed captions but no video to link


@pytest.mark.parametrize(
    "data, files, message",
    [
        ({"source": "youtube", "url": "https://youtu.be/blocked"}, None, "blocked"),
        ({"source": "text", "text": "  "}, None, "empty"),
        ({"source": "file"}, None, "choose a .srt"),
        ({"source": "file"}, {"file": ("slides.pdf", b"x", "application/pdf")}, "Only .srt"),
        ({"source": "podcast"}, None, "source must be"),
    ],
)
def test_bad_input_gives_400_with_message(client, data, files, message):
    r = client.post("/api/lecture", data=data, files=files)
    assert r.status_code == 400
    assert message in r.json()["detail"]


def test_ask_returns_answer_context_and_debug(client):
    lecture_id = _youtube(client).json()["lecture_id"]
    r = client.post("/api/ask", json={"lecture_id": lecture_id, "question": "What splits lists?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answerable"] is True and body["text"] == "Merge sort"
    assert body["confidence"] == 0.8 and body["no_answer_prob"] == 0.1
    assert body["url"] == "https://youtu.be/abc123?t=10"
    ctx = body["context"]
    assert ctx["before"] + ctx["answer"] + ctx["after"] == CHUNK.text
    assert ctx["answer"] == "Merge sort"
    assert body["retrieved"] == [
        {"rank": 1, "score": 3.5, "start": 10.0, "end": 18.5, "text": CHUNK.text}
    ]


def test_not_covered_has_no_link_or_context(client, fake):
    fake.answerable = False
    lecture_id = _youtube(client).json()["lecture_id"]
    body = client.post("/api/ask", json={"lecture_id": lecture_id, "question": "Midterm?"}).json()
    assert body["answerable"] is False
    assert body["url"] is None and body["context"] is None
    assert len(body["retrieved"]) == 1  # the debug panel still shows what was read


def test_unknown_lecture_is_404_and_empty_question_400(client):
    assert (
        client.post("/api/ask", json={"lecture_id": "nope", "question": "Hi?"}).status_code == 404
    )
    lecture_id = _youtube(client).json()["lecture_id"]
    assert (
        client.post("/api/ask", json={"lecture_id": lecture_id, "question": " "}).status_code == 400
    )


def test_store_drops_oldest_lecture():
    store = server.LectureStore(limit=2)
    ids = [store.add(Lecture([S1], [CHUNK])) for _ in range(3)]
    assert store.get(ids[0]) is None
    assert store.get(ids[1]) is not None and store.get(ids[2]) is not None
