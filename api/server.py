"""FastAPI backend for the React app: wraps lecture_qa.pipeline behind a small JSON API.

Dev:   uvicorn api.server:app --reload          (port 8000; the Vite dev server proxies /api)
Prod:  npm run build in web/, then the same command serves web/dist/ and /api on one port.

The API contract (fields, status codes) is fixed in CLAUDE.md, "UI" section. The pipeline is
reached only through `get_pipeline()`, so tests can swap in a fake one without models.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from lecture_qa import ingest
from lecture_qa.config import Config, load_config
from lecture_qa.pipeline import Lecture, QAResult, ask, build_lecture, key_points, timestamp_url

logger = logging.getLogger("api")

MAX_LECTURES = 20  # judgment call: processed lectures kept in memory, oldest dropped first
MAX_UPLOAD_BYTES = 5_000_000  # a 3-hour .srt is well under 1 MB
UPLOAD_SUFFIXES = {".srt", ".vtt", ".txt"}
WEB_DIST = Path(__file__).resolve().parents[1] / "web" / "dist"


# --- The pipeline, behind one small class (tests replace it) ---------------------------


class Pipeline:
    """The real pipeline: ingest, build the lecture, key points, questions."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    @property
    def qa_model(self) -> str:
        return self.cfg.qa.model

    def warm_up(self) -> None:
        """Load the reader once at startup instead of on the first question."""
        from lecture_qa.qa import load_model

        load_model(self.cfg.qa.model)

    def load(self, source: str, url: str, text: str, upload: Path | None) -> Lecture:
        if source == "youtube":
            if not url.strip():
                raise ingest.IngestError("Please enter a YouTube link.")
            segments = ingest.load_youtube(url.strip())
            video_id = ingest.extract_video_id(url.strip())
        elif source == "text":
            segments, video_id = ingest.load_text(text), None
        else:
            segments, video_id = ingest.load_file(upload), None
        return build_lecture(segments, self.cfg, video_id)

    def key_points(self, lecture: Lecture):
        return key_points(lecture, self.cfg)

    def ask(self, question: str, lecture: Lecture) -> QAResult:
        return ask(question, lecture, self.cfg)


_pipeline: Pipeline | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline(load_config())
    return _pipeline


PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


# --- In-memory lecture store -----------------------------------------------------------


class LectureStore:
    """lecture_id -> Lecture, at most `limit` entries; the oldest is dropped first."""

    def __init__(self, limit: int = MAX_LECTURES) -> None:
        self.limit = limit
        self._items: OrderedDict[str, Lecture] = OrderedDict()
        self._lock = threading.Lock()  # FastAPI runs these endpoints in a thread pool

    def add(self, lecture: Lecture) -> str:
        lecture_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._items[lecture_id] = lecture
            while len(self._items) > self.limit:
                self._items.popitem(last=False)
        return lecture_id

    def get(self, lecture_id: str) -> Lecture | None:
        with self._lock:
            return self._items.get(lecture_id)


store = LectureStore()


# --- App -------------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    pipeline = app.dependency_overrides.get(get_pipeline, get_pipeline)()
    if hasattr(pipeline, "warm_up"):
        pipeline.warm_up()
    yield


app = FastAPI(title="Lecture Summarizer with Q&A", lifespan=lifespan)


def _url(lecture: Lecture, seconds: float) -> str | None:
    return timestamp_url(lecture.video_id, seconds) if lecture.has_timestamps else None


@app.get("/api/health")
def health(pipeline: PipelineDep) -> dict:
    return {"status": "ok", "qa_model": pipeline.qa_model}


@app.post("/api/lecture")
def create_lecture(
    source: Annotated[str, Form()],
    pipeline: PipelineDep,
    url: Annotated[str, Form()] = "",
    text: Annotated[str, Form()] = "",
    file: Annotated[UploadFile | None, File()] = None,
) -> dict:
    """Process a lecture (YouTube link, pasted text or caption file) and return key points."""
    if source not in {"youtube", "text", "file"}:
        raise HTTPException(400, "source must be 'youtube', 'text' or 'file'.")
    tmp_path: Path | None = None
    try:
        if source == "file":
            tmp_path = _save_upload(file)
        lecture = pipeline.load(source, url, text, tmp_path)
    except ingest.IngestError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    if not lecture.sentences:
        raise HTTPException(400, "No sentences were found in this transcript after cleaning.")

    lecture_id = store.add(lecture)
    points = pipeline.key_points(lecture)
    logger.info(
        "Lecture %s: %d sentences, %d key points", lecture_id, len(lecture.sentences), len(points)
    )
    return {
        "lecture_id": lecture_id,
        "video_id": lecture.video_id,
        "has_timestamps": lecture.has_timestamps,
        "n_sentences": len(lecture.sentences),
        "n_chunks": len(lecture.chunks),
        "key_points": [
            {"text": s.text, "start": s.start, "end": s.end, "url": _url(lecture, s.start)}
            for s in points
        ],
    }


def _save_upload(file: UploadFile | None) -> Path:
    """Write the uploaded caption file to a temp file (ingest.load_file reads by path)."""
    if file is None or not file.filename:
        raise ingest.IngestError("Please choose a .srt, .vtt or .txt file.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        raise ingest.IngestError("Only .srt, .vtt and .txt files are supported.")
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise ingest.IngestError("The file is too large (limit 5 MB).")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
    return Path(tmp.name)


class AskRequest(BaseModel):
    lecture_id: str
    question: str


@app.post("/api/ask")
def ask_question(req: AskRequest, pipeline: PipelineDep) -> dict:
    """Answer a question about a processed lecture, with timestamp, context and debug info."""
    lecture = store.get(req.lecture_id)
    if lecture is None:
        raise HTTPException(404, "Unknown lecture. Please process the lecture again.")
    if not req.question.strip():
        raise HTTPException(400, "Please type a question.")
    result = pipeline.ask(req.question.strip(), lecture)
    ans = result.answer
    context = None
    if ans.is_answerable and ans.chunk is not None:
        c = ans.chunk.text
        context = {
            "before": c[: ans.char_start],
            "answer": c[ans.char_start : ans.char_end],
            "after": c[ans.char_end :],
        }
    return {
        "answerable": ans.is_answerable,
        "text": ans.text,
        "confidence": ans.confidence,
        "no_answer_prob": ans.no_answer_prob,
        "start": ans.start,
        "end": ans.end,
        "url": _url(lecture, ans.start) if ans.is_answerable else None,
        "context": context,
        "retrieved": [
            {"rank": i, "score": score, "start": ch.start, "end": ch.end, "text": ch.text}
            for i, (ch, score) in enumerate(result.retrieved, 1)
        ],
    }


# Production: serve the built React app from the same process and port.
if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
