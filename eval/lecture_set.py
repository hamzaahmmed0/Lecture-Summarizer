"""Our hand-made lecture test set.

data/lectures/<id>/transcript.json   {"video_id": ..., "segments": [{"text", "start", "end"}]}
data/lectures/<id>/summary.txt       reference key points, one per line
data/lectures/<id>/qa.jsonl          {"question", "answers": [...], "answer_start_time"}
                                     per line; empty "answers" = unanswerable
data/lectures/splits.json            {"dev": [ids], "test": [ids]}: tune on dev, report on test
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from eval.metrics import normalize_answer
from lecture_qa.types import RawSegment

LECTURES_DIR = Path(__file__).resolve().parents[1] / "data" / "lectures"


@dataclass(frozen=True)
class QAItem:
    question: str
    answers: list[str]  # empty = unanswerable
    answer_start_time: float | None = None  # seconds; None if unanswerable or unknown

    @property
    def answerable(self) -> bool:
        return bool(self.answers)


@dataclass(frozen=True)
class LectureExample:
    id: str
    segments: list[RawSegment]
    video_id: str | None
    summary: list[str]  # reference key points
    qa: list[QAItem]


def load_transcript(path: Path) -> tuple[list[RawSegment], str | None]:
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = [RawSegment(s["text"], float(s["start"]), float(s["end"])) for s in data["segments"]]
    return segments, data.get("video_id")


def save_transcript(path: Path, segments: list[RawSegment], video_id: str | None) -> None:
    data = {
        "video_id": video_id,
        "segments": [{"text": s.text, "start": s.start, "end": s.end} for s in segments],
    }
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def load_qa(path: Path) -> list[QAItem]:
    items = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            items.append(
                QAItem(row["question"], list(row["answers"]), row.get("answer_start_time"))
            )
        except (json.JSONDecodeError, KeyError) as exc:
            raise ValueError(f"{path}:{line_no}: bad QA line ({exc})") from exc
    return items


def save_qa(path: Path, items: list[QAItem]) -> None:
    lines = [
        json.dumps(
            {
                "question": q.question,
                "answers": q.answers,
                "answer_start_time": q.answer_start_time,
            },
            ensure_ascii=False,
        )
        for q in items
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_lecture_dir(folder: Path) -> LectureExample:
    segments, video_id = load_transcript(folder / "transcript.json")
    summary_path, qa_path = folder / "summary.txt", folder / "qa.jsonl"
    summary = []
    if summary_path.exists():
        summary = [ln.strip() for ln in summary_path.read_text(encoding="utf-8").splitlines()]
        summary = [ln for ln in summary if ln and not ln.startswith("#")]
    qa = load_qa(qa_path) if qa_path.exists() else []
    return LectureExample(folder.name, segments, video_id, summary, qa)


def load_lecture_set(root: Path = LECTURES_DIR, split: str = "all") -> list[LectureExample]:
    """Lecture folders under `root` (those with a transcript.json), sorted by id.

    split="dev" or "test" keeps only the ids listed for it in root/splits.json, so the
    lecture used for tuning thresholds never leaks into the reported test numbers.
    """
    folders = sorted(p.parent for p in root.glob("*/transcript.json"))
    if split != "all":
        splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
        if split not in splits:
            raise ValueError(f"unknown split {split!r}; splits.json has {sorted(splits)}")
        missing = set(splits[split]) - {f.name for f in folders}
        if missing:
            raise FileNotFoundError(f"splits.json lists lectures without a folder: {missing}")
        folders = [f for f in folders if f.name in set(splits[split])]
    return [load_lecture_dir(f) for f in folders]


# --- Annotation helper -----------------------------------------------------------------


def find_answer_times(segments: list[RawSegment], answer: str) -> list[float]:
    """Times at which `answer` is said, matching normalized words across caption boundaries.

    Each match's time is interpolated by the first word's position inside its caption.
    Returns all matches so the caller can detect ambiguous answers.
    """
    words: list[tuple[str, float]] = []  # (normalized word, time)
    for seg in segments:
        raw = seg.text.split()
        for i, w in enumerate(raw):
            norm = normalize_answer(w)
            if norm:
                words.append((norm, seg.start + (seg.end - seg.start) * i / max(len(raw), 1)))
    target = normalize_answer(answer).split()
    if not target:
        return []
    n = len(target)
    return [
        round(words[i][1], 2)
        for i in range(len(words) - n + 1)
        if [w for w, _ in words[i : i + n]] == target
    ]
