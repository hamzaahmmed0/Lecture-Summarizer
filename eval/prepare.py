"""Help build the lecture test set.

1. Create a lecture folder from YouTube (or a .srt/.vtt file):
       python -m eval.prepare new mit6006_l1 --source "https://youtu.be/HtSuA80QTyo"
   This writes transcript.json plus empty summary.txt and qa.jsonl to fill in by hand.

2. After writing qa.jsonl, check it and fill in missing answer times:
       python -m eval.prepare check mit6006_l1
   Every answer must appear word-for-word in the transcript (ignoring case/punctuation);
   answer_start_time is filled in automatically when the answer occurs exactly once.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace

from eval.lecture_set import (
    LECTURES_DIR,
    find_answer_times,
    load_lecture_dir,
    save_qa,
    save_transcript,
)
from lecture_qa import ingest

logger = logging.getLogger("eval.prepare")


def cmd_new(lecture_id: str, source: str) -> None:
    folder = LECTURES_DIR / lecture_id
    if (folder / "transcript.json").exists():
        raise SystemExit(f"{folder} already has a transcript; delete it first to re-fetch.")
    folder.mkdir(parents=True, exist_ok=True)
    segments = ingest.load(source)
    save_transcript(folder / "transcript.json", segments, ingest.extract_video_id(source))
    (folder / "summary.txt").write_text(
        "# Reference key points, one per line (lines starting with # are ignored).\n",
        encoding="utf-8",
    )
    (folder / "qa.jsonl").touch()
    logger.info(
        "Wrote %s (%d segments). Now fill in summary.txt and qa.jsonl.", folder, len(segments)
    )


def cmd_check(lecture_id: str) -> None:
    """Validate qa.jsonl against the transcript and fill unambiguous answer times."""
    folder = LECTURES_DIR / lecture_id
    lecture = load_lecture_dir(folder)
    problems, updated = 0, []
    for item in lecture.qa:
        if not item.answerable:
            updated.append(item)
            continue
        times = sorted({t for a in item.answers for t in find_answer_times(lecture.segments, a)})
        if not times:
            logger.error("NOT IN TRANSCRIPT: %r answers=%s", item.question, item.answers)
            problems += 1
        elif item.answer_start_time is None and len(times) == 1:
            item = replace(item, answer_start_time=times[0])
            logger.info("filled time %.1fs for %r", times[0], item.question)
        elif item.answer_start_time is None:
            logger.warning(
                "AMBIGUOUS (said at %s s): set answer_start_time for %r", times, item.question
            )
            problems += 1
        updated.append(item)
    save_qa(folder / "qa.jsonl", updated)
    n_unans = sum(not q.answerable for q in updated)
    logger.info(
        "%d questions (%d unanswerable), %d key points, %d problem(s).",
        len(updated),
        n_unans,
        len(lecture.summary),
        problems,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the lecture test set.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_new = sub.add_parser("new", help="create a lecture folder from YouTube or a file")
    p_new.add_argument("id")
    p_new.add_argument("--source", required=True, help="YouTube URL or .srt/.vtt path")
    p_check = sub.add_parser("check", help="validate qa.jsonl and fill answer times")
    p_check.add_argument("id")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.cmd == "new":
        cmd_new(args.id, args.source)
    else:
        cmd_check(args.id)


if __name__ == "__main__":
    main()
