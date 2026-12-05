"""Command-line demo:  python -m lecture_qa <youtube-url | file | text> [-q QUESTION ...]"""

from __future__ import annotations

import argparse
import logging

from lecture_qa.config import DEFAULT_CONFIG_PATH, load_config
from lecture_qa.pipeline import ask, format_time, key_points, load_lecture

logger = logging.getLogger("lecture_qa")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a lecture and answer questions.")
    parser.add_argument("source", help="YouTube URL, path to .srt/.vtt/.txt, or raw text")
    parser.add_argument("-q", "--question", action="append", default=[], help="repeatable")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("-v", "--verbose", action="store_true", help="show retrieval logs")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    lecture = load_lecture(args.source, cfg)
    stamp = (lambda t: f"[{format_time(t)}] ") if lecture.has_timestamps else (lambda t: "")

    print(f"\n{len(lecture.sentences)} sentences, {len(lecture.chunks)} chunks\n")
    print("KEY POINTS")
    for sent in key_points(lecture, cfg):
        print(f"  - {stamp(sent.start)}{sent.text}")

    for question in args.question:
        result = ask(question, lecture, cfg)
        ans = result.answer
        print(f"\nQ: {question}")
        where = stamp(ans.start) if ans.is_answerable else ""
        print(
            f"A: {where}{ans.text}  (confidence {ans.confidence:.2f}, "
            f"no-answer {ans.no_answer_prob:.2f})"
        )


if __name__ == "__main__":
    main()
