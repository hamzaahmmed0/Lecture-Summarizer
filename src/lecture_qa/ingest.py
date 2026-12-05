"""Ingestion: YouTube link, subtitle file (.srt/.vtt) or plain text -> list[RawSegment]."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from lecture_qa.types import RawSegment

logger = logging.getLogger(__name__)

ENGLISH = ("en", "en-US", "en-GB", "en-CA", "en-AU")

_YT_ID = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|embed/|shorts/|live/|v/)|youtu\.be/)([\w-]{11})"
)
_TIMESTAMP = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_TAG = re.compile(r"<[^>]+>")  # <i>, <c>, <00:00:01.000> inline tags


class IngestError(RuntimeError):
    """A user-facing problem with the input (blocked request, no captions, bad file)."""


def extract_video_id(url: str) -> str | None:
    """Return the 11-character YouTube video id in `url`, or None."""
    match = _YT_ID.search(url.strip())
    return match.group(1) if match else None


def load(source: str | Path) -> list[RawSegment]:
    """Dispatch on the source: YouTube URL, path to .srt/.vtt/.txt, or raw text."""
    if isinstance(source, str) and extract_video_id(source):
        return load_youtube(source)
    # Long pasted text is never a path (and would make Path() checks fail on Windows).
    path = Path(source)
    is_subtitle_path = len(str(source)) < 260 and path.suffix.lower() in {".srt", ".vtt", ".txt"}
    if is_subtitle_path and path.is_file():
        return load_file(path)
    return load_text(str(source))


# --- YouTube ---------------------------------------------------------------------------


def load_youtube(url: str) -> list[RawSegment]:
    """Fetch English captions, preferring manually written ones over auto-generated."""
    from youtube_transcript_api import (
        CouldNotRetrieveTranscript,
        IpBlocked,
        NoTranscriptFound,
        RequestBlocked,
        TranscriptsDisabled,
        YouTubeTranscriptApi,
    )

    video_id = extract_video_id(url)
    if not video_id:
        raise IngestError(f"Not a recognizable YouTube link: {url!r}")
    try:
        transcripts = YouTubeTranscriptApi().list(video_id)
        try:
            transcript = transcripts.find_manually_created_transcript(ENGLISH)
        except NoTranscriptFound:
            transcript = transcripts.find_generated_transcript(ENGLISH)
            logger.info("No manual English captions for %s; using auto-generated", video_id)
        fetched = transcript.fetch()
    except (RequestBlocked, IpBlocked) as exc:
        raise IngestError(
            "YouTube blocked the transcript request from this server. "
            "Please paste the transcript or upload a .srt/.vtt file instead."
        ) from exc
    except (TranscriptsDisabled, NoTranscriptFound) as exc:
        raise IngestError("This video has no English captions available.") from exc
    except CouldNotRetrieveTranscript as exc:
        raise IngestError(f"Could not get the transcript: {exc.__class__.__name__}") from exc

    segments = [
        RawSegment(" ".join(s.text.split()), float(s.start), float(s.start + s.duration))
        for s in fetched
    ]
    logger.info(
        "Fetched %d segments (%s captions) for %s",
        len(segments),
        "auto" if transcript.is_generated else "manual",
        video_id,
    )
    return _clamp_overlaps(segments)


# --- Subtitle files --------------------------------------------------------------------


def load_file(path: str | Path) -> list[RawSegment]:
    """Load a .srt, .vtt or .txt file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    suffix = path.suffix.lower()
    if suffix in {".srt", ".vtt"}:
        segments = parse_subtitles(text)
        if not segments:
            raise IngestError(f"No subtitle cues found in {path.name}")
        return segments
    return load_text(text)


def _to_seconds(match: re.Match[str]) -> float:
    hours, minutes, seconds, millis = match.groups()
    return (
        int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds) + int(millis.ljust(3, "0")) / 1000
    )


def parse_subtitles(text: str) -> list[RawSegment]:
    """Parse SRT or WebVTT cues. Both use `start --> end` lines followed by text lines."""
    segments: list[RawSegment] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = block.strip().split("\n")
        time_line = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if time_line is None:  # WEBVTT header, NOTE/STYLE blocks, stray text
            continue
        left, right = lines[time_line].split("-->", 1)
        start, end = _TIMESTAMP.search(left), _TIMESTAMP.search(right)
        if not (start and end):
            continue
        cue_text = " ".join(_TAG.sub("", line) for line in lines[time_line + 1 :])
        cue_text = " ".join(cue_text.split())
        if cue_text:
            segments.append(RawSegment(cue_text, _to_seconds(start), _to_seconds(end)))
    return _clamp_overlaps(segments)


# --- Plain text ------------------------------------------------------------------------


def load_text(text: str) -> list[RawSegment]:
    """Pasted text has no timing: one segment per non-empty line, start = end = 0.0."""
    segments = [RawSegment(" ".join(line.split()), 0.0, 0.0) for line in text.splitlines()]
    segments = [s for s in segments if s.text]
    if not segments:
        raise IngestError("The transcript is empty.")
    return segments


def _clamp_overlaps(segments: list[RawSegment]) -> list[RawSegment]:
    """Captions often overlap; cap each end at the next start so time never goes backwards."""
    out = []
    for seg, nxt in zip(segments, segments[1:] + [None], strict=True):
        end = min(seg.end, nxt.start) if nxt and nxt.start >= seg.start else seg.end
        out.append(RawSegment(seg.text, seg.start, max(end, seg.start)))
    return out
