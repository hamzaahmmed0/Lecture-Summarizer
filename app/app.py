"""Gradio demo: key points + timestamped Q&A over a lecture.

Run:  python app/app.py   (then open http://127.0.0.1:7860)
"""

from __future__ import annotations

import logging
import os
import re

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage telemetry

import gradio as gr  # noqa: E402

from lecture_qa import ingest  # noqa: E402
from lecture_qa.config import load_config  # noqa: E402
from lecture_qa.pipeline import (  # noqa: E402
    Lecture,
    QAResult,
    ask,
    build_lecture,
    format_time,
    key_points,
    timestamp_url,
)
from lecture_qa.qa import load_model  # noqa: E402
from lecture_qa.types import Answer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

CFG = load_config()
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>#|])")


def _md(text: str) -> str:
    """Escape transcript text so it is shown literally inside Markdown."""
    return _MD_SPECIAL.sub(r"\\\1", text)


def _stamp(lecture: Lecture, seconds: float) -> str:
    """Clickable timestamp for YouTube input, plain time for subtitle files, nothing otherwise."""
    if not lecture.has_timestamps:
        return ""
    label = format_time(seconds)
    url = timestamp_url(lecture.video_id, seconds)
    return f"[▶ {label}]({url}) " if url else f"`{label}` "


# --- Callbacks -------------------------------------------------------------------------


def process(source_tab: str, url: str, pasted: str, upload: str | None):
    """Ingest the chosen input, build the lecture, and render key points."""
    try:
        if source_tab == "youtube":
            if not url.strip():
                raise ingest.IngestError("Please enter a YouTube link.")
            segments = ingest.load_youtube(url)
            video_id = ingest.extract_video_id(url)
        elif source_tab == "paste":
            segments, video_id = ingest.load_text(pasted), None
        else:
            if not upload:
                raise ingest.IngestError("Please upload a .srt, .vtt or .txt file.")
            segments, video_id = ingest.load_file(upload), None
        lecture = build_lecture(segments, CFG, video_id)
        if not lecture.sentences:
            raise ingest.IngestError("No sentences found after cleaning the transcript.")
    except ingest.IngestError as exc:
        return None, f"⚠️ {exc}", ""

    points = key_points(lecture, CFG)
    lines = [f"- {_stamp(lecture, s.start)}{_md(s.text)}" for s in points]
    status = (
        f"✅ Processed {len(lecture.sentences)} sentences into {len(lecture.chunks)} "
        + ("passage." if len(lecture.chunks) == 1 else "passages.")
        + ("" if lecture.has_timestamps else " (No timing info in this input: timestamps hidden.)")
    )
    return lecture, status, "\n".join(lines)


def answer_question(question: str, lecture: Lecture | None):
    """Retrieve + answer; also render context and the debug table."""
    if lecture is None:
        return "⚠️ Process a lecture first.", "", ""
    if not question.strip():
        return "⚠️ Type a question.", "", ""
    result = ask(question, lecture, CFG)
    ans = result.answer

    if ans.is_answerable:
        answer_md = (
            f"### {_md(ans.text)}\n\n"
            f"{_stamp(lecture, ans.start)}confidence **{ans.confidence:.0%}**"
        )
    else:
        answer_md = f"### {ans.text}"

    context_md = ""
    if ans.chunk is not None and ans.is_answerable:
        c = ans.chunk.text
        context_md = (
            _md(c[: ans.char_start])
            + "**"
            + _md(c[ans.char_start : ans.char_end])
            + "**"
            + _md(c[ans.char_end :])
        )

    return answer_md, context_md, _debug_table(result, ans, lecture.has_timestamps)


def _debug_table(result: QAResult, ans: Answer, timed: bool) -> str:
    """Markdown table of retrieved passages + what the reader decided (for the live demo)."""
    rows = ["| rank | BM25 score | time | passage |", "|---|---|---|---|"]
    for rank, (c, score) in enumerate(result.retrieved, 1):
        when = f"{format_time(c.start)}–{format_time(c.end)}" if timed else "–"
        rows.append(f"| {rank} | {score:.2f} | {when} | {_md(c.text[:250])}… |")
    span = ans.chunk.text[ans.char_start : ans.char_end] if ans.chunk else "-"
    decision = "answered" if ans.is_answerable else "not covered"
    rows.append(
        f"\n**Reader:** best span `{span}`, P(span) = {ans.confidence:.3f}, "
        f"P(no answer) = {ans.no_answer_prob:.3f} → {decision}"
    )
    return "\n".join(rows)


# --- Layout ----------------------------------------------------------------------------


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Lecture Summarizer with Q&A", analytics_enabled=False) as demo:
        gr.Markdown(
            "# 🎓 Lecture Summarizer with Q&A\n"
            "Extractive key points (TextRank) and answers (BM25 + RoBERTa-SQuAD2), "
            "each linked back to the moment in the lecture."
        )
        lecture_state = gr.State(None)
        source_tab = gr.State("youtube")

        with gr.Tabs():
            with gr.Tab("YouTube link") as t_yt:
                url = gr.Textbox(
                    label="YouTube URL", placeholder="https://www.youtube.com/watch?v=..."
                )
            with gr.Tab("Paste transcript") as t_paste:
                pasted = gr.Textbox(label="Transcript text", lines=10)
            with gr.Tab("Upload file") as t_up:
                upload = gr.File(
                    label=".srt / .vtt / .txt", file_types=[".srt", ".vtt", ".txt"], type="filepath"
                )
        t_yt.select(lambda: "youtube", outputs=source_tab)
        t_paste.select(lambda: "paste", outputs=source_tab)
        t_up.select(lambda: "upload", outputs=source_tab)

        process_btn = gr.Button("Process lecture", variant="primary")
        status = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("Key points"):
                points_md = gr.Markdown()
            with gr.Tab("Ask a question"):
                question = gr.Textbox(label="Question", placeholder="What is a peak?")
                ask_btn = gr.Button("Ask", variant="primary")
                answer_md = gr.Markdown()
                with gr.Accordion("Context (source passage)", open=False):
                    context_md = gr.Markdown()
                with gr.Accordion("Debug: retrieved passages and scores", open=False):
                    debug = gr.Markdown()

        process_btn.click(
            process, [source_tab, url, pasted, upload], [lecture_state, status, points_md]
        )
        for trigger in (ask_btn.click, question.submit):
            trigger(answer_question, [question, lecture_state], [answer_md, context_md, debug])
    return demo


if __name__ == "__main__":
    load_model(CFG.qa.model)  # load once at startup, not on the first question
    build_ui().launch()
