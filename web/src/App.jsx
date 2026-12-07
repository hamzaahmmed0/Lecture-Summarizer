import { useEffect, useRef, useState } from "react";
import { ask, health, processLecture } from "./api.js";
import { EXAMPLE_TEXT, EXAMPLE_YOUTUBE } from "./examples.js";

const TABS = [
  { id: "youtube", label: "YouTube link" },
  { id: "text", label: "Paste transcript" },
  { id: "file", label: "Upload file" },
];

/** 75.3 -> "1:15", 3725 -> "1:02:05" (same as lecture_qa.pipeline.format_time). */
function formatTime(seconds) {
  const total = Math.floor(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

/** A clickable link for YouTube input, a plain time for caption files, nothing otherwise. */
function Timestamp({ seconds, url, show }) {
  if (!show) return null;
  const label = formatTime(seconds);
  return url ? (
    <a className="stamp" href={url} target="_blank" rel="noreferrer" title="Open the video here">
      ▶ {label}
    </a>
  ) : (
    <span className="stamp plain">{label}</span>
  );
}

export default function App() {
  const [modelName, setModelName] = useState(null);
  const [lecture, setLecture] = useState(null);
  const [examples, setExamples] = useState([]);

  useEffect(() => {
    health()
      .then((h) => setModelName(h.qa_model))
      .catch(() => setModelName(""));
  }, []);

  return (
    <div className="page">
      <header>
        <h1>Lecture Summarizer with Q&amp;A</h1>
        <p className="subtitle">
          Key points and answers copied straight from the lecture, each linked to the moment it
          was said.
        </p>
      </header>

      <HowItWorks modelName={modelName} />
      {modelName === "" && (
        <div className="error">
          Can't reach the backend. Start it with <code>uvicorn api.server:app</code> and reload.
        </div>
      )}

      <InputCard
        onProcessed={(lec, qs) => {
          setLecture(lec);
          setExamples(qs);
        }}
      />

      {lecture && (
        <>
          <p className="status">
            Processed {lecture.n_sentences} sentences into {lecture.n_chunks}{" "}
            {lecture.n_chunks === 1 ? "passage" : "passages"}.
            {!lecture.has_timestamps && " This input has no timing, so timestamps are hidden."}
          </p>
          <div className="results">
            <KeyPoints lecture={lecture} />
            <AskPanel key={lecture.lecture_id} lecture={lecture} examples={examples} />
          </div>
        </>
      )}

      <footer>NLP course project · Fareesa Atif and Hafiz Hamza Ahmed</footer>
    </div>
  );
}

function HowItWorks({ modelName }) {
  return (
    <details className="card how">
      <summary>How it works (and why there is no generative AI)</summary>
      <ol>
        <li>The transcript is cleaned, split into timed sentences and, for auto-captions, re-punctuated.</li>
        <li>
          <b>Key points:</b> TextRank ranks sentences by how central they are to the lecture and
          picks 5 to 15 of them, in lecture order.
        </li>
        <li>
          <b>Questions:</b> BM25 finds the five most relevant passages; an extractive reader
          {modelName ? ` (${modelName})` : ""} picks the most likely span in them, or says the
          lecture doesn't cover the question.
        </li>
      </ol>
      <p>
        Nothing is generated: every key point and every answer is copied word for word from the
        transcript, so it can always be checked against the recording. The system can still pick
        the wrong span; the debug panel under each answer shows how it decided.
      </p>
    </details>
  );
}

function InputCard({ onProcessed }) {
  const [tab, setTab] = useState("youtube");
  const [url, setUrl] = useState("");
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const fileInput = useRef(null);

  async function run(input, questions = []) {
    setBusy(true);
    setError(null);
    try {
      onProcessed(await processLecture(input), questions);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  function submit(e) {
    e.preventDefault();
    if (tab === "youtube" && !url.trim()) return setError("Please enter a YouTube link.");
    if (tab === "text" && !text.trim()) return setError("Please paste a transcript.");
    if (tab === "file" && !file) return setError("Please choose a .srt, .vtt or .txt file.");
    run({ source: tab, url, text, file });
  }

  function tryExample(kind) {
    if (kind === "youtube") {
      setTab("youtube");
      setUrl(EXAMPLE_YOUTUBE.url);
      run({ source: "youtube", url: EXAMPLE_YOUTUBE.url }, EXAMPLE_YOUTUBE.questions);
    } else {
      setTab("text");
      setText(EXAMPLE_TEXT.text);
      run({ source: "text", text: EXAMPLE_TEXT.text }, EXAMPLE_TEXT.questions);
    }
  }

  const youtubeBlocked = error && tab === "youtube" && /blocked|captions|transcript/i.test(error);

  return (
    <form className="card" onSubmit={submit}>
      <div className="tabs" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            className={tab === t.id ? "tab active" : "tab"}
            onClick={() => {
              setTab(t.id);
              setError(null);
            }}
          >
            {t.label}
          </button>
        ))}
      </div>

      {tab === "youtube" && (
        <input
          type="url"
          placeholder="https://www.youtube.com/watch?v=..."
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          aria-label="YouTube link"
        />
      )}
      {tab === "text" && (
        <textarea
          rows={8}
          placeholder="Paste the lecture transcript here…"
          value={text}
          onChange={(e) => setText(e.target.value)}
          aria-label="Transcript"
        />
      )}
      {tab === "file" && (
        <div className="file-row">
          <input
            ref={fileInput}
            type="file"
            accept=".srt,.vtt,.txt"
            onChange={(e) => setFile(e.target.files[0] || null)}
            aria-label="Caption file"
          />
          <span className="hint">.srt and .vtt keep timestamps; .txt has none.</span>
        </div>
      )}

      <div className="actions">
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Processing…" : "Process lecture"}
        </button>
        <span className="examples">
          Try:{" "}
          <button type="button" className="link" disabled={busy} onClick={() => tryExample("youtube")}>
            {EXAMPLE_YOUTUBE.label}
          </button>{" "}
          ·{" "}
          <button type="button" className="link" disabled={busy} onClick={() => tryExample("text")}>
            {EXAMPLE_TEXT.label}
          </button>
        </span>
      </div>
      {busy && (
        <p className="hint">
          Reading the transcript and ranking sentences. A one-hour lecture takes up to a minute.
        </p>
      )}
      {error && (
        <div className="error">
          {error}
          {youtubeBlocked && (
            <div className="error-help">
              YouTube sometimes refuses transcript requests. You can copy the transcript from
              YouTube ("Show transcript") and{" "}
              <button type="button" className="link" onClick={() => setTab("text")}>
                paste it
              </button>
              , or{" "}
              <button type="button" className="link" onClick={() => setTab("file")}>
                upload a caption file
              </button>
              .
            </div>
          )}
        </div>
      )}
    </form>
  );
}

function KeyPoints({ lecture }) {
  return (
    <section className="card">
      <h2>Key points</h2>
      <ol className="points">
        {lecture.key_points.map((p, i) => (
          <li key={i}>
            <Timestamp seconds={p.start} url={p.url} show={lecture.has_timestamps} />
            <span>{p.text}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

function AskPanel({ lecture, examples }) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  async function submit(q) {
    const text = (q ?? question).trim();
    if (!text) return setError("Please type a question.");
    setQuestion(text);
    setBusy(true);
    setError(null);
    try {
      setResult({ question: text, ...(await ask(lecture.lecture_id, text)) });
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card">
      <h2>Ask a question</h2>
      <form
        className="ask-row"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <input
          type="text"
          placeholder="e.g. What is the main idea of this lecture?"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          aria-label="Question"
        />
        <button type="submit" className="primary" disabled={busy}>
          {busy ? "Thinking…" : "Ask"}
        </button>
      </form>
      {examples.length > 0 && (
        <div className="chips">
          {examples.map((q) => (
            <button key={q} type="button" className="chip" disabled={busy} onClick={() => submit(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
      {error && <div className="error">{error}</div>}
      {result && <AnswerView result={result} showTime={lecture.has_timestamps} />}
    </section>
  );
}

function AnswerView({ result, showTime }) {
  const pct = (x) => `${Math.round(x * 100)}%`;
  const margin = Math.log(result.confidence / Math.max(result.no_answer_prob, 1e-12));
  return (
    <div className="answer">
      {result.answerable ? (
        <>
          <p className="answer-text">{result.text}</p>
          <p className="answer-meta">
            <Timestamp seconds={result.start} url={result.url} show={showTime} />
            <span>confidence {pct(result.confidence)}</span>
          </p>
          {result.context && (
            <details>
              <summary>Context: where this answer comes from</summary>
              <p className="context">
                {result.context.before}
                <mark>{result.context.answer}</mark>
                {result.context.after}
              </p>
            </details>
          )}
        </>
      ) : (
        <p className="not-covered">
          This doesn't seem to be covered in the lecture.
          <span className="hint"> The reader found no span it trusted more than "no answer".</span>
        </p>
      )}

      <details className="debug">
        <summary>Debug: how did it find that?</summary>
        <p>
          <b>Reader:</b> P(best span) = {result.confidence.toFixed(3)}, P(no answer) ={" "}
          {result.no_answer_prob.toFixed(3)}, log ratio = {margin.toFixed(2)} →{" "}
          {result.answerable ? "answered" : "not covered"}.
        </p>
        <table>
          <thead>
            <tr>
              <th>rank</th>
              <th>BM25 score</th>
              {showTime && <th>time</th>}
              <th>retrieved passage</th>
            </tr>
          </thead>
          <tbody>
            {result.retrieved.map((r) => (
              <tr key={r.rank}>
                <td>{r.rank}</td>
                <td>{r.score.toFixed(2)}</td>
                {showTime && (
                  <td className="nowrap">
                    {formatTime(r.start)}–{formatTime(r.end)}
                  </td>
                )}
                <td title={r.text}>{r.text.length > 300 ? `${r.text.slice(0, 300)}…` : r.text}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
