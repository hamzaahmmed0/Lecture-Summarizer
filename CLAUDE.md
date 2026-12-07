# CLAUDE.md — Lecture Summarizer with Q&A

## Project context

University NLP course project (Fareesa Atif, Hafiz Hamza Ahmed). The system takes a lecture
(YouTube link, pasted transcript, or `.srt`/`.vtt` file) and returns:

1. **Key points**: an extractive summary of the lecture
2. **Answers to user questions**: extractive answer spans, each with a timestamp linking back to the moment in the lecture

The progress report (`NLP_Project_Progress_Report.docx`) is the source of truth for scope.
Deliverables: a working demo, evaluation results, a final report and a presentation.

### Hard constraints
- **No generative LLMs.** No OpenAI/Anthropic/Gemini APIs and no seq2seq or decoder models
  for summarization or answering. The project is about extractive NLP. This is a scope
  decision, not a preference.
- Everything must run on a laptop CPU for inference. Fine-tuning is the only GPU step
  and runs on Hamza's desktop GPU (RTX 5060 Ti 16 GB) or, as a fallback, Colab/Kaggle.
- The students have to present and defend every design choice, so favor
  clear, explainable code over clever code.

## Architecture

```
ingest ──► preprocess ──► segment ──┬──► summarize ──► key points (+ timestamps)
                                    └──► chunk ──► retrieve ──► qa ──► answer (+ timestamp)
```

Every stage is a plain function behind a stable interface, so we can swap implementations
(e.g. TextRank → LexRank, pretrained QA → our fine-tuned DistilBERT) and compare them on the
same test set without touching the rest of the pipeline.

### Core data model (do not break this)
Timestamps must survive every stage. Never pass bare strings between stages.

```python
@dataclass(frozen=True)
class Sentence:
    text: str
    start: float          # seconds
    end: float            # seconds
    idx: int              # position in lecture

@dataclass(frozen=True)
class Chunk:
    text: str
    sentences: list[Sentence]   # for mapping answer char offsets back to time
    start: float
    end: float
```

Plain-text input with no timing info gets `start = end = 0.0`. The UI then hides
the timestamps instead of showing fake ones.

### Stage interfaces
| Stage | Signature | Baseline | Variants to compare |
|---|---|---|---|
| ingest | `load(source) -> list[RawSegment]` | youtube-transcript-api, srt/vtt parser, plain text | n/a |
| preprocess | `clean(segments) -> list[RawSegment]` | filler removal, punctuation restoration | n/a |
| segment | `split(segments) -> list[Sentence]` | spaCy `en_core_web_sm` | NLTK punkt |
| summarize | `summarize(sentences, k) -> list[Sentence]` | TextRank | TF-IDF centroid, LexRank |
| chunk | `make_chunks(sentences, size, stride) -> list[Chunk]` | ~300 words, 50% overlap | n/a |
| retrieve | `retrieve(question, chunks, top_k) -> list[tuple[Chunk, float]]` | BM25 (`rank_bm25`) | TF-IDF cosine |
| qa | `answer(question, chunks) -> Answer` | `deepset/roberta-base-squad2` | our fine-tuned DistilBERT |

Register implementations by name (simple dict registry) and select them from `configs/default.yaml`,
e.g. `summarizer: textrank`, `retriever: bm25`, `qa_model: deepset/roberta-base-squad2`.

## Implementation notes

**Ingestion**
- YouTube: `youtube-transcript-api`. Its API changed in v1.x (instance method `fetch()`),
  so check the installed version before writing code. Prefer manual captions over auto-generated ones.
- YouTube often blocks transcript requests from cloud IPs (e.g. HF Spaces). Always keep
  paste and file-upload inputs working as a fallback, and show a clear error message when blocked.

**Preprocessing**
- Remove filler and caption noise: `[Music]`, `[Applause]`, "um", "uh", repeated words.
- Restore punctuation only when the text lacks it (auto-captions). Use a punctuation-density
  heuristic to decide (`punctuation.min_density`, default 0.02).
- `deepmultilingualpunctuation` is broken under transformers 5 (`grouped_entities`), so
  `punctuate.py` runs the same oliverguhr "fullstop" models directly with
  `AutoModelForTokenClassification`; a word's label = its last subtoken's label (`word_ids()`).
  Default model: `fullstop-punctuation-multilingual-base` (beat `multilang-large` on our test
  lecture, 4× faster, and large barely fits in 8 GB RAM).
- **Timestamp alignment:** the punctuation model works on the concatenated text, which loses
  segment boundaries. Keep a word-level index (word → source segment) before restoration. The
  model preserves words, so map them back afterwards and interpolate times within each segment.
  Tested in `tests/test_punctuate.py` with a fake predictor; it is the easiest thing to get
  silently wrong.

**Summarization**
- TextRank: sentence-similarity graph (TF-IDF cosine), PageRank via `networkx`.
- Apply MMR or a similarity cutoff to avoid near-duplicate key points (lectures repeat themselves).
- Drop very short sentences (< 6 tokens) as candidates.
- Scale `k` with lecture length (e.g. `clamp(n_sentences * 0.05, 5, 15)`) and return the
  selected sentences in **chronological order**.

**Retrieval**
- Lowercase, remove stopwords and lemmatize (spaCy) for BM25 only. Keep the original text in the chunk.
- BM25 uses Lucene's IDF `log(1 + (N-n+0.5)/(n+0.5))`, not rank_bm25's classic one, which
  goes negative for terms in >50% of chunks (common with overlapping lecture chunks).
- Default `top_k = 5`. Log retrieval scores; they're useful for error analysis.

**QA**
- transformers 5.x removed `pipeline("question-answering")`, so `qa.py` implements span
  extraction directly on `AutoModelForQuestionAnswering` (`max_seq_len=384`, `doc_stride=128`).
  The pure function `best_span()` is unit-tested without a model.
- Run over the top-k chunks and take the most probable span. Answer only if
  `log(P(span) / P(no answer)) > null_score_diff_threshold` (the standard SQuAD 2.0 rule);
  otherwise return "This doesn't seem to be covered in the lecture." Calibrate the
  threshold on the lecture dev set; never hard-code a guessed number without noting it.
- Map the answer's character offsets back to the containing `Sentence` to get its timestamp.

**Fine-tuning (later milestone)**
- `distilbert-base-uncased` on SQuAD 2.0 with HF `Trainer`. Standard setup: lr 3e-5,
  2–3 epochs, batch 16, max_len 384, stride 128, fixed seed.
- Ship as `notebooks/finetune_distilbert_squad2.ipynb`, runnable both on a local NVIDIA GPU
  (Jupyter/VS Code on the desktop) and on Colab/Kaggle. Never train on a CPU-only laptop
  (days instead of ~1 h, and 8 GB RAM is not enough).
- Push the model to the HF Hub or save it under `models/`, then plug it in via config.

## Evaluation
- Summaries: ROUGE-1/2/L F1 with stemming (`rouge-score`). Report on CNN/DailyMail (sample
  of ~1,000 test articles for speed) **and** on our lecture test set.
- QA: SQuAD v2 Exact Match and F1 (`evaluate.load("squad_v2")`), on the SQuAD 2.0 dev set and
  on our lecture set. Also report **retrieval recall@k**: was the gold answer in the
  retrieved chunks? Without it we can't tell retrieval errors from reader errors.
- Lecture test set format:
  - `data/lectures/<id>/transcript.json` (segments with timestamps)
  - `data/lectures/<id>/summary.txt` (reference key points)
  - `data/lectures/<id>/qa.jsonl`, one `{"question", "answers": [...], "answer_start_time"}` per line; empty `answers` means unanswerable
- `python -m eval.run --config configs/default.yaml` writes `results/<timestamp>.json` and
  a Markdown table that can go straight into the report.
- The main story for the final report is how much performance drops from news/Wikipedia text
  to real spoken lectures, and why. Save failure cases to `results/errors/` for error analysis.

## Repo layout
```
src/lecture_qa/      ingest.py preprocess.py segment.py summarize/ retrieve/ qa.py pipeline.py types.py
app/app.py           Gradio Blocks UI (until the React app replaces it)
api/server.py        FastAPI backend for the React app (M7)
web/                 React frontend (Vite; M7)
eval/                run.py, metrics.py, dataset loaders
notebooks/           fine-tuning and exploration only; no pipeline logic lives here
configs/default.yaml
data/                gitignored except data/lectures (our hand-made test set)
models/              gitignored
results/
tests/
```

## Engineering conventions
- Python 3.11, a virtualenv, `requirements.txt` with pinned versions.
- Type hints and short docstrings on all public functions. Use `logging`, not `print`.
- Load models once (module-level cache or `functools.lru_cache`), never per request.
- `pytest` tests for each stage use tiny inline fixtures. Tests must not download models or
  hit the network; mark slow model tests with `@pytest.mark.slow`.
- Lint with `ruff`.
- Don't add heavy dependencies (torch extras, LangChain, vector DBs, etc.) without asking first.
  This project doesn't need them.

## UI (React + FastAPI, replacing Gradio in M7)
Decided 2026-12-07: the demo UI becomes a **React app** (`web/`, Vite) talking to a small
**FastAPI** backend (`api/`) that wraps `lecture_qa.pipeline`. Reason: a nicer, more
controllable demo than Gradio. FastAPI, uvicorn and python-multipart already come with
Gradio, so the Python side adds no new packages (pin them in `requirements.txt` when `api/`
uses them directly). The frontend needs Node 20+ (`npm`); `web/node_modules/` and
`web/dist/` are gitignored. `app/app.py` (Gradio) keeps working until the React app does
everything it does; then it is removed (or kept as a fallback, decide then).

What the UI must show (same as the Gradio app):
- Inputs: YouTube URL | paste transcript | upload `.srt`/`.vtt`/`.txt`.
- Key points, each with a clickable timestamp (`https://youtu.be/<id>?t=<seconds>`); no
  timestamps when the input has no timing (`has_timestamps` false).
- Question box -> answer, confidence, timestamp link, and an expandable "context" showing
  the source passage with the answer highlighted; "This doesn't seem to be covered in the
  lecture." when the reader says no answer.
- A debug panel (collapsed by default) with the retrieved passages, their scores and the
  reader's decision (P(span), P(no answer)). Examiners ask "how did it find that?"
- Clear error messages (YouTube often blocks cloud IPs: suggest Paste or Upload).

**API contract** (`api/server.py`; both halves are built against this, change it only by
agreement and update this section):
- `GET /api/health` -> `{"status": "ok", "qa_model": str}`
- `POST /api/lecture` (multipart form): `source` = `youtube` | `text` | `file`, plus `url`,
  `text` or `file`. -> `{"lecture_id": str, "video_id": str|null, "has_timestamps": bool,
  "n_sentences": int, "n_chunks": int, "key_points": [{"text", "start", "end",
  "url": str|null}]}`. Bad input / blocked YouTube -> HTTP 400 `{"detail": message}`.
- `POST /api/ask` (JSON `{"lecture_id", "question"}`) -> `{"answerable": bool, "text": str,
  "confidence": float, "no_answer_prob": float, "start": float, "end": float,
  "url": str|null, "context": {"before", "answer", "after"} | null,
  "retrieved": [{"rank", "score", "start", "end", "text"}]}`. Unknown lecture_id -> 404.
- Processed lectures are kept in memory (dict lecture_id -> `Lecture`, at most 20, oldest
  dropped; judgment call). Models load once at startup. The config is read from
  `configs/default.yaml`, so the calibrated threshold (M7 part 1) needs no API change.
- Dev: `uvicorn api.server:app --reload` (port 8000) + `npm run dev` in `web/` with a Vite
  proxy for `/api` (no CORS needed). Production / HF Spaces: FastAPI also serves
  `web/dist/` as static files, one process, one port (Docker Space).
- Tests: `tests/test_api.py` with FastAPI's `TestClient` and a fake pipeline (no model
  downloads, no network), like the other tests.

## Milestones (work in this order)
1. **Skeleton**: repo layout, data model, config, requirements, ruff, pytest running.
2. **Walking skeleton**: ingest → segment → TextRank → BM25 → pretrained QA → Gradio, end to
   end on one real lecture. Ugly is fine; working is the goal.
3. **Preprocessing quality**: filler removal, punctuation restoration with timestamp alignment, tests.
4. **Eval harness**: lecture test set loader, ROUGE, EM/F1, recall@k, results tables.
5. **Variants**: TF-IDF and LexRank summarizers, TF-IDF retriever, comparison runs.
6. **Fine-tuned DistilBERT**: fine-tuning notebook (local GPU or Colab), plug in, compare with RoBERTa baseline.
7. **Polish**: threshold calibration, React + FastAPI UI, README with results (no deployment, decided 2026-12-07).

## Git
- Commits are authored by the students' own git identity. **Never add `Co-Authored-By: Claude`
  trailers or "Generated with Claude Code" lines** to commits or PRs; the students do not
  want Claude listed as a contributor.
- Commit at the end of each milestone (or a coherent step) with a plain, descriptive message.
- Never commit `.venv/`, models, downloaded data, `web/node_modules/`, `web/dist/` or `.claude/`.
- Two people push to `main` in parallel during M7. Always `git pull --rebase` before
  starting and before pushing. Each person edits only their own files (see "M7 split" in
  the status log) and, in README/CLAUDE.md, only their own subsection, to avoid conflicts.

## Status and decision log
Keep this section current; it is the quickest way to pick the project back up.

**Handover (read first).** Two people work on this repo from different computers (Hamza and
Fareesa), each possibly with Claude Code. Current state: **milestones 1–7 are done and
pushed** (M7: calibrated threshold −1.0, annotation review, final results, React + FastAPI
app; no deployment). Hamza did both M7 parts in the end ("M7 split" below). Lecture set: 1 dev
lecture (MIT) + 3 test lectures (Stanford CS224N), reviewed against their transcripts. Before
starting any work: `git pull`, run `pytest` (expect 99 passed), and read this section.
Setup steps and the git routine for a new computer are in README "Start here". Tell the
other person which milestone you are taking so you don't both edit the same files.

**Done**
- M1 Skeleton: src layout + editable install, typed YAML config, name registries, ruff, pytest.
- M2 Walking skeleton: YouTube/SRT/VTT/text ingest → rule-based cleaning → spaCy sentences
  (timestamps interpolated within captions) → TextRank → sentence-aligned chunks → BM25 →
  RoBERTa reader → Gradio app (+ `python -m lecture_qa` CLI). Verified on MIT 6.006 Lecture 1
  (`HtSuA80QTyo`, manual captions): 596 sentences, 43 chunks, ~8 s per question on CPU.
- M3 Preprocessing quality: punctuation restoration with exact word→segment alignment, run
  automatically for auto-captions. `eval/punctuation.py` scores it against manual captions
  (base model: sentence-end F1 0.70, P 0.87, R 0.58, 32 s for 6,965 words). On the same
  lecture's auto-captions: 226 → 364 sentences, median length 21 → 13 words, and QA
  confidence on the greedy-ascent question went 0.12 → 0.27.

- M4 Eval harness: `eval/metrics.py` (ROUGE via rouge-score; SQuAD v2 EM/F1 reimplemented
  from the official script because `evaluate.load` fetches code at runtime; verified identical
  to `evaluate` on 96 predictions), `eval/lecture_set.py` (loader + answer-time finder),
  `eval/prepare.py` (new/check helpers for annotating), `eval/run.py` (JSON + Markdown +
  error files; each lecture question gets an error type). Added `lead` summarizer baseline.
  Results (results/20261207_112608, 20261207_113127):
  CNN/DM 1k: TextRank R1/R2/RLsum 37.7/15.4/34.0, Lead-3 39.8/17.2/36.2.
  SQuAD 2.0 dev 500: EM 80.8, F1 83.7 (model card on full dev: 79.9/82.9).
  Dev lecture mit6006_l1 (25 Qs): EM 76.0, F1 81.4, NoAns 100, recall@5 90, ts≤15s 81.2;
  TextRank R1 36.2 vs Lead 13.6 (Lead collapses on lectures: they open with admin).

- M5 Variants: `summarize/centroid.py` (TF-IDF centroid), `summarize/lexrank.py` (binary
  graph, cosine > 0.1 as in Erkan & Radev 2004, PageRank), `retrieve/tfidf.py` (TF-IDF cosine
  over the same spaCy-normalized tokens as BM25, so only the scoring differs). `eval.run`
  compares any methods on the same data (`--summarizers`, `--retrievers`, default all
  summarizers + config retriever) and reports recall@1/3/5/10. Added the test set:
  Stanford CS224N 2024 lectures 1–3 (`cs224n_l1..3`, manual captions, 26 Qs each, 5
  unanswerable, draft annotations written from the transcript before running the system) and
  `data/lectures/splits.json` (dev = mit6006_l1, test = cs224n_*; `eval.run --split test` is
  the default). Results (results/20261207_185303 test, _184844 CNN/DM, _184107 dev):
  CNN/DM 1k R1/R2/RLsum: Lead 39.8/17.2/36.2, TextRank 37.7/15.4/34.0, centroid
  37.6/15.4/34.1, LexRank 35.9/13.4/32.3.
  Test lectures (n=3): centroid 41.8/11.0/38.0, TextRank 41.7/10.5/37.5, LexRank
  37.9/8.2/34.3, Lead 25.1/3.1/23.2.
  Test QA (78 Qs): BM25 and TF-IDF both EM 67.9, F1 72.2, NoAns 86.7, ts≤15s 88.0;
  recall@1/3/5/10 BM25 79.4/93.7/95.2/96.8, TF-IDF 81.0/92.1/93.7/96.8.
  Outcomes (BM25): 53 correct, 10 false no-answer, 10 reader errors, 3 retrieval misses,
  2 false answers. Dev lecture: BM25 EM 76.0/F1 81.4 vs TF-IDF 72.0/77.4.

- M6 Fine-tuned DistilBERT: `notebooks/finetune_distilbert_squad2.ipynb` run for real on
  Hamza's desktop (RTX 5060 Ti, torch 2.15.0+cu132, bf16): `distilbert-base-uncased` on SQuAD
  2.0, lr 3e-5, 2 epochs, batch 16, max_len 384, stride 128, seed 42. 130,319 questions ->
  131,754 windows; **training 22.2 min** (whole notebook 25 min, not the 1–1.5 h estimated),
  train loss 1.23 (last steps ~0.90). Full SQuAD 2.0 dev (11,873): **EM 64.6, F1 67.7**
  (HasAns F1 71.1, NoAns 64.3) (results/finetune_distilbert_20261207_221649.json).
  Model in `models/distilbert-base-uncased-squad2/` on the desktop only (gitignored, 265 MB):
  copy it to another computer to use `configs/distilbert.yaml`.
  Comparison on the desktop CPU, same data and pipeline (results/20261207_221724 RoBERTa,
  _222607 DistilBERT): SQuAD 500 EM/F1 RoBERTa 80.8/83.7 vs DistilBERT 65.8/68.8 (NoAns 82.4
  vs 66.0). Test lectures (78 Qs) EM/F1 67.9/72.2 vs 61.5/65.8, HasAns F1 68.8 vs 59.2, NoAns
  86.7 vs 93.3, ts≤15s 88.0 vs 81.6. Outcomes RoBERTa -> DistilBERT: correct 53 -> 48, false
  no-answer 10 -> 13, reader error 10 -> 13, false answer 2 -> 1, retrieval miss 3 -> 3.
  Speed (`eval.speed`, results/speed_20261207_223423.json, median of 30 test-lecture Qs,
  models alternated on identical passages): 1.38 s (RoBERTa) vs 1.03 s (DistilBERT) =
  1.34×; on SQuAD paragraphs 0.28 vs 0.14 s = 2×. `eval.run` now also records seconds per
  question (median), but those were noisy on the desktop (background apps; RoBERTa 0.9–4.9 s
  on similar questions), so report `eval.speed` numbers.

**Next: M7, split between two people working in parallel (agreed 2026-12-07).**

*M7 split (file ownership, to avoid merge conflicts):*
| who | part | owns these files |
|---|---|---|
| Hamza (desktop) | A. threshold calibration + RoBERTa reruns | `eval/calibrate.py`, `tests/test_calibrate.py`, `configs/default.yaml` (threshold line only), `results/`, the "M7-A" entries below and README "Evaluation" |
| Hamza (took over from Fareesa, 2026-12-08) | B. React + FastAPI UI | `api/`, `web/`, `tests/test_api.py`, `requirements.txt` (pin fastapi/uvicorn/python-multipart), the "M7-B" entries below and README "Run the app" |
| together, after A and B | D. wrap-up (C. deploy dropped) | README status table |
Nobody changes `src/lecture_qa/` interfaces without telling the other person.

*A. Threshold calibration (Hamza)* (`qa.null_score_diff_threshold`, RoBERTa default reader).
False "no answer" is the largest lecture error type (10/78 test Qs at 0.0). `qa.answer`
returns the best span + `confidence` + `no_answer_prob` even when it says "not covered",
so run the reader ONCE per question and try thresholds offline:
margin = log(confidence / no_answer_prob); answer iff margin > threshold. Write
`eval/calibrate.py` (results/calibration_<ts>.json + .md):
- **Leave-one-lecture-out CV over all 4 lectures** (dev + 3 test): tune on 3, score the
  held-out one, rotate. Each lecture's score uses a threshold that never saw it; report
  the 4 chosen thresholds (stable values = defensible). Final app threshold = tuned on
  all 4. (Agreed because the dev lecture alone has only 25 Qs.)
- Grid −3..+3 step 0.5 (judgment call). Pick the middle of the best *plateau*: smooth F1
  over neighbouring thresholds, ties -> closest to 0.
- Guardrail: only accept thresholds with NoAns accuracy >= 80% (judgment call; config
  value), so the app does not start inventing answers.
- Report curves vs threshold: F1, HasAns F1, NoAns acc (chart for the report).
- Before/after on the same questions: number of flipped questions (fixed false
  no-answers vs newly broken unanswerables) and bootstrap 95% CIs (1,000 resamples,
  fixed seed) for F1 at 0.0 vs the chosen threshold.
- Put the value in `configs/default.yaml` with a comment citing the results file, then
  rerun `python -m eval.run --squad 500` (test lectures + SQuAD) and `--split dev` with it
  for the final RoBERTa numbers. Optionally the same for DistilBERT (desktop has the model).

*M7-A done (Hamza, 2026-12-07).* `eval/calibrate.py` + `tests/test_calibrate.py` (10 tests,
no model; pytest now 86 passed). It runs the reader once per question (103 Qs, all 4
lectures), saves `results/calibration_<ts>_predictions.jsonl`, and re-analyses it with
`--predictions` without the model. It asserts that the offline rule reproduces
`qa.answer`'s own decision, and at 0.0 it reproduces M5 exactly (test EM 67.9/F1 72.2).
Guardrail is a CLI option (`--min-noans 0.8`), not a config value, because
`configs/default.yaml` is shared. Results (results/calibration_20261207_230546):
- CV thresholds: −3.0 (held out cs224n_l1), −0.5 (l2), −1.0 (l3), −2.0 (mit6006_l1):
  **not stable**; the pooled F1 curve is flat from −2.5 to −0.5 (75.4–76.4).
- Cross-validated before→after: all 103 Qs F1 74.5 → 73.5, Δ −1.0 [95% CI −4.9, +2.9];
  test only 72.2 → 72.2, Δ 0.0 [−5.1, +5.1]. In-sample at −1.0: 74.5 → 75.4, Δ +1.0
  [−1.9, +3.9], NoAns 90 → 85; flips: 2 false no-answers fixed, 1 unanswerable broken.
- **Decision: threshold −1.0** (the procedure's pick on all 4; Hamza approved). The gain
  is within noise; quote the cross-validated row as the honest number.
- Why calibration can't do more: of 13 false no-answers only 7 would be right if
  answered, mostly at margins −7.1..−2.2, while unanswerables spread from −10 to −0.9.
  The classes overlap, so it's the reader's domain shift, not the cut-off.
- Final RoBERTa at −1.0 (results/20261207_230946 test + SQuAD, _231252 dev): SQuAD 500
  EM/F1 80.2/83.1 (was 80.8/83.7; NoAns 82.4 → 80.0); test lectures EM/F1 70.5/74.8 (was
  67.9/72.2; in-sample, test lectures were in the tuning), HasAns F1 72.0, NoAns 86.7,
  ts≤15s 86.8; outcomes correct 53 → 55, false no-answer 10 → 8. Dev EM/F1 72.0/77.4 (was
  76.0/81.4: the textbook question is now wrongly answered, NoAns 100 → 80).
- Known edge effect: at the grid edges the smoothing averages 2 points instead of 3,
  which helped the cs224n_l1 fold pick −3.0. Not changed after seeing results.
- DistilBERT calibrated separately (results/calibration_20261207_231959): fold thresholds
  −2.0, −0.5, −1.0, −1.0 (more stable); final **−1.0** in `configs/distilbert.yaml` (Hamza
  approved), the lowest value with NoAns ≥ 80% (F1 peaks near −2.0 at NoAns 75%). CV: all
  103 Qs F1 67.0 → 70.8, Δ +3.9 [−1.8, +9.7]; test 65.8 → 69.6. Final runs (_232450 test +
  SQuAD, _232752 dev): SQuAD 500 EM/F1 63.2/66.5 (was 65.8/68.8, NoAns 66 → 58); test
  65.4/70.9 (was 61.5/65.8), HasAns F1 68.7, NoAns 80.0, ts≤15s 78.3; outcomes correct
  48 → 51, false no-answer 13 → 3, reader error 13 → 18, false answer 1 → 3; dev 72.0/74.7.
  Report story: calibration helps the cautious DistilBERT, barely moves RoBERTa; CV test gap
  RoBERTa vs DistilBERT shrinks 6.4 → 2.6 F1 (72.2 vs 69.6).
- **Annotation review done (Hamza approved all 8 changes).** All 103 Qs checked against
  transcripts by the same rules (results/annotation_review_20261207.md): 83 timestamps and
  20 unanswerables confirmed; 8 gold changes (7 added variants, 1 non-verbatim variant
  fixed). Not fully blind (error analysis was seen first), stated in the report.
- **Final numbers (reviewed annotations; supersede the ones above):** recalibration still
  −1.0 for both, same fold thresholds (results/calibration_20261207_233238, _233646). CV
  test F1 RoBERTa 74.2 → 74.2 (Δ 0.0 [−5.1, +5.1]), DistilBERT 67.3 → 71.3 (Δ +4.0
  [−2.4, +11.7]). At −1.0: RoBERTa test EM/F1 75.6/76.8, dev 76.0/78.7; DistilBERT test
  69.2/72.6, dev 72.0/74.7 (runs _234117, _234436, _234528, _234705). Draft → reviewed gold
  at 0.0, RoBERTa test F1 72.2 → 74.2. BM25 vs TF-IDF (_234744, _235201): identical EM/F1
  on test and dev; BM25 keeps better test recall@3/5 and dev timestamps, stays default.
  Why DistilBERT gains and RoBERTa doesn't: DistilBERT's fixable false no-answers have
  margins −2.0..0, RoBERTa's −7.1..−0.1, overlapping unanswerables (−10.1..+2.3).
- Final report written (Lecture_Summarizer_Final_Report.docx/.pdf, kept outside git).
- Not mine to edit: README "Known limitations" still says the threshold is uncalibrated
  (done in M7-B).

*B. React + FastAPI UI (Fareesa)*: build `api/server.py` and `web/` exactly to the API
contract in the "UI" section above. Include the polish items: (a) example inputs (a
YouTube link + a short sample transcript), (b) confidence as % and a clear "not covered"
message, (c) a friendly message when YouTube blocks transcripts, (d) a short "How it works
/ no generative AI" box, (e) README "Known limitations" + "Run the app" update. Keep
`app/app.py` working until the React app covers everything. Laptop has 7.8 GB RAM: don't
run the API server and big evaluations at the same time.

*M7-B done (Hamza, 2026-12-08; Fareesa had not started, Hamza took it over).*
- `api/server.py`: the contract exactly. The pipeline sits behind a small `Pipeline` class
  reached via `get_pipeline()` (FastAPI dependency), so tests swap in a fake one.
  `LectureStore` keeps 20 lectures (oldest dropped, thread-safe). Upload: .srt/.vtt/.txt,
  5 MB limit, written to a temp file because `ingest.load_file` reads by path. RoBERTa is
  loaded at startup (lifespan). If `web/dist/` exists it is served at `/` (one process,
  one port); the interactive API docs are at `/docs`.
- `tests/test_api.py`: 13 tests with `FakePipeline` (no models, no network): fields,
  timestamp links (YouTube link / caption file without link / pasted text hidden), 400
  messages (blocked YouTube, empty text, missing/wrong file, bad source), 404, context
  split, store eviction. pytest: 99 passed.
- `web/` (React 19 + Vite 8, plain JavaScript, no UI library; versions pinned exactly in
  package.json + package-lock.json): `src/App.jsx` (input tabs, key points, ask panel,
  answer + context + debug), `src/api.js` (fetch wrappers, readable errors),
  `src/examples.js` (MIT 6.006 L1 link + a short binary-search transcript we wrote, each
  with suggested questions). The MIT example questions are ones the system answers
  correctly in the final dev run (the "13 seconds" question was dropped: it is a known false
  "not covered").
- Verified in the browser against the real models (desktop): sample transcript → 12
  sentences, 5 key points, "twenty" for the steps question, "not covered" + debug for "Who
  invented binary search?"; MIT link fetched live → 596 sentences, 43 passages, 15 key
  points; "Greedy Ascent algorithm" with link youtu.be/HtSuA80QTyo?t=2243 (37:22), 57%,
  context highlighted; no console errors. Not checked in the browser: file upload (covered
  by API tests) and `npm run dev` mode.
- Decision: Gradio app kept as a fallback (`python app/app.py`); the React app covers
  everything it does. Remove it later only if it gets in the way.

*C. Deploy: dropped (Hamza, 2026-12-07).* We don't deploy the model or the app anywhere
(no HF Space, no Hub upload). The demo runs locally (`uvicorn` + `npm run dev`, or FastAPI
serving `web/dist/`). Fareesa: the "HF Spaces" notes in the UI section are no longer a
requirement.

*D. Wrap-up*: README results/status table, this log, pytest, commit, push.

**Waiting on the students:** review the draft annotations of all 4 lectures against the
videos (add acceptable answer variants, decided from the transcript, not from predictions);
annotate 2–6 more test lectures with `eval.prepare` and add them to `splits.json`.

**Environment notes**
- Hamza's laptop: Windows, 7.8 GB RAM. Don't keep the Gradio app running during heavy jobs;
  two big models at once can exhaust memory ("paging file is too small").
- Mac: the pinned `torch==2.15.0+cpu` wheel doesn't exist; install `torch==2.15.0` separately
  (see README) and don't commit the requirements edit.
- Hamza's desktop: Windows, NVIDIA RTX 5060 Ti 16 GB, used only for fine-tuning (M6).
  The 5060 Ti is a Blackwell card (sm_120), which needs a CUDA **12.8+** torch build. For our
  pinned torch 2.15.0 the only CUDA build is `cu132` (checked 2026-12-07; cu128 stops at
  2.11). Setup is in README "Fine-tuning on a GPU": `requirements-train.txt` (accelerate,
  ipykernel) + `torch==2.15.0` from the cu132 index; don't commit a requirements edit.
  Real training time for 2 epochs with bf16: 22 min. The desktop had only Python 3.14; 3.11
  was added with the Python install manager (`py install 3.11`). pip downloads stalled
  there once without timing out; `PIP_TIMEOUT=20 PIP_RETRIES=10` fixed it.
  Trainer checkpoints go to `~/.cache/lecture_qa/checkpoints/`, not the repo: a
  `torch.save` into the OneDrive-synced repo folder failed once mid-write.
- GitHub remote: https://github.com/hamzaahmmed0/Lecture-Summarizer (push after each milestone).
- Models are not in git; they download to the Hugging Face cache on first use.

**Decisions (with reasons, for the presentation)**
- Python 3.11 venv (on Hamza's laptop created with `uv`, which only had 3.13 installed).
- Own QA span extractor instead of pinning transformers 4.x (see QA notes above).
- Lucene IDF for BM25 (see Retrieval notes above).
- Gradio debug panel is a Markdown table (Gradio 6 Dataframe failed on mixed-type rows).
- Gradio analytics disabled (`GRADIO_ANALYTICS_ENABLED=False`).
- Defaults stay TextRank + BM25 after M5: TextRank ≈ centroid (within 0.5 ROUGE, n=3), and
  BM25 ties TF-IDF on EM/F1 with slightly better recall@3/5 and a better dev score.
- TextRank ≈ TF-IDF centroid is expected, not a bug: on a fully connected cosine graph
  PageRank ~ weighted degree = sum of cosines = n · (sentence · mean vector), i.e. centroid
  similarity. They picked identical sentences on the dev lecture. LexRank's 0.1 threshold
  breaks the equivalence (and scores lower here).
- Dev/test split in `splits.json` so threshold calibration (M7) never sees test lectures.
- RoBERTa stays the default reader after M6: better on SQuAD (+15 F1) and lectures
  (+6.4 F1), and 1.4 s/question on CPU is fine for the demo. DistilBERT's argument is speed
  (1.34× on lectures, 2× on short paragraphs), smaller than the ~2× expected because
  lecture questions read 5 long passages. Interesting for the report: DistilBERT loses less
  going from SQuAD to lectures (−3.0 F1 vs −11.5), partly because it says "no answer" more
  (NoAns 93.3 on lectures), though n=78 is small.
- Speed measured with `eval.speed` (models alternated per question on identical passages),
  because per-question times inside `eval.run` swing with background load.
- Recall curve @1/3/5/10: recall@5 95% vs @10 97% → raising top_k would barely help;
  the reader is the bottleneck.

**Known issues / error-analysis material**
- "What is a peak?" → "14": retrieval found the definition chunk, reader preferred an example
  span (reader error). RoBERTa often prefers "no answer" on spoken text (domain shift).
- TextRank sometimes picks short topical fragments ("You'd find this peak.").
- Punctuation model misses ~40% of sentence ends on lectures, leaving some long run-on
  sentences (longest 168 words) that then become long key points.
- Dev-lecture QA failures (results/errors/20261207_112608_lectures.jsonl): 3 false no-answer
  (e.g. reader found "13 seconds" but P(null)=0.75 → threshold calibration), 2 retrieval
  misses (generic question words like "complexity"/"algorithm" are everywhere in the
  lecture), 1 reader error (extra words "this is about ..." → EM 0, F1 high).
- Test-lecture QA errors (results/errors/20261207_185303_lectures.jsonl): the main story for
  the report. 10 false no-answer (e.g. "Australia is to beer as France is to?" → champagne
  was retrieved but P(null) won; the analogy demo is spoken dialogue), 10 reader errors of
  which about half are strict-EM artefacts of draft annotations ("next Tuesday" vs gold
  "next Tuesday before class", "5,000 years old" vs "5,000 years"), others real ("typical
  learning rate?" → "mini batches"). 2 false answers ("GloVe objective?" in lecture 1 →
  word2vec's "average negative log likelihood"; "When is assignment two due?" → "Tuesday").
- CS224N captions write GELU as "jello" ("swish and jello"); kept verbatim in the gold
  answer because an extractive system can only return caption text.

## How to work with us
- Work one milestone at a time. At the end of each, run the code and show it working, then
  stop and summarize what was done before starting the next.
- **Explain decisions in plain language** as you go (2–4 sentences): what you chose, why, and
  what the alternative was. We have to defend these choices in our presentation.
- When something is a judgment call (thresholds, chunk sizes, k), say so, pick a sensible
  default, and make it a config value.
- Never fabricate evaluation numbers. Only report results from code that actually ran.
- Keep `README.md` updated with setup steps, how to run the app, and how to run evaluation.
- **At the end of every milestone** (whoever does it): update the README "Project status"
  table and this file's "Status and decision log" (what was done with real numbers, new
  decisions and why, new known issues, what's next), then commit and push. Write it so the
  other teammate can continue without asking questions.
