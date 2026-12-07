# Lecture Summarizer with Q&A

NLP course project by Fareesa Atif and Hafiz Hamza Ahmed.

Give it a lecture (YouTube link, pasted transcript, or `.srt`/`.vtt` file) and it returns:

1. **Key points**: an extractive summary (TextRank by default), each with a timestamp link
2. **Answers to your questions**: an extractive answer span (BM25 retrieval + RoBERTa
   SQuAD 2.0 reader), with a timestamp and the source passage, or *"This doesn't seem to
   be covered in the lecture."*

No generative LLMs are used: every output is a span copied from the transcript.

## Project status

| # | Milestone | Status |
|---|---|---|
| 1 | Skeleton: repo layout, data model, config, tests | ✅ done |
| 2 | Walking skeleton: working end-to-end demo + Gradio app | ✅ done |
| 3 | Preprocessing: filler removal, punctuation restoration for auto-captions | ✅ done |
| 4 | Evaluation harness: ROUGE, EM/F1, recall@k, baseline results | ✅ done |
| 5 | Variants: TF-IDF centroid + LexRank summarizers, TF-IDF retriever, comparison | ✅ done |
| 6 | Fine-tuned DistilBERT (GPU notebook), compare with RoBERTa | ✅ done |
| 7 | Threshold calibration, annotation review, React + FastAPI UI (no deployment) | ✅ done |
| – | Lecture test set: 5–10 annotated lectures | ⏳ 1 dev + 3 test lectures, reviewed against transcripts; more lectures would help |

The detailed log of what was done, every design decision and why, and known problems is in
the **"Status and decision log"** section of [`CLAUDE.md`](CLAUDE.md). Read that before
starting a milestone.

---

## Start here (new to the project)

### 1. Set up your computer (once)

Install **Python 3.11** (python.org; on Windows tick "Add to PATH") and **Git**. Then:

```bash
git clone https://github.com/hamzaahmmed0/Lecture-Summarizer.git
cd Lecture-Summarizer
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

- On **Mac/Linux** use `python3.11 -m venv .venv` and `source .venv/bin/activate`.
- On a **Mac**, delete the `--extra-index-url` line and the `torch==...+cpu` line from your
  local copy of `requirements.txt`, then run `pip install torch==2.15.0` separately (the
  `+cpu` build only exists for Windows/Linux). Don't commit that edit.
- If you don't have Python 3.11: `pip install uv`, `uv python install 3.11`,
  `uv venv --python 3.11 .venv`, then `.venv\Scripts\python -m ensurepip` for plain `pip`.

Set your own name for commits, so your work shows under your GitHub account:

```bash
git config --global user.name "your-github-username"
git config --global user.email "the-email-on-your-github-account"
```

Check everything works: `pytest` should end with **76 passed**. The AI models are not in the
repo; they download automatically the first time they're needed (~500 MB for the QA model,
~1.1 GB for the punctuation model).

### 2. Every time you work on the project

```bash
git pull                      # get your teammate's latest work FIRST
.venv\Scripts\activate
# ... work ...
pytest                        # make sure nothing broke
ruff check . && ruff format --check .
git add -A
git commit -m "Short description of what you did"
git push
```

Don't both work on the same files at the same time without pushing in between; tell each
other before starting a milestone. At the end of a milestone, update the **progress table
above** and the **Status and decision log** in `CLAUDE.md`.

### 3. What to work on next

- **Milestone 7 is done:** calibrated "no answer" threshold (−1.0 for both readers),
  annotation review, final results, and the React + FastAPI app (see "Run the app"). There
  is no deployment; the demo runs locally. Always `git pull --rebase` before you start and
  before you push. Milestone 6 (fine-tuned DistilBERT) is done; results are below. The fine-tuned
  model is not in git: copy `models/distilbert-base-uncased-squad2/` from Hamza's desktop
  to use `configs/distilbert.yaml`.
- **Lecture test set (by hand, both of us):** the 4 lectures were reviewed against their
  transcripts (`results/annotation_review_20261207.md`). Adding 2–6 more lectures would
  make the comparisons more conclusive; then rerun `eval.calibrate` and `eval.run`.
  Guide: [`data/lectures/README.md`](data/lectures/README.md).

### 4. Fine-tuning on a GPU (milestone 6 only)

Training needs an NVIDIA GPU. We use Hamza's desktop (RTX 5060 Ti 16 GB); Colab/Kaggle work
too (open the notebook there, pick a GPU runtime, *Run all*). Never train on a CPU laptop.

On the GPU computer, after the normal setup in step 1:

```bash
.venv\Scripts\activate
pip install -r requirements-train.txt
pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- The last line must print `True` and the GPU name. If it prints `False`, update the NVIDIA
  driver (CUDA 13.2 wheels need a recent one) and try again.
- RTX 50-series cards (Blackwell) need a CUDA 12.8+ build; `cu132` is the build that exists
  for our pinned torch 2.15.0. Don't commit any edit to `requirements.txt` for this.
- Open `notebooks/finetune_distilbert_squad2.ipynb` in VS Code, choose the `.venv` kernel,
  and *Run All*. On the RTX 5060 Ti training took 22 min (2 epochs, bf16); the whole notebook
  (download, tokenizing, training, evaluation) took 25 min. It saves the model to
  `models/distilbert-base-uncased-squad2/` and its scores to `results/finetune_distilbert_*.json`.
- Copy that model folder to the computer you evaluate on (it is not in git), then run
  `python -m eval.run --config configs/distilbert.yaml --squad 500`.

---

## How it works

```
ingest ──► preprocess ──► segment ──┬──► summarize ──► key points (+ timestamps)
                                    └──► chunk ──► retrieve ──► qa ──► answer (+ timestamp)
```

| Stage | File | What it does |
|---|---|---|
| ingest | `src/lecture_qa/ingest.py` | Gets caption segments (text + start/end seconds) from YouTube, `.srt`/`.vtt`, or pasted text |
| preprocess | `preprocess.py`, `punctuate.py` | Removes `[Music]`, "um", repeated words; adds punctuation to auto-captions with a punctuation model, keeping every word's timestamp |
| segment | `segment.py` | Splits the text into sentences (spaCy); each sentence gets a start/end time |
| summarize | `summarize/textrank.py` (+ `lexrank.py`, `centroid.py`, `lead.py`) | TextRank: builds a sentence-similarity graph and ranks sentences with PageRank; picks the top k, skipping near-duplicates. Variants: LexRank (thresholded graph), TF-IDF centroid, Lead (baseline) |
| chunk | `chunk.py` | Groups sentences into ~300-word passages that overlap by 50% |
| retrieve | `retrieve/bm25.py` (+ `tfidf.py`) | BM25 keyword search: finds the 5 passages most related to the question. Variant: TF-IDF cosine |
| qa | `qa.py` | RoBERTa reads those passages and picks the answer span, or says "not covered" if "no answer" is more likely |
| — | `pipeline.py` | Connects the stages; `types.py` defines `Sentence`, `Chunk`, `Answer` |

Every stage is a plain function chosen **by name** in [`configs/default.yaml`](configs/default.yaml),
so a new variant (e.g. LexRank) is one new file plus one line in the config. All tunable
numbers (k, chunk size, top_k, thresholds) live in that config file too.

## Run the app

The demo is a React web page (`web/`) talking to a small FastAPI backend (`api/`) that
wraps the same pipeline. It needs **Node 20+** for the frontend (check with `node -v`).

**Simplest: one process, one port.** Build the page once, then start the backend, which
also serves it:

```bash
cd web && npm install && npm run build && cd ..
uvicorn api.server:app --port 8000
```

Open http://127.0.0.1:8000. The server loads RoBERTa once at startup (about 10 s on our
desktop); then processing the one-hour MIT lecture took about 20 s, and each question
takes 1–2 s on a CPU.

**While changing the frontend** (live reload), use two terminals:

```bash
uvicorn api.server:app --reload --port 8000     # terminal 1, repo root
cd web && npm run dev                           # terminal 2, then open http://localhost:5173
```

Vite forwards `/api` requests to port 8000, so no CORS setup is needed.

What you can do in the page:
- Process a lecture from a **YouTube link**, **pasted transcript** or **.srt/.vtt/.txt
  file**, or click one of the two examples (MIT 6.006 Lecture 1, or a short sample
  transcript with suggested questions).
- **Key points** with clickable timestamps (they open the video at that second; caption
  files show the time without a link; pasted text has no timestamps, so none are shown).
- **Ask a question**: answer, confidence (%), timestamp link, and "Context" showing the
  source passage with the answer highlighted, or "This doesn't seem to be covered in the
  lecture."
- **Debug** (collapsed): the five retrieved passages with BM25 scores and times, and the
  reader's P(best span), P(no answer) and log ratio vs the threshold.
- "How it works" explains the pipeline and why there is no generative AI.

The API is documented in CLAUDE.md ("UI" section) and at http://127.0.0.1:8000/docs when
the server runs. The older Gradio demo still works: `python app/app.py`, then
http://127.0.0.1:7860.

## Command line

```bash
python -m lecture_qa "https://www.youtube.com/watch?v=HtSuA80QTyo" -q "What is the complexity of the greedy ascent algorithm?" -v
```

`-v` prints retrieval and reader scores. The source can also be a `.srt`/`.vtt`/`.txt` path.

## Tests and lint

```bash
pytest              # fast tests, no model downloads or network
pytest -m slow      # also runs the real models
ruff check . && ruff format --check .
```

## Evaluation

```bash
python -m eval.run                              # lecture TEST set, all summarizers
python -m eval.run --retrievers all             # + compare BM25 and TF-IDF retrieval
python -m eval.run --split dev                  # the dev lecture (use it for tuning)
python -m eval.run --no-lectures --cnndm 1000   # CNN/DailyMail sample only
python -m eval.run --squad 500                  # + SQuAD 2.0 dev sample (reader only)
python -m eval.run --config configs/distilbert.yaml --squad 500   # our fine-tuned reader
python -m eval.speed                            # CPU seconds/question, RoBERTa vs DistilBERT
python -m eval.calibrate                        # tune the no-answer threshold (M7)
```

Which lecture is dev and which are test is set in `data/lectures/splits.json`. Tune
thresholds on dev; report the test numbers.

Each run writes `results/<timestamp>.json`, a Markdown table `results/<timestamp>.md` (paste
it into the report), and failure cases in `results/errors/`. Each wrong lecture answer is
labelled `retrieval_miss` (answer not in the retrieved passages), `reader_error` (wrong span),
`false_no_answer` (wrongly said "not covered") or `false_answer` (answered an unanswerable
question). Samples use a fixed seed (13), so reruns score the same questions.
SQuAD v2 EM/F1 is computed with the official script's rules (`eval/metrics.py`); on 96
non-trivial predictions it matched Hugging Face `evaluate`'s `squad_v2` exactly.

To add a lecture to the test set, see [`data/lectures/README.md`](data/lectures/README.md).

**Results** (RoBERTa-base-SQuAD2 reader, null threshold 0.0, top-5 passages; laptop CPU).
Lecture test set = 3 Stanford CS224N lectures (`cs224n_l1`–`l3`, 78 questions, 15 of them
unanswerable), draft annotations. Runs: `results/20261207_185303` (test lectures),
`20261207_184844` (CNN/DM), `20261207_184107` (dev lecture), `20261207_113127` (SQuAD).

| summarization (ROUGE F1, %) | method | R-1 | R-2 | R-Lsum |
|---|---|---|---|---|
| CNN/DailyMail test, 1,000 articles, k=3 | Lead-3 | 39.8 | 17.2 | 36.2 |
| | TextRank | 37.7 | 15.4 | 34.0 |
| | TF-IDF centroid | 37.6 | 15.4 | 34.1 |
| | LexRank | 35.9 | 13.4 | 32.3 |
| Lecture test set (3 lectures, k = no. of reference points) | TF-IDF centroid | 41.8 | 11.0 | 38.0 |
| | TextRank | 41.7 | 10.5 | 37.5 |
| | LexRank | 37.9 | 8.2 | 34.3 |
| | Lead | 25.1 | 3.1 | 23.2 |
| MIT 6.006 L1 (dev lecture, k=11) | LexRank | 37.6 | 8.1 | 33.8 |
| | TextRank / TF-IDF centroid (same picks) | 36.2 | 9.6 | 34.2 |
| | Lead | 13.6 | 0.6 | 13.6 |

| question answering (%) | n | EM | F1 | HasAns F1 | NoAns acc | recall@5 | timestamp ≤15 s |
|---|---|---|---|---|---|---|---|
| SQuAD 2.0 dev sample (reader only) | 500 | 80.8 | 83.7 | 85.1 | 82.4 | – | – |
| Lecture test set, BM25 | 78 | 67.9 | 72.2 | 68.8 | 86.7 | 95.2 | 88.0 |
| Lecture test set, TF-IDF retrieval | 78 | 67.9 | 72.2 | 68.8 | 86.7 | 93.7 | 88.0 |
| MIT 6.006 L1 (dev), BM25 | 25 | 76.0 | 81.4 | 76.7 | 100.0 | 90.0 | 81.2 |
| MIT 6.006 L1 (dev), TF-IDF retrieval | 25 | 72.0 | 77.4 | 71.7 | 100.0 | 90.0 | 80.0 |

| retrieval recall on the test lectures (%) | @1 | @3 | @5 | @10 |
|---|---|---|---|---|
| BM25 | 79.4 | 93.7 | 95.2 | 96.8 |
| TF-IDF cosine | 81.0 | 92.1 | 93.7 | 96.8 |

What this shows:
- **News vs. lectures:** Lead-3 is the best summarizer on news (journalists put the key
  facts first) but the worst on lectures (they open with admin). QA drops from F1 83.7 on
  SQuAD to 72.2 on the lectures, and retrieval is *not* the main cause (recall@5 is 95%):
  most errors are the reader saying "no answer" on spoken text (10 of 78) or picking a
  slightly different span (10 of 78).
- **TextRank ≈ TF-IDF centroid:** on a fully connected cosine graph, PageRank scores a
  sentence by roughly the sum of its similarities to all others, which for TF-IDF vectors
  is the same ranking as similarity to the centroid. They chose identical sentences on the
  dev lecture. LexRank only links clearly similar sentences (cosine > 0.1) and does worse
  here. TextRank stays the default.
- **BM25 vs. TF-IDF retrieval:** same final EM/F1; BM25 has slightly better recall@3/5,
  so it stays the default.

**Milestone 6: RoBERTa (downloaded) vs our fine-tuned DistilBERT.** Both evaluated on the
same data with the same pipeline (BM25 top-5, null threshold 0.0), on Hamza's desktop CPU.
Runs: `results/20261207_221724` (RoBERTa), `20261207_222607` (DistilBERT),
`speed_20261207_223423` (timing), `finetune_distilbert_20261207_221649` (training).

| reader | params | SQuAD 500 EM / F1 | SQuAD NoAns acc | lectures EM / F1 | lectures HasAns F1 | lectures NoAns acc | s/question, lectures (CPU) | s/question, SQuAD (CPU) |
|---|---|---|---|---|---|---|---|---|
| RoBERTa-base (deepset) | 125M | 80.8 / 83.7 | 82.4 | 67.9 / 72.2 | 68.8 | 86.7 | 1.38 | 0.28 |
| DistilBERT (ours) | 66M | 65.8 / 68.8 | 66.0 | 61.5 / 65.8 | 59.2 | 93.3 | 1.03 | 0.14 |

DistilBERT on the full SQuAD 2.0 dev set (11,873 questions): EM 64.6, F1 67.7 (HasAns F1
71.1, NoAns acc 64.3). Lecture outcomes (78 Qs), RoBERTa → DistilBERT: correct 53 → 48,
false no-answer 10 → 13, reader error 10 → 13, false answer 2 → 1, retrieval miss 3 → 3.

What this shows:
- **Accuracy cost:** DistilBERT is 15 F1 behind on SQuAD but only 6.4 F1 behind on the
  lectures. Both lose accuracy on spoken text, RoBERTa much more (−11.5 F1 vs −3.0).
  With 78 questions this gap is only roughly measured.
- **Speed:** 2× faster on short SQuAD paragraphs, 1.34× on lecture questions (5 passages of
  ~300 words each; median of 30 questions, models timed in alternation).
- RoBERTa stays the default reader: better on both datasets, and 1.4 s per question is
  already fine for the demo.

**Milestone 7: calibrating the "no answer" threshold.** The reader answers only if
log(P(span) / P(no answer)) > threshold. Its best span does not depend on the threshold,
so `eval.calibrate` runs the reader once per question (all 4 lectures, 103 questions) and
then tries every threshold offline (grid −3..+3, step 0.5). It picks the middle of the
best F1 plateau (F1 averaged with its neighbours), only among thresholds that keep NoAns
accuracy ≥ 80% (so the app doesn't start making up answers), ties → closest to 0.
**Leave-one-lecture-out cross-validation** gives an honest estimate: each lecture is scored
with a threshold tuned on the other three. Run: `results/calibration_20261207_230546`
(.md tables, .svg chart, `_predictions.jsonl` = saved reader outputs).

```bash
python -m eval.calibrate                                   # reader once, then calibrate
python -m eval.calibrate --predictions results/calibration_20261207_225917_predictions.jsonl
```

| before (0.0) → after | n | F1 | HasAns F1 | NoAns acc | Δ F1 [95% bootstrap CI] |
|---|---|---|---|---|---|
| all 4 lectures, cross-validated thresholds | 103 | 74.5 → 73.5 | 70.7 → 73.1 | 90.0 → 75.0 | −1.0 [−4.9, +2.9] |
| test lectures only, cross-validated | 78 | 72.2 → 72.2 | 68.8 → 72.0 | 86.7 → 73.3 | 0.0 [−5.1, +5.1] |
| all 4 lectures at −1.0 (in-sample) | 103 | 74.5 → 75.4 | 70.7 → 73.1 | 90.0 → 85.0 | +1.0 [−1.9, +3.9] |

Thresholds chosen per fold: −3.0 (held out cs224n_l1), −0.5 (l2), −1.0 (l3), −2.0
(mit6006_l1). Tuned on all 4: **−1.0**, now in `configs/default.yaml`. At −1.0, 3
questions flip: 2 false "no answer" fixed, 1 unanswerable question now answered.

Final RoBERTa numbers with −1.0 (runs `results/20261207_230946` test + SQuAD,
`20261207_231252` dev; the test lectures were part of the tuning, so for an honest test
score quote the cross-validated row above):

| question answering (%), threshold −1.0 | n | EM | F1 | HasAns F1 | NoAns acc | recall@5 | timestamp ≤15 s |
|---|---|---|---|---|---|---|---|
| SQuAD 2.0 dev sample (reader only) | 500 | 80.2 | 83.1 | 86.3 | 80.0 | – | – |
| Lecture test set, BM25 | 78 | 70.5 | 74.8 | 72.0 | 86.7 | 95.2 | 86.8 |
| MIT 6.006 L1 (dev), BM25 | 25 | 72.0 | 77.4 | 76.7 | 80.0 | 90.0 | 81.2 |

Test-lecture outcomes 0.0 → −1.0: correct 53 → 55, false no-answer 10 → 8, reader error
10 → 10, false answer 2 → 2, retrieval miss 3 → 3.

What this shows:
- **The threshold is not the fix.** The F1 curve is flat between −2.5 and −0.5 (75.4–76.4),
  the per-fold thresholds jump around, and every confidence interval includes 0. Lowering
  the threshold cannot separate the two groups: of the 13 false "no answer" questions
  (all 4 lectures) only 7 would be right if answered, most with margins far below 0
  (−7.1, −4.4, −4.2, −3.0, −2.2), while unanswerable questions spread from −10 up to −0.9.
  The reader itself (trained on written Wikipedia text) is unsure on spoken lectures,
  which is domain shift, not a badly placed cut-off.
- −1.0 is a small, defensible change: close to the model's own decision, NoAns ≥ 80%, and
  slightly more willing to answer. On SQuAD (where 0.0 is already right) it costs 0.6 F1.

**Our DistilBERT, calibrated the same way** (`eval.calibrate --config configs/distilbert.yaml`,
run `results/calibration_20261207_231959`). Per-fold thresholds −2.0, −0.5, −1.0, −1.0;
tuned on all 4: **−1.0** (the lowest threshold that keeps NoAns ≥ 80%; F1 would peak near
−2.0, where NoAns is 75%). Now in `configs/distilbert.yaml`.

| DistilBERT, before (0.0) → after | n | F1 | HasAns F1 | NoAns acc | Δ F1 [95% bootstrap CI] |
|---|---|---|---|---|---|
| all 4 lectures, cross-validated | 103 | 67.0 → 70.8 | 60.2 → 68.6 | 95.0 → 80.0 | +3.9 [−1.8, +9.7] |
| test lectures only, cross-validated | 78 | 65.8 → 69.6 | 59.2 → 67.1 | 93.3 → 80.0 | +3.8 [−2.6, +11.2] |
| all 4 lectures at −1.0 (in-sample) | 103 | 67.0 → 71.8 | 60.2 → 69.8 | 95.0 → 80.0 | +4.8 [−1.2, +11.4] |

Both readers at their own calibrated threshold (−1.0); runs `results/20261207_230946` /
`_231252` (RoBERTa) and `_232450` / `_232752` (DistilBERT). Lecture rows are in-sample; the
honest test comparison is the cross-validated F1: RoBERTa 72.2 vs DistilBERT 69.6.

| reader at −1.0 | SQuAD 500 EM / F1 | SQuAD NoAns | test lectures EM / F1 | HasAns F1 | NoAns | ts ≤15 s | dev lecture EM / F1 |
|---|---|---|---|---|---|---|---|
| RoBERTa-base | 80.2 / 83.1 | 80.0 | 70.5 / 74.8 | 72.0 | 86.7 | 86.8 | 72.0 / 77.4 |
| DistilBERT (ours) | 63.2 / 66.5 | 58.0 | 65.4 / 70.9 | 68.7 | 80.0 | 78.3 | 72.0 / 74.7 |

DistilBERT test-lecture outcomes 0.0 → −1.0: correct 48 → 51, false no-answer 13 → 3,
reader error 13 → 18, false answer 1 → 3, retrieval miss 3 → 3.

- **Calibration matters more for DistilBERT:** at 0.0 it was too cautious (NoAns 93%, 13
  false "no answers"). With each reader at its own threshold, the cross-validated gap on the
  test lectures shrinks from 6.4 to 2.6 F1. Many of the newly answered questions become
  reader errors (13 → 18), so the weaker reader shows up as wrong spans instead.
- On SQuAD, −1.0 hurts DistilBERT (F1 68.8 → 66.5, NoAns 66 → 58): the right threshold
  depends on the domain, which is why we tune it on lectures.

**Final numbers on the reviewed annotations (M7).** All 103 lecture questions were
checked against their transcripts (`results/annotation_review_20261207.md`): timestamps and
all 20 unanswerables confirmed, 8 gold answers gained an accepted variant or were fixed to
be verbatim. Everything was then rerun. These are the numbers in the final report and
supersede the lecture numbers above. Runs: calibration `results/calibration_20261207_233238`
(RoBERTa) and `_233646` (DistilBERT); lecture runs `20261207_234117` / `_234436` (RoBERTa
test / dev), `_234528` / `_234705` (DistilBERT test / dev), `_234744` / `_235201` (BM25 vs
TF-IDF test / dev). SQuAD numbers don't depend on our annotations and are unchanged.

| reader, threshold | test EM / F1 | test HasAns F1 | test NoAns | ts ≤15 s | dev EM / F1 |
|---|---|---|---|---|---|
| RoBERTa, 0.0 | 73.1 / 74.2 | 71.3 | 86.7 | – | 80.0 / 82.7 |
| RoBERTa, −1.0 (default) | 75.6 / 76.8 | 74.4 | 86.7 | 86.8 | 76.0 / 78.7 |
| DistilBERT, 0.0 | 64.1 / 67.3 | 61.1 | 93.3 | – | 68.0 / 70.7 |
| DistilBERT, −1.0 | 69.2 / 72.6 | 70.8 | 80.0 | 78.3 | 72.0 / 74.7 |

- Calibration still picks −1.0 for both readers, with the same per-fold thresholds.
  Cross-validated test F1 0.0 → tuned: RoBERTa 74.2 → 74.2 (Δ 0.0 [−5.1, +5.1]),
  DistilBERT 67.3 → 71.3 (Δ +4.0 [−2.4, +11.7]); the CV gap between readers is 2.9 F1.
- BM25 vs TF-IDF (−1.0): identical EM/F1 on test and dev. BM25 keeps higher test
  recall@3/5 (93.7/95.2 vs 92.1/93.7) and better dev timestamps (81.2 vs 75.0), so it stays
  the default (the earlier dev EM/F1 advantage was an artefact of the draft annotations).
- Test outcomes RoBERTa −1.0: correct 59, false no-answer 8, reader error 6, retrieval
  miss 3, false answer 2.

### Punctuation restoration

Scored against human-written captions (strip their punctuation, restore, compare per word):

```bash
python -m eval.punctuation --video HtSuA80QTyo --models oliverguhr/fullstop-punctuation-multilingual-base
```

| model (MIT 6.006 L1, 6,965 words) | CPU s | sentence-end P / R / F1 | comma P / R / F1 |
|---|---|---|---|
| fullstop-punctuation-multilingual-base (default) | 31.7 | 0.874 / 0.582 / 0.699 | 0.428 / 0.566 / 0.487 |
| fullstop-punctuation-multilang-large | 120.8 | 0.845 / 0.525 / 0.647 | 0.402 / 0.586 / 0.477 |

## Project layout

```
src/lecture_qa/   the pipeline: ingest, preprocess, punctuate, segment, summarize/, chunk,
                  retrieve/, qa, pipeline, types, config, registry
api/server.py     FastAPI backend for the React app (serves web/dist/ in production)
web/              React frontend (Vite): src/App.jsx, src/api.js, src/examples.js
app/app.py        older Gradio UI (still works)
eval/             run.py (harness), metrics.py, lecture_set.py, prepare.py, punctuation.py, speed.py
configs/          default.yaml: every setting and which implementation to use
data/lectures/    our hand-made lecture test set (+ README on how to annotate)
results/          evaluation outputs (+ errors/ for error analysis)
tests/            pytest, one file per stage
CLAUDE.md         project rules, status and decision log
```

## Known limitations

- Auto-generated captions are re-punctuated automatically (adds ~30 s per hour-long
  lecture on CPU). The model misses ~40% of sentence ends, so some sentences stay long.
  Manual captions are preferred automatically and are never re-punctuated.
- The reader still says "not covered" for some questions the lecture does answer, mostly
  on conversational parts (e.g. the live word-analogy demo). The calibrated threshold
  (−1.0) only fixes the borderline cases; see README "Evaluation".
- Answers are spans of the transcript: a span can be partly right ("Friday" for "Friday at
  3:30"), and caption spelling errors carry into answers ("jello" for GELU).
- The lecture test set is small (4 lectures, 103 questions, written and reviewed by us).
- YouTube often blocks transcript requests from cloud servers; the page then suggests pasting the transcript or uploading a
  caption file instead.
- Processed lectures are kept in memory only (the last 20); restarting the server forgets
  them. The app runs locally and is not deployed.
- Memory: the QA and punctuation models are ~0.5 GB and ~1.1 GB on disk. On an 8 GB laptop,
  loading the large punctuation model while the app was running crashed with "paging file is
  too small", so close the app before running big evaluations.
