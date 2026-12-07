# Lecture Summarizer with Q&A

NLP course project by Fareesa Atif and Hafiz Hamza Ahmed.

Give it a lecture (YouTube link, pasted transcript, or `.srt`/`.vtt` file) and it returns:

1. **Key points**: an extractive summary (TextRank), each with a timestamp link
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
| 5 | Variants: TF-IDF centroid + LexRank summarizers, TF-IDF retriever, comparison | ⏭ **next** |
| 6 | Fine-tuned DistilBERT (Colab notebook), compare with RoBERTa | to do |
| 7 | Polish, threshold calibration, deploy to Hugging Face Spaces | to do |
| – | Lecture test set: 5–10 annotated lectures (done by hand, see below) | ⏳ 1 dev lecture so far |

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

Check everything works: `pytest` should end with **64 passed**. The AI models are not in the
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

- **Milestone 5 (code):** add a TF-IDF centroid and a LexRank summarizer in
  `src/lecture_qa/summarize/`, and a TF-IDF retriever in `src/lecture_qa/retrieve/`, then
  compare them with `python -m eval.run`. Follow how `textrank.py` / `bm25.py` are written
  (each is one function registered by name). If you use Claude Code, open the project folder
  and say "start milestone 5": it reads `CLAUDE.md` and knows where things stand.
- **Lecture test set (by hand, both of us):** annotate 5–10 lectures. Guide:
  [`data/lectures/README.md`](data/lectures/README.md). Also review the draft questions for
  the dev lecture in `data/lectures/mit6006_l1/`.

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
| summarize | `summarize/textrank.py` | TextRank: builds a sentence-similarity graph and ranks sentences with PageRank; picks the top k, skipping near-duplicates |
| chunk | `chunk.py` | Groups sentences into ~300-word passages that overlap by 50% |
| retrieve | `retrieve/bm25.py` | BM25 keyword search: finds the 5 passages most related to the question |
| qa | `qa.py` | RoBERTa reads those passages and picks the answer span, or says "not covered" if "no answer" is more likely |
| — | `pipeline.py` | Connects the stages; `types.py` defines `Sentence`, `Chunk`, `Answer` |

Every stage is a plain function chosen **by name** in [`configs/default.yaml`](configs/default.yaml),
so a new variant (e.g. LexRank) is one new file plus one line in the config. All tunable
numbers (k, chunk size, top_k, thresholds) live in that config file too.

## Run the app

```bash
python app/app.py
```

Open http://127.0.0.1:7860. The "Debug" accordion under the answer shows the retrieved
passages, their BM25 scores, and the reader's answer vs. no-answer probabilities.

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
python -m eval.run                              # lecture test set (data/lectures/)
python -m eval.run --squad 500 --cnndm 1000     # + SQuAD 2.0 dev and CNN/DailyMail samples
```

Each run writes `results/<timestamp>.json`, a Markdown table `results/<timestamp>.md` (paste
it into the report), and failure cases in `results/errors/`. Each wrong lecture answer is
labelled `retrieval_miss` (answer not in the retrieved passages), `reader_error` (wrong span),
`false_no_answer` (wrongly said "not covered") or `false_answer` (answered an unanswerable
question). Samples use a fixed seed (13), so reruns score the same questions.
SQuAD v2 EM/F1 is computed with the official script's rules (`eval/metrics.py`); on 96
non-trivial predictions it matched Hugging Face `evaluate`'s `squad_v2` exactly.

To add a lecture to the test set, see [`data/lectures/README.md`](data/lectures/README.md).

**Baseline results** (default config: TextRank, BM25 top-5, RoBERTa-base-SQuAD2, null
threshold 0.0; laptop CPU):

| summarization (ROUGE F1, %) | method | R-1 | R-2 | R-Lsum |
|---|---|---|---|---|
| CNN/DailyMail test, 1,000 articles, k=3 | TextRank | 37.7 | 15.4 | 34.0 |
| CNN/DailyMail test, 1,000 articles, k=3 | Lead-3 | 39.8 | 17.2 | 36.2 |
| MIT 6.006 L1 (dev lecture), k=11 | TextRank | 36.2 | 9.6 | 34.2 |
| MIT 6.006 L1 (dev lecture), k=11 | Lead-11 | 13.6 | 0.6 | 13.6 |

| question answering (%) | n | EM | F1 | HasAns F1 | NoAns acc | recall@5 | timestamp ≤15 s |
|---|---|---|---|---|---|---|---|
| SQuAD 2.0 dev sample (reader only) | 500 | 80.8 | 83.7 | 85.1 | 82.4 | – | – |
| MIT 6.006 L1 (dev lecture, retrieve + read) | 25 | 76.0 | 81.4 | 76.7 | 100.0 | 90.0 | 81.2 |

The lecture rows come from a single dev lecture with draft annotations, so they are for
development only; final lecture numbers should come from the hand-annotated test lectures.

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
app/app.py        Gradio UI
eval/             run.py (harness), metrics.py, lecture_set.py, prepare.py, punctuation.py
configs/          default.yaml: every setting and which implementation to use
data/lectures/    our hand-made lecture test set (+ README on how to annotate)
results/          evaluation outputs (+ errors/ for error analysis)
tests/            pytest, one file per stage
CLAUDE.md         project rules, status and decision log
```

## Known limitations (current milestone)

- Auto-generated captions are re-punctuated automatically (adds ~30 s per hour-long
  lecture on CPU). The model misses ~40% of sentence ends, so some sentences stay long.
  Manual captions are preferred automatically and are never re-punctuated.
- The no-answer threshold is the model's default (0.0) and not yet calibrated on lectures.
- YouTube may block transcript requests from cloud servers; use paste or upload instead.
- Memory: the QA and punctuation models are ~0.5 GB and ~1.1 GB on disk. On an 8 GB laptop,
  loading the large punctuation model while the app was running crashed with "paging file is
  too small", so close the app before running big evaluations.
