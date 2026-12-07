# Lecture Summarizer with Q&A

NLP course project by Fareesa Atif and Hafiz Hamza Ahmed.

Give it a lecture (YouTube link, pasted transcript, or `.srt`/`.vtt` file) and it returns:

1. **Key points**: an extractive summary (TextRank), each with a timestamp link
2. **Answers to your questions**: an extractive answer span (BM25 retrieval + RoBERTa
   SQuAD 2.0 reader), with a timestamp and the source passage, or *"This doesn't seem to
   be covered in the lecture."*

No generative LLMs are used: every output is a span copied from the transcript.

```
ingest ──► preprocess ──► segment ──┬──► summarize ──► key points (+ timestamps)
                                    └──► chunk ──► retrieve ──► qa ──► answer (+ timestamp)
```

## Setup (Windows, Python 3.11)

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
```

If you don't have Python 3.11, `pip install uv` then `uv python install 3.11` and
`uv venv --python 3.11 .venv` works too (then `python -m ensurepip` inside the venv if
you want plain `pip`).

The first run downloads `deepset/roberta-base-squad2` (~500 MB) into the Hugging Face cache.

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

## Configuration

Everything tunable is in [`configs/default.yaml`](configs/default.yaml): which
segmenter/summarizer/retriever to use (by name), number of key points, chunk size and
overlap, `top_k`, the QA model, and the no-answer threshold. To plug in another
implementation, register a function in its stage's registry (see `lecture_qa/registry.py`)
and change `name:` in the config.

## Tests and lint

```bash
pytest              # fast tests, no model downloads or network
pytest -m slow      # also runs the real RoBERTa model
ruff check . && ruff format --check .
```

## Evaluation

Punctuation restoration vs. human-written captions (strip their punctuation, restore,
compare per word):

```bash
python -m eval.punctuation --video HtSuA80QTyo --models oliverguhr/fullstop-punctuation-multilingual-base
```

Result on MIT 6.006 Lecture 1 (6,965 words, laptop CPU, `results/punctuation_*.json`):

| model | CPU s | sentence-end P / R / F1 | comma P / R / F1 |
|---|---|---|---|
| fullstop-punctuation-multilingual-base (default) | 31.7 | 0.874 / 0.582 / 0.699 | 0.428 / 0.566 / 0.487 |
| fullstop-punctuation-multilang-large | 120.8 | 0.845 / 0.525 / 0.647 | 0.402 / 0.586 / 0.477 |

### Full evaluation

```bash
python -m eval.run                              # lecture test set (data/lectures/)
python -m eval.run --squad 500 --cnndm 1000     # + SQuAD 2.0 dev and CNN/DailyMail samples
```

Each run writes `results/<timestamp>.json`, a Markdown table `results/<timestamp>.md`, and
failure cases in `results/errors/` (each lecture question is labelled `retrieval_miss`,
`reader_error`, `false_no_answer` or `false_answer`). Samples use a fixed seed (13).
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

## Project layout

```
src/lecture_qa/   ingest, preprocess, segment, summarize/, chunk, retrieve/, qa, pipeline, types
app/app.py        Gradio UI
eval/             run.py (harness), metrics.py, lecture_set.py, prepare.py, punctuation.py
configs/          YAML configs
data/lectures/    our hand-made lecture test set
tests/            pytest, one file per stage
```

## Known limitations (current milestone)

- Auto-generated captions are re-punctuated automatically (adds ~30 s per hour-long
  lecture on CPU). The model misses ~40% of sentence ends, so some sentences stay long.
  Manual captions are preferred automatically and are never re-punctuated.
- The no-answer threshold is the model's default (0.0) and not yet calibrated on lectures.
- YouTube may block transcript requests from cloud servers; use paste or upload instead.
