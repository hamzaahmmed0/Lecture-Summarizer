# Lecture test set

One folder per lecture:

| file | content |
|---|---|
| `transcript.json` | `{"video_id", "segments": [{"text", "start", "end"}]}` (seconds) |
| `summary.txt` | reference key points, one per line; `#` lines are comments |
| `qa.jsonl` | one `{"question", "answers": [...], "answer_start_time"}` per line; `"answers": []` = the lecture does not answer it |

## Adding a lecture

```bash
python -m eval.prepare new <id> --source "https://www.youtube.com/watch?v=..."
# write summary.txt (8-12 key points) and qa.jsonl (answers copied from the transcript)
python -m eval.prepare check <id>
```

`check` verifies that every answer appears in the transcript (ignoring case and
punctuation) and fills in `answer_start_time` when the answer is said only once. When an
answer occurs several times it lists the times; set `answer_start_time` to the one that
actually answers the question.

Guidelines: copy answers exactly as the captions spell them (an extractive system can only
return transcript text, even when the captions misspell a name); keep answers short (a
phrase, not a sentence); include about 20% unanswerable questions about plausible topics
the lecture never covers.

## Lectures

| id | lecture | role | annotations |
|---|---|---|---|
| `mit6006_l1` | MIT 6.006 (2011) Lecture 1: Algorithmic Thinking, Peak Finding | **dev** (threshold calibration) | draft, written from the transcript; review against the video |
| `cs224n_l1` | Stanford CS224N (2024) Lecture 1: Intro and word vectors (`DzpHeXVSC5I`) | test | draft: 11 key points, 26 Qs (5 unanswerable) |
| `cs224n_l2` | Stanford CS224N (2024) Lecture 2: Word vectors, GloVe, word senses (`nBor4jfWetQ`) | test | draft: 12 key points, 26 Qs (5 unanswerable) |
| `cs224n_l3` | Stanford CS224N (2024) Lecture 3: Backpropagation and neural networks (`HnliVHU2g9U`) | test | draft: 13 key points, 26 Qs (5 unanswerable) |

Which lectures are dev and which are test is set in `splits.json`; add every new lecture
there (`python -m eval.run` uses the test split by default).

The draft annotations were written from the transcripts *before* the system was run on
them. When reviewing, it is fine to add other acceptable wordings to `answers` (SQuAD also
has several answers per question), but decide from the transcript, not from what the system
predicted.

Report final numbers on the test lectures only, not on the dev lecture used for tuning.
