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

Report final numbers on the test lectures only, not on the dev lecture used for tuning.
