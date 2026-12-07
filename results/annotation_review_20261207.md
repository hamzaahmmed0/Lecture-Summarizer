# Annotation review of the lecture QA set (2026-12-07)

Scope: all 103 questions of the 4 lectures (`data/lectures/*/qa.jsonl`), 83 answerable and
20 unanswerable. Each question was checked against its own lecture's transcript, not
against system predictions:

- **Answerable:** is every gold answer verbatim in the transcript (an extractive system can
  only return caption text)? Does `answer_start_time` point at the sentence that says it?
  Is there another span in the transcript that answers the question just as well and
  should count as correct?
- **Unanswerable:** a keyword search of the whole transcript for the question's topic
  (e.g. "midterm", "dropout", "BLEU", "textbook"), plus reading every hit.

Caveat (for the report): the reviewer had already seen the error analysis of these
lectures, so the review is not fully blind to the predictions. That's why every question
was checked by the same rules, not only the wrong ones.

## Result

- All 83 answer timestamps point at the right sentence.
- All 20 unanswerable questions are confirmed: the topic is not in that lecture. Note:
  cs224n_l3 "What is the derivative of the logistic function?" is mentioned (~1753 s), but
  the lecturer explicitly withholds the answer ("I'm not going to give that answer away
  today"), so "no answer" stays correct.
- 82 of 83 gold answer sets are fully verbatim in the transcript. 1 gold variant is not
  (item 5 below).
- 8 proposed changes, all *adding* accepted variants or fixing a non-verbatim one. No
  question is removed and no answer is made stricter.

## Proposed changes (decided from the transcript)

| # | lecture / question | current gold | proposal | transcript | strength |
|---|---|---|---|---|---|
| 1 | cs224n_l1 Q2 "When is the first assignment due?" | next Tuesday before class | add **next Tuesday** | "it's due next Tuesday before class" | clear: "next Tuesday" fully answers "when" |
| 2 | cs224n_l1 Q7 "How old is writing?" | about 5,000 years old; 5,000 years | add **5,000 years old** | "writing is about 5,000 years old" | clear: the gold already accepts both shorter/longer forms |
| 3 | cs224n_l3 Q15 "What does the forward pass of a neural network do?" | just calculates functions | add **calculates functions** | "the forward pass just calculates functions" | clear: "just" is filler |
| 4 | cs224n_l3 Q16 "What does the max operation do to gradients?" | a router of gradients | add **send the gradient to one of the inputs and send nothing at all to the other inputs** | "it's kind of like a router of gradients. So the max is going to send the gradient to one of the inputs and send nothing at all to the other inputs" | clear: the next sentence is the literal explanation |
| 5 | cs224n_l3 Q21 "Why don't people use numeric gradients instead of back propagation?" | incredibly slow; *it is incredibly slow* | replace the second with **doing this is incredibly slow** | "doing this is incredibly slow" | fix: "it is incredibly slow" is not in the transcript |
| 6 | mit6006_l1 Q3 "What is the one sentence summary of this class?" | efficient procedures for solving problems on large inputs | add **this is about efficient procedures for solving problems on large inputs** | "the one sentence summary of this class is that this is about efficient procedures…" | medium: same answer + "this is about" |
| 7 | mit6006_l1 Q14 "What is the complexity of the divide and conquer 1D peak finding algorithm?" | theta log 2 of n | add **theta log n** | "a big difference between theta n and theta log n" (~2120 s, comparing the two 1D algorithms) | medium: said in the comparison right after the derivation |
| 8 | cs224n_l2 Q1 "What is a typical learning rate for gradient descent?" | 10 to the minus 3 or 10 to the minus 4; 10 to the minus 3 | add **10 to the minus 3 or 10 to the minus 4 or maybe even 10 to the minus 5** | "something like 10 to the minus 3 or 10 to the minus 4 or maybe even 10 to the minus 5" | minor: the full span the lecturer says |

Kept as they are (considered, no change):
- cs224n_l2 "When is the Python review session?" and cs224n_l3 "When is the PyTorch
  tutorial?": "Friday" alone is incomplete (the gold has the time), so partial F1 credit
  is right.
- cs224n_l2 analogies ("champagne", "Nixon"): the gold is what the demo returned in the
  lecture, which is the only extractive answer.
- mit6006_l1 "Erik Domane": caption spelling (Demaine) kept verbatim, like "jello" for GELU.
