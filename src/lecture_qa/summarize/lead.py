"""Lead-k baseline: the first k sentences. Strong on news, weak on lectures."""

from __future__ import annotations

from lecture_qa.registry import SUMMARIZERS
from lecture_qa.types import Sentence


@SUMMARIZERS.register("lead")
def lead(sentences: list[Sentence], k: int, **_params: object) -> list[Sentence]:
    """Return the first k sentences (other summarizer params are accepted and ignored)."""
    return list(sentences[:k])
