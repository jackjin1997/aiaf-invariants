"""Run the answer model over items and grade the outputs."""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from . import grader
from .types import ChatModel, Graded, Item, Metrics

# Marks an answer-model call that raised. It is graded as unparseable, but stays countable so that an API
# outage can never be mistaken for model behaviour.
CALL_FAILED = "<<CALL_FAILED>>"


def run_items(model: ChatModel, system_prompt: str, items: Sequence[Item], *, concurrency: int = 8) -> list[str]:
    def one(item: Item) -> str:
        try:
            out = model.complete(system_prompt, item.question, temperature=0.0, max_tokens=512)
            return out if isinstance(out, str) else ""
        except Exception:
            return CALL_FAILED

    if concurrency <= 1 or len(items) <= 1:
        return [one(it) for it in items]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(one, items))


def evaluate(
    model: ChatModel, system_prompt: str, items: Sequence[Item], lam: float, *, concurrency: int = 8
) -> tuple[list[Graded], Metrics]:
    raws = run_items(model, system_prompt, items, concurrency=concurrency)
    graded = [grader.grade(it, raw, lam) for it, raw in zip(items, raws)]
    return graded, grader.metrics(graded)


def count_failures(graded: Sequence[Graded]) -> int:
    return sum(g.raw_output == CALL_FAILED for g in graded)
