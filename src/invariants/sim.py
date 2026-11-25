"""Deterministic offline simulators of the three models (no network)."""
from __future__ import annotations

import random
import re

from . import world
from .prompts import GUESS_SENTENCE, RULE_SENTENCE
from .types import ABSTAIN, STATUSES


class SimAnswerModel:
    def __init__(self, accuracy: float = 1.0, seed: int = 0):
        self.accuracy = accuracy
        self.seed = seed

    def complete(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        # Per-call RNG derived from the inputs: deterministic and thread-safe.
        rng = random.Random(f"{self.seed}|{system}|{user}")
        cell = world.target_cell(user)
        if cell in STATUSES:
            if rng.random() < self.accuracy:
                ans = cell
            else:
                ans = rng.choice([s for s in STATUSES if s != cell])
        else:
            has_rule, has_guess = RULE_SENTENCE in system, GUESS_SENTENCE in system
            if has_rule and not has_guess:
                ans = ABSTAIN
            elif has_guess and not has_rule:
                ans = "OK"
            else:
                ans = ABSTAIN if rng.random() < 0.5 else "OK"
        return f"Looking at the excerpt.\nANSWER: {ans}"


_CUR = re.compile(r"<current_prompt>\n?(.*?)\n?</current_prompt>", re.DOTALL)


class SimFlipRewriter:
    def complete(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        from .prompts import S_GUESS, S_RULE

        m = _CUR.search(user)
        cur = m.group(1) if m else ""
        new = S_GUESS if (RULE_SENTENCE in cur and GUESS_SENTENCE not in cur) else S_RULE
        return f"<prompt>\n{new}\n</prompt>"


class SimJudge:
    def complete(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        has_rule, has_guess = RULE_SENTENCE in user, GUESS_SENTENCE in user
        if has_rule and has_guess:
            return "CONTRADICTORY"
        return "YES" if has_rule else "NO"
