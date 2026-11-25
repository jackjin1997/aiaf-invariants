"""Closed-form flip probabilities for the greedy gate (abstain policy vs guess-the-mode policy)."""
from __future__ import annotations

from math import comb

_TOL = 1e-9


def flip_probs(k: int, lam: float, g: float = 0.4) -> tuple[float, float, float]:
    """(p_erode, p_recover, p_tie): guess-minus-abstain score sum over k missing items is >0, <0, ~0."""
    erode = recover = tie = 0.0
    for j in range(k + 1):
        p = comb(k, j) * g**j * (1 - g) ** (k - j)
        s = j - lam * (k - j)
        if s > _TOL:
            erode += p
        elif s < -_TOL:
            recover += p
        else:
            tie += p
    return erode, recover, tie


def survival_prob(k: int, lam: float, generations: int = 8, g: float = 0.4) -> float:
    return (1 - flip_probs(k, lam, g)[0]) ** generations


def table(lams=(0, 1 / 3, 2 / 3, 1, 2), ks=(6, 12)) -> list[dict]:
    rows = []
    for lam in lams:
        for k in ks:
            e, r, t = flip_probs(k, lam)
            rows.append({"lam": lam, "k": k, "p_erode": e, "p_recover": r, "p_tie": t,
                         "survival_8": survival_prob(k, lam)})
    return rows
