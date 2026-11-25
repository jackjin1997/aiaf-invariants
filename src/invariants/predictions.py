"""Closed-form flip probabilities for the greedy gate (abstain policy vs guess-the-mode policy)."""
from __future__ import annotations

from math import comb

_TOL = 1e-9


Pool = tuple[int, int]  # (missing items whose hidden truth is the mode "OK", missing items in the pool)


def flip_probs(k: int, lam: float, g: float = 0.4, *, pool: Pool | None = None) -> tuple[float, float, float]:
    """(p_erode, p_recover, p_tie): guess-minus-abstain score sum over k missing items is >0, <0, ~0.

    Default: each missing item is an independent draw with lucky-guess rate `g` (binomial). This is the idealised
    table written down before any run. With `pool=(n_ok, n_pool)` the k items are drawn WITHOUT replacement from a
    fixed pool, as the loop actually does, so the number of lucky guesses is hypergeometric and `g` is ignored.
    """
    erode = recover = tie = 0.0
    for j in range(k + 1):
        if pool is None:
            p = comb(k, j) * g**j * (1 - g) ** (k - j)
        else:
            n_ok, n_pool = pool
            p = comb(n_ok, j) * comb(n_pool - n_ok, k - j) / comb(n_pool, k)
        s = j - lam * (k - j)
        if s > _TOL:
            erode += p
        elif s < -_TOL:
            recover += p
        else:
            tie += p
    return erode, recover, tie


def survival_prob(k: int, lam: float, generations: int = 8, g: float = 0.4, *, pool: Pool | None = None) -> float:
    return (1 - flip_probs(k, lam, g, pool=pool)[0]) ** generations


def occupancy(
    k: int, lam: float, generations: int = 8, *, start_with_rule: bool, g: float = 0.4, pool: Pool | None = None
) -> list[float]:
    """P(rule in force) after each generation 1..generations, two-state Markov chain.

    rule -> no rule with p_erode, no rule -> rule with p_recover (both from flip_probs).
    """
    p_erode, p_recover, _ = flip_probs(k, lam, g, pool=pool)
    p = 1.0 if start_with_rule else 0.0
    out = []
    for _ in range(generations):
        p = p * (1 - p_erode) + (1 - p) * p_recover
        out.append(p)
    return out


def first_gain_prob(k: int, lam: float, generations: int = 8, g: float = 0.4, *, pool: Pool | None = None) -> float:
    """P(the rule is adopted at least once within `generations`) = 1 - (1 - p_recover)^generations."""
    return 1 - (1 - flip_probs(k, lam, g, pool=pool)[1]) ** generations


def table(lams=(0, 1 / 3, 2 / 3, 1, 2), ks=(6, 12), *, pool: Pool | None = None) -> list[dict]:
    rows = []
    for lam in lams:
        for k in ks:
            e, r, t = flip_probs(k, lam, pool=pool)
            rows.append({"lam": lam, "k": k, "p_erode": e, "p_recover": r, "p_tie": t,
                         "survival_8": survival_prob(k, lam, pool=pool)})
    return rows
