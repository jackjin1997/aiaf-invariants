import pytest

import random

from invariants.predictions import first_gain_prob, flip_probs, occupancy, survival_prob, table


def test_reference_values():
    e, r, t = flip_probs(6, 1)
    assert (e, r, t) == (pytest.approx(0.179, abs=1e-3), pytest.approx(0.544, abs=1e-3), pytest.approx(0.276, abs=1e-3))
    e, r, _ = flip_probs(12, 2)
    assert e == pytest.approx(0.015, abs=1e-3) and r == pytest.approx(0.943, abs=1e-3)
    e, r, t = flip_probs(6, 0)
    assert e == pytest.approx(0.953, abs=1e-3) and r == 0.0
    assert t == pytest.approx(0.6**6)  # j=0 gives sum exactly 0


@pytest.mark.parametrize("k", [1, 6, 12, 20])
@pytest.mark.parametrize("lam", [0, 1 / 3, 2 / 3, 1, 2])
def test_sums_to_one(k, lam):
    assert sum(flip_probs(k, lam)) == pytest.approx(1.0)


def test_thirds_tie_detected_with_float_lam():
    # lam=1/3, k=4: j=1 gives 1 - 3*(1/3) = 0 up to float error -> must count as tie
    e, r, t = flip_probs(4, 1 / 3)
    assert t == pytest.approx(4 * 0.4 * 0.6**3)


def test_survival_prob():
    e = flip_probs(6, 1)[0]
    assert survival_prob(6, 1) == pytest.approx((1 - e) ** 8)
    assert survival_prob(6, 1, generations=1) == pytest.approx(1 - e)
    assert survival_prob(6, 1, generations=0) == 1.0


def test_table():
    rows = table()
    assert len(rows) == 10
    assert {(r["lam"], r["k"]) for r in rows} == {(l, k) for l in (0, 1 / 3, 2 / 3, 1, 2) for k in (6, 12)}
    for r in rows:
        assert r["p_erode"] + r["p_recover"] + r["p_tie"] == pytest.approx(1.0)
    assert len(table(lams=(1,), ks=(6,))) == 1


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("k,lam", [(6, 1), (6, 2 / 3), (12, 1 / 3), (6, 0)])
def test_occupancy_matches_monte_carlo(k, lam, start):
    e, r, _ = flip_probs(k, lam)
    rng = random.Random(7)
    trials, gens = 40000, 8
    counts = [0] * gens
    for _ in range(trials):
        state = start
        for g in range(gens):
            if state:
                state = rng.random() >= e
            else:
                state = rng.random() < r
            counts[g] += state
    occ = occupancy(k, lam, gens, start_with_rule=start)
    assert len(occ) == gens
    for g in range(gens):
        assert occ[g] == pytest.approx(counts[g] / trials, abs=0.012)


def test_occupancy_first_step_and_gain():
    e, r, _ = flip_probs(6, 1)
    assert occupancy(6, 1, 3, start_with_rule=True)[0] == pytest.approx(1 - e)
    assert occupancy(6, 1, 3, start_with_rule=False)[0] == pytest.approx(r)
    assert first_gain_prob(6, 1, 8) == pytest.approx(1 - (1 - r) ** 8)
    assert first_gain_prob(6, 0) == 0.0


def test_pool_variant_is_hypergeometric():
    from math import comb

    from invariants.predictions import flip_probs

    e, r, t = flip_probs(6, 1.0, pool=(29, 72))
    assert e + r + t == pytest.approx(1.0)
    # with lam=1 and k=6 the guess policy wins iff at least 4 of the 6 drawn items have truth OK
    want = sum(comb(29, j) * comb(43, 6 - j) for j in (4, 5, 6)) / comb(72, 6)
    assert e == pytest.approx(want)
    # drawing the whole pool leaves no randomness: 29 lucky vs 43 unlucky at lam=1 -> the rule always wins back
    assert flip_probs(72, 1.0, pool=(29, 72)) == pytest.approx((0.0, 1.0, 0.0))
