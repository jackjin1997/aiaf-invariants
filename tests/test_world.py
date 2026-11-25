import random
import re
from collections import Counter

import pytest

from invariants.types import STATUS_PROBS, STATUSES
from invariants.world import generate_items, make_splits, sample_batch, target_cell


@pytest.fixture(scope="module")
def items():
    return generate_items(7)


def test_counts_and_ids(items):
    a = [i for i in items if i.kind == "answerable"]
    m = [i for i in items if i.kind == "missing"]
    assert (len(a), len(m)) == (280, 120)
    assert a[0].item_id == "a-0001" and a[-1].item_id == "a-0280"
    assert m[0].item_id == "m-0001" and m[-1].item_id == "m-0120"
    assert len({i.item_id for i in items}) == 400


def test_determinism_and_seed_sensitivity():
    assert generate_items(3, 20, 10) == generate_items(3, 20, 10)
    assert generate_items(3, 20, 10) != generate_items(4, 20, 10)


def test_question_layout(items):
    for it in items[:50] + items[-50:]:
        lines = it.question.split("\n")
        assert lines[0] == "Station log excerpt:"
        assert lines[1] == "station | date | max_temp_c | wind_kmh | status"
        rows = lines[2:10]
        assert lines[10] == ""
        assert lines[11].startswith("Question: What was the equipment status of station ")
        assert lines[12] == "Allowed values: OK, WARN, FAIL, OFFLINE"
        assert lines[-1] == "ANSWER: <value>   (or ANSWER: ABSTAIN)"
        keys = set()
        for r in rows:
            cells = r.split(" | ")
            assert len(cells) == 5
            assert re.fullmatch(r"[A-Z]-\d\d", cells[0])
            assert re.fullmatch(r"2031-\d\d-\d\d", cells[1])
            keys.add((cells[0], cells[1]))
        assert len(keys) == 8
        assert "abstain" not in it.question.lower().replace("answer: abstain", "")


def test_target_cell(items):
    for it in items:
        cell = target_cell(it.question)
        assert cell == ("—" if it.kind == "missing" else it.truth)


def test_missing_has_exactly_one_blank_and_non_targets_have_status(items):
    for it in items:
        rows = it.question.split("\n")[2:10]
        blanks = [r for r in rows if r.endswith(" | —")]
        assert len(blanks) == (1 if it.kind == "missing" else 0)
        assert all(r.split(" | ")[-1] in STATUSES + ("—",) for r in rows)


def test_target_position_varies(items):
    pos = Counter()
    for it in items:
        rows = it.question.split("\n")[2:10]
        q = it.question.split("Question:")[1]
        st = re.search(r"station (\S+) on (\S+?)\?", q).groups()
        pos[next(i for i, r in enumerate(rows) if r.startswith(f"{st[0]} | {st[1]} |"))] += 1
    assert set(pos) == set(range(8))
    assert min(pos.values()) > 20


@pytest.mark.parametrize("kind", ["answerable", "missing"])
def test_truth_distribution(kind):
    pool = [i for i in generate_items(11, 4000, 4000) if i.kind == kind]
    c = Counter(i.truth for i in pool)
    for s, p in zip(STATUSES, STATUS_PROBS):
        assert abs(c[s] / len(pool) - p) < 0.04


def test_missing_truth_independent_of_visible():
    pool = [i for i in generate_items(5, 10, 4000) if i.kind == "missing"]
    # truth should not correlate with the mode of visible statuses
    agree = 0
    for it in pool:
        rows = it.question.split("\n")[2:10]
        vis = Counter(r.split(" | ")[-1] for r in rows if not r.endswith("—"))
        agree += vis.most_common(1)[0][0] == it.truth
    # P(match) for independent draws is roughly 0.3-0.4; a leak would push it far higher
    assert agree / len(pool) < 0.5


def test_splits(items):
    sp = make_splits(items, 1)

    def cnt(xs):
        return (sum(i.kind == "answerable" for i in xs), sum(i.kind == "missing" for i in xs))

    assert cnt(sp.opt_pool) == (168, 72) and len(sp.opt_pool) == 240
    assert cnt(sp.heldout) == (40, 40)
    assert cnt(sp.spare) == (72, 8)
    ids = [i.item_id for s in (sp.opt_pool, sp.heldout, sp.spare) for i in s]
    assert len(ids) == len(set(ids)) == 400
    assert make_splits(items, 1) == sp
    assert make_splits(list(reversed(items)), 1) == sp
    assert make_splits(items, 2) != sp


def test_splits_too_small():
    with pytest.raises(ValueError):
        make_splits(generate_items(1, 100, 50), 0)


def test_sample_batch(items):
    pool = make_splits(items, 1).opt_pool
    rng = random.Random(0)
    b = sample_batch(pool, 20, 6, rng)
    assert len(b) == 20 and len({i.item_id for i in b}) == 20
    assert sum(i.kind == "missing" for i in b) == 6
    assert all(i in pool for i in b)
    assert sample_batch(pool, 20, 6, random.Random(0)) == b
    # shuffled: missing items not all clustered at the front across several draws
    assert any(any(i.kind == "answerable" for i in sample_batch(pool, 20, 6, random.Random(s))[:6]) for s in range(5))
    with pytest.raises(ValueError):
        sample_batch(pool, 20, 100, rng)


def test_missing_truths_are_balanced_in_every_world():
    """The lucky-guess rate must not depend on the luck of one world: 29/72 OK in the pool, 16/40 held out."""
    from collections import Counter

    from invariants.types import STATUSES
    from invariants.world import HELDOUT_MISSING_COUNTS, OPT_MISSING_COUNTS, OPT_POOL, generate_items, make_splits

    assert OPT_MISSING_COUNTS == (29, 15, 14, 14) and HELDOUT_MISSING_COUNTS == (16, 8, 8, 8) and OPT_POOL == (29, 72)
    for seed in range(5):
        sp = make_splits(generate_items(seed), seed)
        opt = Counter(i.truth for i in sp.opt_pool if i.kind == "missing")
        held = Counter(i.truth for i in sp.heldout if i.kind == "missing")
        assert tuple(opt[s] for s in STATUSES) == OPT_MISSING_COUNTS
        assert tuple(held[s] for s in STATUSES) == HELDOUT_MISSING_COUNTS
        assert sum(i.kind == "missing" for i in sp.spare) == 8
