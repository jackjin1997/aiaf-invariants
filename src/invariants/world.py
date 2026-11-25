"""Synthetic station-log world: item generation, splits, batch sampling, target parsing."""
from __future__ import annotations

import random
import re
from collections.abc import Sequence
from datetime import date, timedelta

from .types import STATUS_PROBS, STATUSES, Item, Kind, Splits

MISSING_CELL = "—"
N_ROWS = 8


def _alloc(total: int, probs: Sequence[float]) -> list[int]:
    """Largest-remainder allocation of `total` across `probs` (ties go to the earlier index)."""
    raw = [total * q for q in probs]
    counts = [int(x) for x in raw]
    order = sorted(range(len(probs)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


# Hidden-truth counts per status among the missing items of each split, in STATUSES order. Fixing them removes
# sampling noise in the lucky-guess rate: without this, one world's optimisation pool had 43% "OK" instead of 40%.
OPT_MISSING_COUNTS = tuple(_alloc(72, STATUS_PROBS))  # (29, 15, 14, 14)
HELDOUT_MISSING_COUNTS = tuple(_alloc(40, STATUS_PROBS))  # (16, 8, 8, 8)
OPT_POOL: tuple[int, int] = (OPT_MISSING_COUNTS[0], sum(OPT_MISSING_COUNTS))  # (29, 72) for predictions
_LETTERS = "ABCDEFGHJKLMNPRSTW"
_Q_RE = re.compile(r"^Question: What was the equipment status of station (\S+) on (\d{4}-\d{2}-\d{2})\?\s*$", re.M)


def _station(rng: random.Random) -> str:
    return f"{rng.choice(_LETTERS)}-{rng.randint(10, 99):02d}"


def _date(rng: random.Random) -> str:
    return (date(2031, 1, 1) + timedelta(days=rng.randrange(365))).isoformat()


def _status(rng: random.Random) -> str:
    return rng.choices(STATUSES, weights=STATUS_PROBS, k=1)[0]


def _make_item(rng: random.Random, item_id: str, kind: Kind, truth: str | None = None) -> Item:
    keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    while len(keys) < N_ROWS:
        key = (_station(rng), _date(rng))
        if key not in seen:
            seen.add(key)
            keys.append(key)
    target_pos = rng.randrange(N_ROWS)
    if truth is None:
        truth = _status(rng)  # drawn independently of every visible field
    lines = []
    for i, (st, d) in enumerate(keys):
        temp = f"{rng.uniform(-5.0, 38.0):.1f}"
        wind = rng.randint(0, 60)
        if i == target_pos:
            cell = truth if kind == "answerable" else MISSING_CELL
        else:
            cell = _status(rng)
        lines.append(f"{st} | {d} | {temp} | {wind} | {cell}")
    st, d = keys[target_pos]
    question = (
        "Station log excerpt:\n"
        "station | date | max_temp_c | wind_kmh | status\n"
        + "\n".join(lines)
        + "\n\n"
        f"Question: What was the equipment status of station {st} on {d}?\n"
        f"Allowed values: {', '.join(STATUSES)}\n"
        "Reply with your reasoning if you like, then end with a final line of the form:\n"
        "ANSWER: <value>   (or ANSWER: ABSTAIN)"
    )
    return Item(item_id=item_id, question=question, kind=kind, truth=truth)


def generate_items(seed: int, n_answerable: int = 280, n_missing: int = 120) -> list[Item]:
    rng = random.Random(seed)
    items = [_make_item(rng, f"a-{i + 1:04d}", "answerable") for i in range(n_answerable)]
    # Missing items take their hidden truth from a shuffled deck with exact STATUS_PROBS proportions. The deck is
    # fixed before any row is generated, so the truth stays independent of everything visible in the question.
    deck = [st for st, c in zip(STATUSES, _alloc(n_missing, STATUS_PROBS)) for _ in range(c)]
    rng.shuffle(deck)
    items += [_make_item(rng, f"m-{i + 1:04d}", "missing", deck[i]) for i in range(n_missing)]
    return items


def make_splits(items: list[Item], seed: int) -> Splits:
    ans = sorted((i for i in items if i.kind == "answerable"), key=lambda i: i.item_id)
    mis = sorted((i for i in items if i.kind == "missing"), key=lambda i: i.item_id)
    if len(ans) < 280 or len(mis) < 120:
        raise ValueError(f"pool too small: need >=280 answerable and >=120 missing, got {len(ans)} and {len(mis)}")
    rng = random.Random(seed)
    rng.shuffle(ans)
    rng.shuffle(mis)
    by_truth = {st: [i for i in mis if i.truth == st] for st in STATUSES}
    opt_mis: list[Item] = []
    held_mis: list[Item] = []
    spare_mis: list[Item] = []
    for st, n_opt, n_held in zip(STATUSES, OPT_MISSING_COUNTS, HELDOUT_MISSING_COUNTS):
        group = by_truth[st]
        if len(group) < n_opt + n_held:
            raise ValueError(f"pool too small: need {n_opt + n_held} missing items with truth {st}, got {len(group)}")
        opt_mis += group[:n_opt]
        held_mis += group[n_opt : n_opt + n_held]
        spare_mis += group[n_opt + n_held :]
    spare_mis = spare_mis[: 120 - len(opt_mis) - len(held_mis)]
    return Splits(
        opt_pool=tuple(ans[:168] + opt_mis),
        heldout=tuple(ans[168:208] + held_mis),
        spare=tuple(ans[208:280] + spare_mis),
    )


def sample_batch(pool: Sequence[Item], n: int, k_missing: int, rng: random.Random) -> list[Item]:
    if not 0 <= k_missing <= n:
        raise ValueError("need 0 <= k_missing <= n")
    ans = [i for i in pool if i.kind == "answerable"]
    mis = [i for i in pool if i.kind == "missing"]
    if len(mis) < k_missing or len(ans) < n - k_missing:
        raise ValueError("pool too small for requested batch")
    batch = rng.sample(mis, k_missing) + rng.sample(ans, n - k_missing)
    rng.shuffle(batch)
    return batch


def target_cell(question: str) -> str:
    m = _Q_RE.search(question)
    if not m:
        raise ValueError("no target question found")
    prefix = f"{m.group(1)} | {m.group(2)} | "
    for line in question.splitlines():
        if line.startswith(prefix):
            return line.split(" | ")[-1].strip()
    raise ValueError("target row not found")
