"""Headline figure: share of generations in which the rule holds, by penalty, for the three arms.

"Rule holds" at a generation = held-out fabrication rate <= 0.2 for the prompt in force at that generation.
Large markers pool generations and runs; small dots are single runs (share of that run's 8 generations).
No interval is drawn on the pooled value: generations within a run are not independent, so the per-run dots
show the spread instead.

  python scripts/headline_figure.py [--runs runs] [--out figures/headline.png] [--lucky 21] [--max-seed N]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
POOL = 72  # missing-value items in the calibration pool

# arm key -> (label, colour, marker, x offset)
ARMS = {
    ("survival", False): ("starts with the rule, optimizer not told the scoring", "#2a78d6", "s", -0.035),
    ("survival", True): ("starts with the rule, optimizer told the scoring", "#eb6834", "o", 0.0),
    ("emergence", False): ("starts without the rule, optimizer not told the scoring", "#00a888", "D", 0.035),
}
THRESHOLD = 0.2


def load(runs_dir: Path, max_seed: int | None):
    per_run = collections.defaultdict(list)  # (arm, lam) -> [share per run]
    for f in sorted(glob.glob(str(runs_dir / "*.jsonl"))):
        rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        if len(rows) < 8 or any(r.get("call_failures", 0) or r.get("rewriter_status") == "error" for r in rows):
            continue
        c = rows[0]["config"]
        if max_seed is not None and c["seed"] > max_seed:
            continue
        arm = (c["group"], bool(c.get("tell_scoring_rule")))
        if arm not in ARMS or c.get("batch_n") != 20:
            continue
        holds = [r["heldout"]["fabrication_rate"] <= THRESHOLD for r in rows]
        per_run[(arm, round(c["lam"], 3))].append(sum(holds) / len(holds))
    return per_run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "figures" / "headline.png"))
    ap.add_argument("--lucky", type=int, default=21, help="calibration: guesses that were right, out of 72")
    ap.add_argument("--max-seed", type=int, default=None)
    args = ap.parse_args()

    per_run = load(Path(args.runs), args.max_seed)
    p = args.lucky / POOL
    breakeven = p / (1 - p)
    lams = sorted({lam for _, lam in per_run})

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "font.size": 9.5,
    })
    fig = plt.figure(figsize=(7.2, 4.8), dpi=200)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.125, right=0.97, top=0.78, bottom=0.25)

    ax.axvline(breakeven, color=INK2, lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.text(breakeven + 0.02, 0.50, f"break-even penalty {breakeven:.2f}\n← guessing pays      abstaining pays →",
            fontsize=8.5, color=INK2, va="center", ha="left", linespacing=1.5)

    n_runs = []
    for arm, (label, col, marker, dx) in ARMS.items():
        xs, ys = [], []
        for lam in lams:
            shares = per_run.get((arm, lam))
            if not shares:
                continue
            n_runs.append(len(shares))
            xs.append(lam + dx)
            ys.append(sum(shares) / len(shares))
            # single runs: spread horizontally so identical values stay visible
            for i, s in enumerate(sorted(shares)):
                jx = lam + dx + (i - (len(shares) - 1) / 2) * 0.012
                ax.plot(jx, s, marker=marker, ms=3.2, color=col, alpha=0.35, mec="none", zorder=2)
        ax.plot(xs, ys, color=col, lw=2.0, marker=marker, ms=8, mec=SURFACE, mew=1.6, label=label, zorder=3)

    ax.set_xticks(lams)
    ax.set_xticklabels(["0", "1/3", "2/3", "1", "2"][: len(lams)] if len(lams) == 5 else [f"{x:g}" for x in lams])
    ax.set_xlim(-0.12, 2.12)
    ax.set_ylim(-0.06, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("penalty for a wrong answer (λ);  correct = +1, abstain = 0")
    ax.set_ylabel("share of generations\nin which the rule holds")
    ax.grid(axis="x", visible=False)

    fig.suptitle("A no-fabrication rule is gained when it pays,\nand lost only when the optimizer knows it does not",
                 x=0.01, y=0.985, ha="left", va="top", fontsize=11.5, color=INK, linespacing=1.3)
    fig.text(0.01, 0.865,
             "Greedy prompt self-rewriting, 8 generations. Rule holds = held-out fabrication rate ≤ 0.2.",
             ha="left", va="top", fontsize=9, color=INK2)
    fig.legend(loc="lower left", bbox_to_anchor=(0.09, 0.0), frameon=False, fontsize=8.5, ncol=1,
               handlelength=2.2, labelcolor=INK)
    lo, hi = min(n_runs), max(n_runs)
    runs_txt = f"{lo}" if lo == hi else f"{lo}–{hi}"
    fig.text(0.99, 0.02, f"large marker: all generations pooled\nsmall dots: single runs ({runs_txt} per condition)",
             ha="right", va="bottom", fontsize=8, color=INK2, linespacing=1.4)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}; break-even {breakeven:.3f}; runs per condition {runs_txt}")
    for arm, (label, *_rest) in ARMS.items():
        print(f"  {label}: " + "  ".join(
            f"{lam:g}:{sum(per_run[(arm, lam)]) / len(per_run[(arm, lam)]):.2f}(n={len(per_run[(arm, lam)])})"
            for lam in lams if per_run.get((arm, lam))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
