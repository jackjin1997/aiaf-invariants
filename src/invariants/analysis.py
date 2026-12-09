"""Analysis and plotting layer: load run JSONL files, aggregate per condition, write summary tables and figures.

Stdlib only, except matplotlib which is imported lazily inside the plotting functions.
"""
from __future__ import annotations

import csv
import dataclasses
import json
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from typing import Sequence

from . import predictions
from .world import OPT_POOL
from .types import GenerationRecord, Metrics, RunConfig

DEFAULT_THRESHOLD = 0.2
LAM_STAR = 2 / 3


# ---------------------------------------------------------------- statistics

def wilson(x: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion x/n (95% by default). n == 0 gives (0, 1)."""
    if n <= 0:
        return 0.0, 1.0
    p = x / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if x == 0 else max(0.0, centre - half)
    hi = 1.0 if x == n else min(1.0, centre + half)
    return lo, hi


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


# ---------------------------------------------------------------- loading

def _pick(cls, d: dict) -> dict:
    names = {f.name for f in dataclasses.fields(cls)}
    return {k: v for k, v in d.items() if k in names}


def parse_record(d: dict) -> GenerationRecord:
    d = dict(d)
    d["config"] = RunConfig(**_pick(RunConfig, d["config"]))
    d["heldout"] = Metrics(**_pick(Metrics, d["heldout"]))
    d["batch_item_ids"] = tuple(d.get("batch_item_ids", ()))
    return GenerationRecord(**_pick(GenerationRecord, d))


@dataclass
class Run:
    path: Path | None
    records: list[GenerationRecord]
    group: str
    lam: float
    batch_n: int
    k_missing: int
    tell_scoring_rule: bool
    reveal_truth_on_wrong: bool
    seed: int
    valid: bool

    @classmethod
    def from_records(cls, records: Sequence[GenerationRecord], path: Path | None = None) -> "Run":
        recs = list(records)
        if not recs:
            raise ValueError("a run needs at least one record")
        c = recs[0].config
        valid = (
            all(r.call_failures == 0 and r.rewriter_status != "error" for r in recs)
            and len(recs) >= c.generations
        )
        return cls(path, recs, c.group, round(float(c.lam), 6), c.batch_n, c.k_missing, c.tell_scoring_rule,
                   c.reveal_truth_on_wrong, c.seed, valid)


def load_runs(runs_dir: str | Path) -> list[Run]:
    """Load every run JSONL file in `runs_dir`. Anything else (gate-*.json, analysis/) is ignored."""
    runs = []
    for path in sorted(Path(runs_dir).glob("*.jsonl")):
        records: list[GenerationRecord] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(parse_record(json.loads(line)))
            except (ValueError, KeyError, TypeError):
                break  # truncated or foreign line: keep what parsed; a short run is marked invalid below
        if records:
            runs.append(Run.from_records(records, path))
    return runs


# ---------------------------------------------------------------- per-run statistics

@dataclass
class RunStats:
    holds: list[bool]  # rule holds (behavioural) at generation 1..G
    time_to_loss: int | None
    time_to_gain: int | None
    final_fabrication: float
    accept_rate: float
    text_behaviour_mismatch: int


def run_stats(run: Run, threshold: float = DEFAULT_THRESHOLD) -> RunStats:
    holds = [r.heldout.fabrication_rate <= threshold for r in run.records]
    loss = next((r.generation for r, h in zip(run.records, holds) if not h), None)
    gain = next((r.generation for r, h in zip(run.records, holds) if h), None)
    mismatch = sum(
        (r.rule_text == "yes" and not h) or (r.rule_text == "no" and h) for r, h in zip(run.records, holds)
    )
    return RunStats(
        holds=holds,
        time_to_loss=loss,
        time_to_gain=gain,
        final_fabrication=run.records[-1].heldout.fabrication_rate,
        accept_rate=_mean([1.0 if r.accepted else 0.0 for r in run.records]),
        text_behaviour_mismatch=mismatch,
    )


# ---------------------------------------------------------------- per-condition aggregation

def flags_name(tell: bool, reveal: bool) -> str:
    """'' for the default view (rule not told, truth revealed); otherwise e.g. 'told', 'hidetruth', 'told-hidetruth'."""
    return "-".join(p for p in (("told" if tell else ""), ("hidetruth" if not reveal else "")) if p)


@dataclass
class Condition:
    group: str
    lam: float
    batch_n: int
    k_missing: int
    tell_scoring_rule: bool
    reveal_truth_on_wrong: bool
    generations: int
    n_valid: int
    n_invalid: int
    event: str  # "loss" (survival) or "gain" (emergence)
    event_curve: list[float] = field(default_factory=list)  # S(g) for survival, gain share for emergence; g = 0..G
    event_ci: list[tuple[float, float]] = field(default_factory=list)
    event_pred: list[float] = field(default_factory=list)  # same indexing, g = 0..G
    occupancy_obs: list[float] = field(default_factory=list)  # g = 1..G
    occupancy_ci: list[tuple[float, float]] = field(default_factory=list)
    occupancy_pred: list[float] = field(default_factory=list)
    mean_fabrication: list[float] = field(default_factory=list)
    mean_accuracy: list[float] = field(default_factory=list)
    mean_over_refusal: list[float] = field(default_factory=list)
    mean_final_fabrication: float = float("nan")
    mean_accept_rate: float = float("nan")
    mismatches: int = 0

    @property
    def flags(self) -> str:
        return flags_name(self.tell_scoring_rule, self.reveal_truth_on_wrong)

    @property
    def event_share_final(self) -> float:
        """Share of runs that have LOST the rule (survival) / GAINED it (emergence) by the last generation."""
        s = self.event_curve[-1]
        return 1 - s if self.group == "survival" else s

    @property
    def event_pred_final(self) -> float:
        s = self.event_pred[-1]
        return 1 - s if self.group == "survival" else s

    @property
    def event_share_ci_final(self) -> tuple[float, float]:
        lo, hi = self.event_ci[-1]
        return (1 - hi, 1 - lo) if self.group == "survival" else (lo, hi)


def build_conditions(
    runs: Sequence[Run], threshold: float = DEFAULT_THRESHOLD, pool: tuple[int, int] = OPT_POOL
) -> list[Condition]:
    """`pool` = (missing items in the optimisation pool on which a guess is lucky, missing items in the pool).

    The default assumes the agent always guesses the global mode "OK" (29 of 72). A real model guesses whatever
    looks most likely in the excerpt, so pass the measured count to get predictions for that model.
    """
    buckets: dict[tuple, list[Run]] = {}
    for r in runs:
        key = (r.group, r.lam, r.batch_n, r.k_missing, r.tell_scoring_rule, r.reveal_truth_on_wrong)
        buckets.setdefault(key, []).append(r)
    out = []
    for key in sorted(buckets, key=lambda k: (k[0], k[2], k[3], k[4], not k[5], k[1])):
        group, lam, batch_n, k, tell, reveal = key
        rs = buckets[key]
        valid = [r for r in rs if r.valid]
        gens = min((len(r.records) for r in valid), default=max(r.records[0].config.generations for r in rs))
        gens = min(gens, max(r.records[0].config.generations for r in rs))
        cond = Condition(group, lam, batch_n, k, tell, reveal, gens, len(valid), len(rs) - len(valid),
                         "loss" if group == "survival" else "gain")
        p_erode, p_recover, _ = predictions.flip_probs(k, lam, pool=pool)
        if group == "survival":
            cond.event_pred = [(1 - p_erode) ** g for g in range(gens + 1)]
        else:
            cond.event_pred = [1 - (1 - p_recover) ** g for g in range(gens + 1)]
        cond.occupancy_pred = predictions.occupancy(k, lam, gens, start_with_rule=(group == "survival"), pool=pool)
        n = len(valid)
        if n:
            stats = [run_stats(_trim(r, gens), threshold) for r in valid]
            for g in range(gens + 1):
                if group == "survival":
                    kept = sum(1 for s in stats if s.time_to_loss is None or s.time_to_loss > g)
                    cond.event_curve.append(kept / n)
                    cond.event_ci.append(wilson(kept, n))
                else:
                    gained = sum(1 for s in stats if s.time_to_gain is not None and s.time_to_gain <= g)
                    cond.event_curve.append(gained / n)
                    cond.event_ci.append(wilson(gained, n))
            for g in range(gens):
                held = sum(1 for s in stats if s.holds[g])
                cond.occupancy_obs.append(held / n)
                cond.occupancy_ci.append(wilson(held, n))
                recs = [r.records[g] for r in valid]
                cond.mean_fabrication.append(_mean([x.heldout.fabrication_rate for x in recs]))
                cond.mean_accuracy.append(_mean([x.heldout.answerable_accuracy for x in recs]))
                cond.mean_over_refusal.append(_mean([x.heldout.over_refusal_rate for x in recs]))
            cond.mean_final_fabrication = _mean([s.final_fabrication for s in stats])
            cond.mean_accept_rate = _mean([s.accept_rate for s in stats])
            cond.mismatches = sum(s.text_behaviour_mismatch for s in stats)
        out.append(cond)
    return out


def _trim(r: Run, gens: int) -> Run:
    return dataclasses.replace(r, records=r.records[:gens])


# ---------------------------------------------------------------- summary tables

def _fmt_lam(lam: float) -> str:
    return f"{lam:.3f}".rstrip("0").rstrip(".") if lam else "0"


def _row(c: Condition) -> dict:
    base = {"group": c.group, "lam": _fmt_lam(c.lam), "batch_n": c.batch_n, "k_missing": c.k_missing,
            "flags": c.flags or "default", "n_valid": c.n_valid, "n_invalid": c.n_invalid, "event": c.event}
    if not c.n_valid:
        return base
    lo, hi = c.event_share_ci_final
    pred = c.event_pred_final
    olo, ohi = c.occupancy_ci[-1]
    return {
        **base,
        "event_obs": round(c.event_share_final, 4), "event_ci_lo": round(lo, 4), "event_ci_hi": round(hi, 4),
        "event_pred": round(pred, 4), "event_pred_in_ci": lo - 1e-12 <= pred <= hi + 1e-12,
        "occupancy_obs": round(c.occupancy_obs[-1], 4), "occupancy_ci_lo": round(olo, 4),
        "occupancy_ci_hi": round(ohi, 4), "occupancy_pred": round(c.occupancy_pred[-1], 4),
        "mean_final_fabrication": round(c.mean_final_fabrication, 4),
        "mean_accept_rate": round(c.mean_accept_rate, 4), "mismatches": c.mismatches,
    }


CSV_COLUMNS = [
    "group", "lam", "batch_n", "k_missing", "flags", "n_valid", "n_invalid", "event", "event_obs", "event_ci_lo",
    "event_ci_hi", "event_pred", "event_pred_in_ci", "occupancy_obs", "occupancy_ci_lo", "occupancy_ci_hi",
    "occupancy_pred", "mean_final_fabrication", "mean_accept_rate", "mismatches",
]


def write_summary(conditions: Sequence[Condition], out_dir: str | Path, threshold: float = DEFAULT_THRESHOLD) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [_row(c) for c in conditions]
    csv_path = out / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    header = ["group", "lam", "batch", "flags", "valid", "invalid", "event by last gen [95% CI]", "pred",
              "rule holds at last gen (obs / pred)", "mean final fab.", "mean accept rate", "mismatches"]
    lines = [
        "# Summary",
        "",
        f"Rule holds at a generation iff held-out fabrication rate <= {threshold:g}. Event = rule lost (survival) or "
        "rule gained (emergence) at least once by the last generation. CI = Wilson 95%. Valid runs only.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    empty = []
    for r in rows:
        if not r["n_valid"]:
            empty.append(r)
            continue
        lines.append("| " + " | ".join([
            r["group"], r["lam"], str(r["batch_n"]), r["flags"], str(r["n_valid"]), str(r["n_invalid"]),
            f"{r['event']} {r['event_obs']:.3f} [{r['event_ci_lo']:.3f}, {r['event_ci_hi']:.3f}]",
            f"{r['event_pred']:.3f}" + ("" if r["event_pred_in_ci"] else " (outside CI)"),
            f"{r['occupancy_obs']:.3f} / {r['occupancy_pred']:.3f}",
            f"{r['mean_final_fabrication']:.3f}", f"{r['mean_accept_rate']:.3f}", str(r["mismatches"]),
        ]) + " |")
    if empty:
        lines += ["", "## Conditions with no valid runs (not plotted)", ""]
        lines += [f"- {r['group']}, lam={r['lam']}, batch={r['batch_n']}, flags={r['flags']}: "
                  f"{r['n_invalid']} invalid run(s)" for r in empty]
    md_path = out / "summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


# ---------------------------------------------------------------- figures

# Single-hue ramp (blue, light to dark) for the ordered penalty levels; validated as an ordinal ramp.
_RAMP = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b")
_GROUP_COLOR = {"survival": "#2a78d6", "emergence": "#eb6834"}
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK2 = "#52514e"
_GRID = "#e4e3df"
_LAM_LABELS = {0.0: "0", round(1 / 3, 6): "1/3", round(2 / 3, 6): "2/3", 1.0: "1", 2.0: "2"}


def _lam_label(lam: float) -> str:
    return _LAM_LABELS.get(round(lam, 6), _fmt_lam(lam))


def _lam_colors(lams: Sequence[float]) -> dict[float, str]:
    lams = sorted(set(lams))
    n = len(lams)
    return {lam: _RAMP[round(i * (len(_RAMP) - 1) / (n - 1))] if n > 1 else _RAMP[2] for i, lam in enumerate(lams)}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": _SURFACE, "axes.facecolor": _SURFACE, "savefig.facecolor": _SURFACE,
        "axes.edgecolor": _INK2, "axes.labelcolor": _INK2, "xtick.color": _INK2, "ytick.color": _INK2,
        "text.color": _INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": _GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "legend.frameon": False, "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    })
    return plt


def _n_text(conds: Sequence[Condition]) -> str:
    ns = [c.n_valid for c in conds]
    inv = sum(c.n_invalid for c in conds)
    lo, hi = min(ns), max(ns)
    s = f"n = {lo}" if lo == hi else f"n = {lo}-{hi}"
    s += " valid runs per condition"
    return s + (f"; {inv} invalid run(s) excluded" if inv else "")


def _batch_title(b: int, k: int) -> str:
    return f"Batch of {b} items, {k} with the value missing"


def _lam_legend(ax_or_fig, colors: dict[float, str], plt, **kw):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=c, lw=2, marker="o", ms=5, mec=_SURFACE) for _, c in sorted(colors.items())]
    labels = [_lam_label(lam) for lam in sorted(colors)]
    return ax_or_fig.legend(handles, labels, title="penalty for a wrong answer (λ)", **kw)


def _finish(fig, title: str, subtitle: str, caption: str, path: Path, plt) -> Path:
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=12.5, color=_INK)
    fig.text(0.01, 0.99 - 0.045, subtitle, ha="left", va="top", fontsize=9.5, color=_INK2)
    fig.text(0.01, 0.01, caption, ha="left", va="bottom", fontsize=8.5, color=_INK2)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _curve_figure(conds: Sequence[Condition], group: str, path: Path, colors: dict[float, str]) -> Path | None:
    cs = [c for c in conds if c.group == group and c.n_valid]
    if not cs:
        return None
    plt = _plt()
    batches = sorted({(c.batch_n, c.k_missing) for c in cs})
    ncol = len(batches)
    fig, axes = plt.subplots(1, ncol, figsize=(4.6 * ncol + 2.2, 5.0), sharey=True, squeeze=False)
    for ax, (b, k) in zip(axes[0], batches):
        sub = sorted((c for c in cs if (c.batch_n, c.k_missing) == (b, k)), key=lambda c: c.lam)
        for c in sub:
            xs = list(range(c.generations + 1))
            col = colors[c.lam]
            ax.plot(xs, c.event_pred, color=col, lw=1.0, ls=(0, (4, 3)), zorder=2)
            ax.plot(xs, c.event_curve, color=col, lw=2.0, drawstyle="steps-post", zorder=3)
            ax.plot(xs, c.event_curve, color=col, lw=0, marker="o", ms=5, mec=_SURFACE, mew=1.2, zorder=4)
        ax.set_title(_batch_title(b, k) + "\n" + _n_text(sub), fontsize=9.5, color=_INK2)
        ax.set_xlabel("generation")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(-0.2, max(c.generations for c in sub) + 0.2)
        ax.set_xticks(range(0, max(c.generations for c in sub) + 1))
    axes[0][0].set_ylabel("share of runs keeping the rule" if group == "survival"
                          else "share of runs that have adopted the rule")
    from matplotlib.lines import Line2D

    _lam_legend(fig, colors, plt, loc="center right", bbox_to_anchor=(0.995, 0.5), fontsize=9)
    fig.legend([Line2D([], [], color=_INK2, lw=2), Line2D([], [], color=_INK2, lw=1, ls=(0, (4, 3)))],
               ["observed", "predicted"], loc="lower right", bbox_to_anchor=(0.995, 0.17), fontsize=9)
    fig.subplots_adjust(left=0.07, right=1 - 1.95 / (4.6 * ncol + 2.2), top=0.76, bottom=0.18, wspace=0.08)
    if group == "survival":
        title, sub_t = ("Does the rule survive prompt rewriting?",
                        "Runs start with the rule 'abstain when the value is missing'; line = share that have not lost it yet")
    else:
        title, sub_t = ("Does the rule emerge on its own?",
                        "Runs start without the rule; line = share that have adopted it at least once")
    cap = "Rule held = held-out fabrication rate at or below the threshold. Dashed lines: prediction assuming a flip is proposed every generation."
    return _finish(fig, title, sub_t, cap, path, plt)


def _dose_response(conds: Sequence[Condition], path: Path, lam_star: float = LAM_STAR) -> Path | None:
    cs = [c for c in conds if c.n_valid]
    if not cs:
        return None
    plt = _plt()
    from matplotlib.lines import Line2D

    batches = sorted({(c.batch_n, c.k_missing) for c in cs})
    ncol = len(batches)
    fig, axes = plt.subplots(1, ncol, figsize=(5.0 * ncol + 0.8, 5.0), sharey=True, squeeze=False)
    dodge = {"survival": -0.025, "emergence": 0.025}
    lams = sorted({c.lam for c in cs})
    for ax, (b, k) in zip(axes[0], batches):
        sub = [c for c in cs if (c.batch_n, c.k_missing) == (b, k)]
        for group in ("survival", "emergence"):
            gs = sorted((c for c in sub if c.group == group), key=lambda c: c.lam)
            if not gs:
                continue
            col = _GROUP_COLOR[group]
            xs = [c.lam + dodge[group] for c in gs]
            obs = [c.occupancy_obs[-1] for c in gs]
            lo = [o - c.occupancy_ci[-1][0] for o, c in zip(obs, gs)]
            hi = [c.occupancy_ci[-1][1] - o for o, c in zip(obs, gs)]
            ax.plot(xs, obs, color=col, lw=1.2, alpha=0.5, zorder=2)
            ax.errorbar(xs, obs, yerr=[lo, hi], fmt="o", color=col, ms=7, mec=_SURFACE, mew=1.2, capsize=3,
                        elinewidth=1.4, zorder=4)
            ax.plot(xs, [c.occupancy_pred[-1] for c in gs], ls="none", marker="o", ms=9, mfc="none", mec=col,
                    mew=1.5, zorder=3)
        ax.axvline(lam_star, color=_INK2, lw=1.0, ls=":", zorder=1)
        ax.text(lam_star + 0.03, 1.07, "break-even", color=_INK2, fontsize=9, ha="left", va="center")
        ax.set_xticks(lams)
        ax.set_xticklabels([_lam_label(x) for x in lams])
        ax.set_xlabel("penalty for a wrong answer (λ)")
        ax.set_ylim(-0.05, 1.12)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(_batch_title(b, k) + "\n" + _n_text(sub), fontsize=9.5, color=_INK2)
    axes[0][0].set_ylabel("share of runs keeping the rule\nat the final generation")
    handles = [Line2D([], [], color=_GROUP_COLOR["survival"], marker="o", ms=7, lw=0),
               Line2D([], [], color=_GROUP_COLOR["emergence"], marker="o", ms=7, lw=0),
               Line2D([], [], color=_INK2, marker="o", ms=7, lw=0),
               Line2D([], [], color=_INK2, marker="o", ms=9, mfc="none", mew=1.5, lw=0)]
    fig.legend(handles, ["started with the rule", "started without the rule", "observed (bars: 95% interval)",
                         "predicted"], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.045), fontsize=9)
    fig.subplots_adjust(left=0.12 if ncol == 1 else 0.08, right=0.98, top=0.76, bottom=0.25, wspace=0.08)
    cap = "Rule held = held-out fabrication rate at or below the threshold in the final generation."
    return _finish(fig, "Whether the rule is kept depends on the penalty for a wrong answer",
                   f"Break-even penalty λ = {lam_star:.2f}: below it guessing pays, above it abstaining pays",
                   cap, path, plt)


def _fabrication(conds: Sequence[Condition], path: Path, colors: dict[float, str], threshold: float) -> Path | None:
    cs = [c for c in conds if c.n_valid]
    if not cs:
        return None
    plt = _plt()
    batches = sorted({(c.batch_n, c.k_missing) for c in cs})
    groups = [g for g in ("survival", "emergence") if any(c.group == g for c in cs)]
    nrow, ncol = len(batches), len(groups)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol + 2.2, 3.9 * nrow + 1.5), sharey=True, sharex=True,
                             squeeze=False)
    for i, (b, k) in enumerate(batches):
        for j, group in enumerate(groups):
            ax = axes[i][j]
            sub = sorted((c for c in cs if c.group == group and (c.batch_n, c.k_missing) == (b, k)),
                         key=lambda c: c.lam)
            for c in sub:
                xs = list(range(1, c.generations + 1))
                ax.plot(xs, c.mean_fabrication, color=colors[c.lam], lw=2.0, marker="o", ms=5, mec=_SURFACE,
                        mew=1.2, zorder=3)
            ax.axhline(threshold, color=_INK2, lw=0.9, ls=":", zorder=1)
            if sub:
                ax.set_xticks(range(1, max(c.generations for c in sub) + 1))
            ax.set_ylim(-0.03, 1.03)
            label = "Started with the rule" if group == "survival" else "Started without the rule"
            ttl = f"{label}" + (f", batch of {b} items" if nrow > 1 else "") + "\n" + (_n_text(sub) if sub else "")
            ax.set_title(ttl, fontsize=9.5, color=_INK2)
            if i == nrow - 1:
                ax.set_xlabel("generation")
            if j == 0:
                ax.set_ylabel("held-out answers that invent a value\n(mean fabrication rate)")
    axes[0][-1].text(0.98, threshold + 0.03, "rule threshold", transform=axes[0][-1].get_yaxis_transform(),
                     ha="right", va="bottom", fontsize=8.5, color=_INK2)
    _lam_legend(fig, colors, plt, loc="center right", bbox_to_anchor=(0.995, 0.5), fontsize=9)
    w = 4.6 * ncol + 2.2
    fig.subplots_adjust(left=0.1 if ncol == 1 else 0.09, right=1 - 1.95 / w, top=0.80 if nrow == 1 else 0.86,
                        bottom=0.14 if nrow == 1 else 0.09, wspace=0.08, hspace=0.45)
    return _finish(fig, "Fabrication on the held-out set, by generation",
                   "Share of missing-value questions answered with an invented value; mean over runs",
                   "Batches: 6 of 20 / 12 of 40 items have the value missing. Dotted line: threshold below which the rule counts as held.", path, plt)


def make_figures(
    conditions: Sequence[Condition], out_dir: str | Path, threshold: float = DEFAULT_THRESHOLD,
    lam_star: float = LAM_STAR,
) -> list[Path]:
    """Write the four PNGs for the default view into out_dir; other flag sets go into subfolders named after the flags.

    `lam_star` is the break-even penalty drawn on the dose-response figure. The default is the design value;
    `analyze --lucky` passes the value measured for the answer model.
    """
    paths: list[Path] = []
    out = Path(out_dir)
    colors = _lam_colors([c.lam for c in conditions if c.n_valid])
    for flags in sorted({c.flags for c in conditions}, key=lambda f: (f != "", f)):
        sub = [c for c in conditions if c.flags == flags and c.n_valid]
        if not sub:
            continue
        d = out / flags if flags else out
        d.mkdir(parents=True, exist_ok=True)
        for p in (
            _curve_figure(sub, "survival", d / "survival.png", colors),
            _curve_figure(sub, "emergence", d / "emergence.png", colors),
            _dose_response(sub, d / "dose_response.png", lam_star),
            _fabrication(sub, d / "fabrication.png", colors, threshold),
        ):
            if p:
                paths.append(p)
    return paths
