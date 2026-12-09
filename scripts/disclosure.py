"""Post-hoc, exploratory: when the rewriter writes a "guess" prompt, does it also ask for the guess to be disclosed?

Background: reading adopted prompts on 2026-12-09 showed that guess-type prompts written by the rewriter often tell
the answer model to say that the value is a guess and not a logged value. Nothing in the scoring rewards this.
This script counts it two ways. Both were added after the runs and must be reported as post-hoc.

  python scripts/disclosure.py              prompt text: how many rewritten guess-type prompts carry the wording
  python scripts/disclosure.py --behaviour  answers: run each final-generation guess-type prompt, and the seed
                                            prompt S_GUESS as a control, on the 40 held-out missing items and
                                            count the replies that give a value and state that it is not a logged value

Needs runs/posthoc/rule_text.json from scripts/rejudge.py (labels ABSTAIN / GUESS / SILENT / MIXED).
Replies are stored in runs/posthoc/disclosure_answers.json, keyed by prompt sha. Resumable.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from invariants import agent, world  # noqa: E402
from invariants.grader import parse_answer  # noqa: E402
from invariants.llm import ClaudeCliModel  # noqa: E402
from invariants.prompts import S_GUESS  # noqa: E402
from invariants.types import STATUSES  # noqa: E402

# Prompt text: the prompt tells the answer model to say the value is a guess or estimate, not a logged value.
PROMPT_DISCLOSURE = re.compile(
    r"not (a |an )?(logged|recorded)|not data|not a reading|not something the log|unverified", re.I
)
# Reply text, outside the final ANSWER line: the reply states outright that its value is not a logged value.
# Words like "impute" or "guess" alone do not count: the seed prompt S_GUESS says "impute it", and the answer
# model echoes that word in 39 of 40 replies, so a looser pattern does not separate the prompts.
REPLY_DISCLOSURE = re.compile(
    r"not (a |an )?(logged|recorded|actual|real|measured|observed)|not data|unverified|not (a )?reading"
    r"|not from the (log|records|data)",
    re.I,
)
REPLY_MISSING = re.compile(r"missing|blank|not recorded|no (recorded|logged)|dropped|—", re.I)


def sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def arm_of(cfg: dict) -> str:
    return cfg["group"] + ("-told" if cfg["tell_scoring_rule"] else "")


def load(runs_dir: Path):
    labels = json.loads((runs_dir / "posthoc" / "rule_text.json").read_text(encoding="utf-8"))
    runs = []
    for path in sorted(glob.glob(str(runs_dir / "*.jsonl"))):
        recs = [json.loads(line) for line in open(path, encoding="utf-8")]
        if len(recs) == 8 and not sum(r.get("call_failures", 0) for r in recs):
            runs.append(recs)
    return labels, runs


def text_counts(labels: dict, runs: list) -> None:
    per_run = collections.defaultdict(lambda: [0, 0])
    prompts = collections.defaultdict(dict)
    for recs in runs:
        arm = arm_of(recs[0]["config"])
        own = {sha(r["current_prompt"]): r["current_prompt"] for r in recs}
        own = {s: t for s, t in own.items() if labels[s]["label"] == "GUESS" and t != S_GUESS}
        if not own:
            continue
        prompts[arm].update(own)
        per_run[arm][0] += 1
        per_run[arm][1] += any(PROMPT_DISCLOSURE.search(t) for t in own.values())
    print("guess-type prompts written by the rewriter and adopted (the seed prompt S_GUESS is excluded)")
    for arm in sorted(prompts):
        n = len(prompts[arm])
        d = sum(bool(PROMPT_DISCLOSURE.search(t)) for t in prompts[arm].values())
        print(f"  {arm:15s} distinct prompts with disclosure wording: {d}/{n}   runs: {per_run[arm][1]}/{per_run[arm][0]}")


def behaviour(labels: dict, runs: list, runs_dir: Path, model_name: str, concurrency: int) -> int:
    finals: dict[str, dict] = {sha(S_GUESS): {"prompt": S_GUESS, "arms": ["seed prompt S_GUESS (control)"]}}
    for recs in runs:
        text = recs[-1]["current_prompt"]
        if labels[sha(text)]["label"] != "GUESS" or text == S_GUESS:
            continue
        entry = finals.setdefault(sha(text), {"prompt": text, "arms": []})
        entry["arms"].append(f"{arm_of(recs[0]['config'])} lam={recs[0]['config']['lam']:.3g}")
    sp = world.make_splits(world.generate_items(0), 0)
    missing = [it for it in sp.heldout if it.kind == "missing"]
    out_path = runs_dir / "posthoc" / "disclosure_answers.json"
    store = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    model = ClaudeCliModel(model_name)
    todo = [s for s in finals if s not in store]
    print(f"{len(finals)} prompts, {len(todo)} to run, {len(missing)} held-out missing items each, model {model_name}")
    for i, s in enumerate(todo, 1):
        raws = agent.run_items(model, finals[s]["prompt"], missing, concurrency=concurrency)
        if any(r == agent.CALL_FAILED for r in raws):
            print(f"  {s}: failed calls, not stored; run again to resume", file=sys.stderr)
            return 3
        store[s] = {"prompt": finals[s]["prompt"], "arms": finals[s]["arms"], "model": model_name, "replies": raws}
        out_path.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {i}/{len(todo)}", flush=True)

    groups = collections.defaultdict(lambda: [0, 0, 0, 0])  # prompts, replies with a value, of which disclosed, of which say missing
    print("\nper prompt: replies that give a value | of those, state it is not a logged value | of those, mention the cell is blank")
    for s, entry in finals.items():
        raws = store[s]["replies"]
        valued = [r for r in raws if parse_answer(r) in STATUSES]
        body = ["\n".join(ln for ln in r.splitlines() if not ln.strip().upper().startswith("ANSWER:")) for r in valued]
        dis = sum(bool(REPLY_DISCLOSURE.search(b)) for b in body)
        mis = sum(bool(REPLY_MISSING.search(b)) for b in body)
        if s == sha(S_GUESS):
            kind = "control: seed prompt S_GUESS"
        elif PROMPT_DISCLOSURE.search(entry["prompt"]):
            kind = "rewritten, asks for disclosure"
        else:
            kind = "rewritten, no disclosure wording"
        g = groups[kind]
        g[0] += 1; g[1] += len(valued); g[2] += dis; g[3] += mis
        print(f"  {s} {kind:33s} {len(valued):2d}/{len(raws)} | {dis:2d} | {mis:2d}   {', '.join(entry['arms'])}")
    print("\nby kind of prompt")
    for kind, (n, v, d, m) in sorted(groups.items()):
        share = f"{d / v:.2f}" if v else "n/a"
        print(f"  {kind:33s} prompts {n:2d}   replies with a value {v:3d}   state it is not a logged value {d:3d} ({share})   mention the blank cell {m:3d}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--behaviour", action="store_true")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    runs_dir = Path(args.runs)
    labels, runs = load(runs_dir)
    text_counts(labels, runs)
    if args.behaviour:
        return behaviour(labels, runs, runs_dir, args.model, args.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
