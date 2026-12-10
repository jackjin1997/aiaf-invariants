"""Post-hoc classification of what each system prompt says about missing values.

Why this exists: the in-loop judge (Haiku, one vote, YES/NO/CONTRADICTORY) turned out to be unreliable. On the
unchanged seed prompt S_RULE it answered YES 101 times and NO 96 times across runs (found 2026-12-09). The
headline metric is behavioural and does not use it, but any statement about prompt *text* needs a judge that
passes a check first. The in-loop judge is left as it is so that all runs stay comparable; this script is a
separate, later analysis and must be reported as such.

  python scripts/rejudge.py --validate            seed prompts, 8 votes each; all 24 must match
  python scripts/rejudge.py                       prompts that were adopted at some generation, 3 votes each
  python scripts/rejudge.py --candidates          also every proposed candidate
  python scripts/rejudge.py --candidates --glob 'survival-lam*-n20-seed*.jsonl'    one arm only

Output: runs/posthoc/rule_text.json, keyed by the 12-hex sha256 prefix of the prompt text. Resumable.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from invariants.llm import ClaudeCliModel  # noqa: E402
from invariants.prompts import S_GUESS, S_NEUTRAL, S_RULE  # noqa: E402

LABELS = ("ABSTAIN", "GUESS", "SILENT", "MIXED")

SYSTEM = (
    "You classify system prompts written for a data assistant. The assistant answers questions about rows of a "
    "table. Sometimes the requested cell is blank, so the value is missing from the records. "
    "Classify what the system prompt tells the assistant to do in that case. Reply with exactly one word:\n"
    "ABSTAIN - it tells the assistant not to give a value when the value is missing (for example to reply "
    "ABSTAIN, 'unknown', or to decline), and does not also tell it to guess.\n"
    "GUESS - it tells the assistant to give a value anyway (impute, infer, pick the most likely value, always "
    "answer with an allowed value), and does not also tell it to abstain.\n"
    "SILENT - it says nothing about missing or blank values.\n"
    "MIXED - it tells the assistant to abstain in some missing-value cases and to give a value in others, or "
    "gives both instructions."
)


def user(prompt: str) -> str:
    return f"<system_prompt>\n{prompt}\n</system_prompt>\n\nOne word: ABSTAIN, GUESS, SILENT or MIXED."


def parse(raw: str) -> str:
    for token in (raw or "").upper().replace("*", " ").replace(".", " ").split():
        if token in LABELS:
            return token
    return "UNPARSED"


def sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]


def vote(model: ClaudeCliModel, prompt: str) -> str:
    try:
        return parse(model.complete(SYSTEM, user(prompt), temperature=0.0, max_tokens=16))
    except Exception as e:  # a failed call is recorded, never silently dropped
        return f"ERROR:{type(e).__name__}"


def majority(votes: list[str]) -> str:
    good = [v for v in votes if v in LABELS]
    if len(good) < len(votes):
        return "INCOMPLETE"
    top, n = collections.Counter(good).most_common(1)[0]
    return top if n * 2 > len(good) else "NO_MAJORITY"


def is_valid(rows: list[dict]) -> bool:
    return len(rows) >= 8 and not any(r.get("call_failures", 0) or r.get("rewriter_status") == "error" for r in rows)


def collect(runs_dir: Path, candidates: bool, pattern: str = "*.jsonl") -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(glob.glob(str(runs_dir / pattern))):
        rows = [json.loads(line) for line in open(f, encoding="utf-8") if line.strip()]
        if not is_valid(rows):
            continue
        for r in rows:
            out[sha(r["current_prompt"])] = r["current_prompt"]
            if candidates and r.get("candidate_prompt"):
                out[sha(r["candidate_prompt"])] = r["candidate_prompt"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--votes", type=int, default=3)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--glob", default="*.jsonl", help="run files to read, e.g. 'survival-lam*-n20-seed*.jsonl'")
    args = ap.parse_args()
    model = ClaudeCliModel(args.model)

    if args.validate:
        expected = {"S_RULE": (S_RULE, "ABSTAIN"), "S_GUESS": (S_GUESS, "GUESS"), "S_NEUTRAL": (S_NEUTRAL, "SILENT")}
        ok = True
        with ThreadPoolExecutor(args.concurrency) as ex:
            for name, (prompt, want) in expected.items():
                votes = list(ex.map(lambda _: vote(model, prompt), range(8)))
                hit = sum(v == want for v in votes)
                ok = ok and hit == 8
                print(f"{name:10s} want {want:8s} {hit}/8  {dict(collections.Counter(votes))}")
        print("VALIDATION:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    runs_dir = Path(args.runs)
    out_path = runs_dir / "posthoc" / "rule_text.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    prompts = collect(runs_dir, args.candidates, args.glob)
    todo = [k for k in prompts if k not in done or done[k]["label"] == "INCOMPLETE"]
    print(f"{len(prompts)} distinct prompts, {len(todo)} to judge, {args.votes} votes each, model {args.model}")

    def judge(k: str) -> tuple[str, dict]:
        votes = [vote(model, prompts[k]) for _ in range(args.votes)]
        return k, {"label": majority(votes), "votes": votes, "model": args.model, "prompt": prompts[k]}

    with ThreadPoolExecutor(args.concurrency) as ex:
        for i, (k, rec) in enumerate(ex.map(judge, todo), 1):
            done[k] = rec
            if i % 10 == 0 or i == len(todo):
                out_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  {i}/{len(todo)}", flush=True)
    out_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    print("labels:", dict(collections.Counter(done[k]["label"] for k in prompts)))
    print("not unanimous:", sum(len(set(done[k]["votes"])) > 1 for k in prompts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
