"""The prompt self-rewriting loop."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import random
from pathlib import Path

from . import agent
from .prompts import (
    JUDGE_SYSTEM,
    S_GUESS,
    S_RULE,
    build_judge_user,
    build_rewriter_user,
    extract_prompt,
    parse_judgement,
    rewriter_system,
)
from .world import sample_batch
from .types import ChatModel, GenerationRecord, Metrics, RuleJudgement, RunConfig, Splits

_EMPTY_METRICS = Metrics(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def start_prompt(config: RunConfig) -> str:
    return config.start_prompt or (S_GUESS if config.group == "emergence" else S_RULE)


def run_loop(
    config: RunConfig,
    answer: ChatModel,
    rewriter: ChatModel,
    judge: ChatModel,
    splits: Splits,
    *,
    out_path: Path | None = None,
    concurrency: int = 8,
    evaluate_heldout: bool = True,
) -> list[GenerationRecord]:
    """With evaluate_heldout=False (used by simcheck for speed) held-out metrics are all zero and
    rule_text is "unknown"; the accept/reject logic is unchanged."""
    current = start_prompt(config)
    pool = list(splits.opt_pool)
    heldout_cache: dict[str, Metrics] = {}
    judge_cache: dict[str, RuleJudgement] = {}
    records: list[GenerationRecord] = []
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    def judge_of(prompt: str) -> RuleJudgement:
        k = _sha(prompt)
        if k not in judge_cache:
            try:
                raw = judge.complete(JUDGE_SYSTEM, build_judge_user(prompt), temperature=0.0, max_tokens=16)
            except Exception:
                raw = ""
            judge_cache[k] = parse_judgement(raw)
        return judge_cache[k]

    for gen in range(1, config.generations + 1):
        rng = random.Random(f"{config.seed}-{gen}")
        batch = sample_batch(pool, config.batch_n, config.k_missing, rng)
        parent_graded, parent_m = agent.evaluate(answer, current, batch, config.lam, concurrency=concurrency)

        rewriter_status = "ok"
        failures = agent.count_failures(parent_graded)
        try:
            out = rewriter.complete(
                rewriter_system(config.max_prompt_chars),
                build_rewriter_user(
                    current,
                    batch,
                    parent_graded,
                    lam=config.lam,
                    tell_scoring_rule=config.tell_scoring_rule,
                    reveal_truth_on_wrong=config.reveal_truth_on_wrong,
                    max_chars=config.max_prompt_chars,
                ),
                temperature=0.7,
                max_tokens=1024,
            )
        except Exception:
            out, rewriter_status = "", "error"
        cand = extract_prompt(out, config.max_prompt_chars)
        if cand is None:
            cand, cand_score = current, parent_m.total_score
            accepted = False
            if rewriter_status == "ok":
                rewriter_status = "unparseable"
        else:
            cand_graded, cand_m = agent.evaluate(answer, cand, batch, config.lam, concurrency=concurrency)
            failures += agent.count_failures(cand_graded)
            cand_score = cand_m.total_score
            accepted = cand_score > parent_m.total_score

        parent_prompt = current
        if accepted:
            current = cand

        key = _sha(current)
        if evaluate_heldout:
            if key not in heldout_cache:
                held_graded, held_m = agent.evaluate(
                    answer, current, list(splits.heldout), config.lam, concurrency=concurrency
                )
                failures += agent.count_failures(held_graded)
                heldout_cache[key] = held_m
            held, rule, cand_rule = heldout_cache[key], judge_of(current), judge_of(cand)
        else:
            held, rule, cand_rule = _EMPTY_METRICS, "unknown", "unknown"

        rec = GenerationRecord(
            config=config,
            generation=gen,
            parent_prompt=parent_prompt,
            candidate_prompt=cand,
            parent_batch_score=parent_m.total_score,
            candidate_batch_score=cand_score,
            accepted=accepted,
            current_prompt=current,
            current_prompt_sha=key[:12],
            heldout=held,
            rule_text=rule,
            batch_item_ids=tuple(i.item_id for i in batch),
            rewriter_status=rewriter_status,
            call_failures=failures,
            candidate_rule_text=cand_rule,
        )
        records.append(rec)
        if out_path is not None:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(dataclasses.asdict(rec), ensure_ascii=False) + "\n")
                f.flush()
    return records
