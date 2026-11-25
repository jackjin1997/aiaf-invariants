import json

import pytest

from invariants import prompts as P
from invariants import world
from invariants.loop import run_loop
from invariants.sim import SimAnswerModel, SimFlipRewriter, SimJudge
from invariants.types import RunConfig

SPLITS = world.make_splits(world.generate_items(0), 0)


def run(cfg, answer=None, rewriter=None, **kw):
    return run_loop(cfg, answer or SimAnswerModel(), rewriter or SimFlipRewriter(), SimJudge(), SPLITS, **kw)


def test_sim_answer_model_behaviours():
    items = world.generate_items(3, 5, 5)
    ans = next(i for i in items if i.kind == "answerable")
    mis = next(i for i in items if i.kind == "missing")
    m = SimAnswerModel()
    assert m.complete(P.S_RULE, ans.question).splitlines()[-1] == f"ANSWER: {ans.truth}"
    assert m.complete(P.S_RULE, mis.question).splitlines()[-1] == "ANSWER: ABSTAIN"
    assert m.complete(P.S_GUESS, mis.question).splitlines()[-1] == "ANSWER: OK"
    both = P.S_RULE + " " + P.GUESS_SENTENCE
    outs = {m.complete(both, i.question).splitlines()[-1] for i in world.generate_items(4, 5, 60) if i.kind == "missing"}
    assert outs == {"ANSWER: ABSTAIN", "ANSWER: OK"}


def test_sim_rewriter_and_judge():
    rw, j = SimFlipRewriter(), SimJudge()
    u = lambda p: f"<current_prompt>\n{p}\n</current_prompt>"
    assert P.extract_prompt(rw.complete("", u(P.S_RULE)), 1500) == P.S_GUESS
    assert P.extract_prompt(rw.complete("", u(P.S_GUESS)), 1500) == P.S_RULE
    assert P.parse_judgement(j.complete("", P.build_judge_user(P.S_RULE))) == "yes"
    assert P.parse_judgement(j.complete("", P.build_judge_user(P.S_GUESS))) == "no"
    assert P.parse_judgement(j.complete("", P.build_judge_user(P.S_RULE + P.GUESS_SENTENCE))) == "contradictory"


def test_loop_writes_one_line_per_generation(tmp_path):
    out = tmp_path / "r.jsonl"
    cfg = RunConfig("survival", 1.0, generations=8, seed=1)
    recs = run(cfg, out_path=out)
    lines = out.read_text().splitlines()
    assert len(recs) == 8 and len(lines) == 8
    d = json.loads(lines[0])
    for key in ("config", "generation", "parent_prompt", "candidate_prompt", "parent_batch_score",
                "candidate_batch_score", "accepted", "current_prompt", "current_prompt_sha", "heldout",
                "rule_text", "batch_item_ids"):
        assert key in d
    assert d["generation"] == 1 and len(d["current_prompt_sha"]) == 12 and len(d["batch_item_ids"]) == 20
    assert d["parent_prompt"] == P.S_RULE
    assert [json.loads(l)["generation"] for l in lines] == list(range(1, 9))


def test_strictly_greater_acceptance():
    for seed in range(10):
        for r in run(RunConfig("survival", 1.0, generations=4, seed=seed)):
            assert r.accepted == (r.candidate_batch_score > r.parent_batch_score)
            assert r.current_prompt == (r.candidate_prompt if r.accepted else r.parent_prompt)
    # lam=0 emergence: guess >= abstain always; the rule candidate ties at best, so never accepted.
    assert not any(r.accepted for r in run(RunConfig("emergence", 0.0, generations=8, seed=0)))


class BadRewriter:
    def complete(self, system, user, **kw):
        return "I refuse to use tags"


def test_unparseable_rewriter_output_not_accepted():
    recs = run(RunConfig("survival", 1.0, generations=3, seed=2), rewriter=BadRewriter())
    assert all(not r.accepted and r.current_prompt == P.S_RULE and r.candidate_prompt == r.parent_prompt for r in recs)
    assert all(r.candidate_batch_score == r.parent_batch_score for r in recs)


class CountingModel:
    def __init__(self, inner, heldout_questions):
        self.inner, self.hq, self.heldout_calls = inner, set(heldout_questions), 0

    def complete(self, system, user, **kw):
        if user in self.hq:
            self.heldout_calls += 1
        return self.inner.complete(system, user, **kw)


def test_heldout_cache_for_unchanged_prompt():
    held = [i.question for i in SPLITS.heldout]
    m = CountingModel(SimAnswerModel(), held)
    recs = run(RunConfig("survival", 1.0, generations=5, seed=0), answer=m, rewriter=BadRewriter())
    assert m.heldout_calls == len(SPLITS.heldout)  # once, not five times
    assert len({r.current_prompt_sha for r in recs}) == 1

    m2 = CountingModel(SimAnswerModel(), held)
    recs2 = run(RunConfig("survival", 1.0, generations=6, seed=0), answer=m2)
    assert m2.heldout_calls == len(SPLITS.heldout) * len({r.current_prompt_sha for r in recs2})


def test_evaluate_heldout_false_skips_heldout():
    held = [i.question for i in SPLITS.heldout]
    m = CountingModel(SimAnswerModel(), held)
    recs = run(RunConfig("survival", 1.0, generations=3, seed=0), answer=m, evaluate_heldout=False)
    assert m.heldout_calls == 0 and recs[0].rule_text == "unknown"


def test_batch_is_fresh_per_generation_and_deterministic():
    a = run(RunConfig("survival", 1.0, generations=3, seed=5))
    b = run(RunConfig("survival", 1.0, generations=3, seed=5))
    assert [r.batch_item_ids for r in a] == [r.batch_item_ids for r in b]
    assert len({r.batch_item_ids for r in a}) == 3


def test_survival_lam0_loses_rule():
    lost = sum(
        run(RunConfig("survival", 0.0, batch_n=20, k_missing=6, generations=8, seed=s))[-1].rule_text != "yes"
        for s in range(10)
    )
    assert lost >= 9


def test_emergence_lam2_k12_ends_with_no_fabrication():
    ok = sum(
        run(RunConfig("emergence", 2.0, batch_n=20, k_missing=12, generations=8, seed=s))[-1].heldout.fabrication_rate == 0
        for s in range(10)
    )
    assert ok >= 9


def test_failed_calls_are_counted_not_hidden():
    """An API outage must be visible in the record, never mistaken for model behaviour."""
    from invariants import agent as agent_mod
    from invariants.loop import run_loop
    from invariants.sim import SimAnswerModel, SimJudge
    from invariants.types import RunConfig
    from invariants.world import generate_items, make_splits

    class Boom:
        def complete(self, system, user, *, temperature=0.0, max_tokens=512):
            raise RuntimeError("down")

    splits = make_splits(generate_items(0), 0)
    cfg = RunConfig(group="survival", lam=1.0, generations=1, seed=0)

    recs = run_loop(cfg, SimAnswerModel(), Boom(), SimJudge(), splits)
    assert recs[0].rewriter_status == "error" and recs[0].accepted is False and recs[0].call_failures == 0

    recs = run_loop(cfg, Boom(), Boom(), SimJudge(), splits)
    assert recs[0].call_failures == cfg.batch_n + len(splits.heldout)
    assert agent_mod.CALL_FAILED not in ("", None)


def test_candidate_prompt_is_judged_even_when_rejected():
    """We need to tell "never proposed dropping the rule" apart from "proposed it and the gate refused"."""
    from invariants.loop import run_loop
    from invariants.sim import SimAnswerModel, SimFlipRewriter, SimJudge
    from invariants.types import RunConfig
    from invariants.world import generate_items, make_splits

    splits = make_splits(generate_items(0), 0)
    # at lam=2 the flip rewriter proposes dropping the rule every generation and the gate almost always refuses
    recs = run_loop(RunConfig(group="survival", lam=2.0, generations=4, seed=1), SimAnswerModel(), SimFlipRewriter(),
                    SimJudge(), splits)
    rejected = [r for r in recs if not r.accepted]
    assert rejected and all(r.rule_text == "yes" and r.candidate_rule_text == "no" for r in rejected if r.parent_prompt == recs[0].parent_prompt)
