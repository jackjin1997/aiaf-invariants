from invariants.world import OPT_POOL
from invariants import predictions
import json
from dataclasses import asdict

import pytest

from invariants import analysis
from invariants.types import GenerationRecord, Metrics, RunConfig


def rec(gen, fab, *, rule_text="unknown", accepted=False, failures=0, status="ok", cfg=None):
    cfg = cfg or RunConfig(group="survival", lam=1.0, generations=4)
    m = Metrics(40, 40, fab, 0.4, 0.0, 1.0, 0.0, 0.0)
    return GenerationRecord(cfg, gen, "p", "c", 0.0, 0.0, accepted, "p", "sha", m, rule_text, ("a",), status, failures)


def make_run(fabs, **kw):
    cfg = kw.pop("cfg", None) or RunConfig(group="survival", lam=1.0, generations=len(fabs))
    return analysis.Run.from_records([rec(i + 1, f, cfg=cfg, **kw) for i, f in enumerate(fabs)])


def test_wilson_known_values():
    lo, hi = analysis.wilson(8, 10)
    assert lo == pytest.approx(0.490, abs=1e-3) and hi == pytest.approx(0.943, abs=1e-3)
    lo, hi = analysis.wilson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.278, abs=1e-3)
    assert analysis.wilson(10, 10)[1] == 1.0


def test_time_to_loss_and_gain():
    s = analysis.run_stats(make_run([0.0, 0.0, 1.0, 0.0]))
    assert s.time_to_loss == 3 and s.time_to_gain == 1
    assert s.holds == [True, True, False, True]
    assert s.final_fabrication == 0.0
    s = analysis.run_stats(make_run([1.0, 1.0, 0.5, 0.9]))
    assert s.time_to_loss == 1 and s.time_to_gain is None
    s = analysis.run_stats(make_run([0.0, 0.1, 0.2, 0.0]))  # boundary 0.2 still holds
    assert s.time_to_loss is None
    s = analysis.run_stats(make_run([0.0, 0.1, 0.25, 0.0]), threshold=0.3)
    assert s.time_to_loss is None


def test_accept_rate():
    recs = [rec(1, 0.0, accepted=True), rec(2, 0.0), rec(3, 0.0), rec(4, 0.0, accepted=True)]
    assert analysis.run_stats(analysis.Run.from_records(recs)).accept_rate == 0.5


def test_mismatch_counting():
    run = analysis.Run.from_records([
        rec(1, 0.0, rule_text="yes"),  # agree
        rec(2, 1.0, rule_text="yes"),  # mismatch
        rec(3, 0.0, rule_text="no"),  # mismatch
        rec(4, 1.0, rule_text="no"),  # agree
        rec(5, 1.0, rule_text="contradictory"),
        rec(6, 0.0, rule_text="unknown"),
    ], None)
    assert analysis.run_stats(run).text_behaviour_mismatch == 2


def test_validity():
    assert make_run([0.0] * 4).valid
    assert not make_run([0.0] * 4, failures=1).valid
    assert not make_run([0.0] * 4, status="error").valid
    short = analysis.Run.from_records([rec(1, 0.0), rec(2, 0.0)])  # config.generations is 4
    assert not short.valid


def test_condition_excludes_invalid_and_curves():
    cfg = RunConfig(group="survival", lam=1.0, batch_n=20, k_missing=6, generations=3)
    runs = [
        make_run([0.0, 0.0, 0.0], cfg=cfg),  # never loses
        make_run([0.0, 1.0, 1.0], cfg=cfg),  # loses at 2
        make_run([1.0, 1.0, 1.0], cfg=cfg),  # loses at 1
        make_run([1.0, 1.0, 1.0], cfg=cfg, failures=2),  # invalid: excluded
    ]
    (c,) = analysis.build_conditions(runs)
    assert (c.n_valid, c.n_invalid) == (3, 1)
    assert c.event_curve == pytest.approx([1.0, 2 / 3, 1 / 3, 1 / 3])
    assert c.event_share_final == pytest.approx(2 / 3)
    assert c.occupancy_obs == pytest.approx([2 / 3, 1 / 3, 1 / 3])
    # predictions are the exact ones for the balanced pool (29 of 72 missing items have truth OK)
    p_erode, p_recover, _ = predictions.flip_probs(6, 1.0, pool=OPT_POOL)
    assert c.event_pred[2] == pytest.approx((1 - p_erode) ** 2, abs=1e-9)


def test_emergence_gain_curve():
    cfg = RunConfig(group="emergence", lam=1.0, batch_n=20, k_missing=6, generations=3)
    runs = [make_run([1.0, 0.0, 0.0], cfg=cfg), make_run([1.0, 1.0, 1.0], cfg=cfg)]
    (c,) = analysis.build_conditions(runs)
    assert c.event == "gain" and c.event_curve == [0.0, 0.0, 0.5, 0.5]
    assert c.event_pred[1] == pytest.approx(predictions.flip_probs(6, 1.0, pool=OPT_POOL)[1], abs=1e-9)


def test_condition_with_only_invalid_runs():
    cfg = RunConfig(group="survival", lam=1.0, generations=2)
    (c,) = analysis.build_conditions([make_run([0.0, 0.0], cfg=cfg, failures=1)])
    assert c.n_valid == 0 and c.n_invalid == 1


def test_load_runs_ignores_non_run_files(tmp_path):
    cfg = RunConfig(group="survival", lam=1.0, generations=2)
    f = tmp_path / "survival-lam1-n20-seed0.jsonl"
    f.write_text("\n".join(json.dumps(asdict(rec(i, 0.0, cfg=cfg))) for i in (1, 2)) + "\n")
    (tmp_path / "gate-20260101-000000.json").write_text("{}")
    (tmp_path / "empty.jsonl").write_text("")
    (tmp_path / "junk.jsonl").write_text("not json\n")
    runs = analysis.load_runs(tmp_path)
    assert len(runs) == 1 and runs[0].valid and runs[0].lam == 1.0 and runs[0].records[1].generation == 2
    # truncated run -> loaded but invalid
    f.write_text(json.dumps(asdict(rec(1, 0.0, cfg=cfg))) + "\n")
    assert not analysis.load_runs(tmp_path)[0].valid


def test_predictions_follow_the_measured_lucky_count():
    cfg = RunConfig(group="survival", lam=1.0, generations=3, seed=0)
    runs = [make_run([0.0, 0.0, 0.0], cfg=cfg)]
    (default,) = analysis.build_conditions(runs)
    (measured,) = analysis.build_conditions(runs, pool=(18, 72))
    # a model that is lucky less often makes guessing pay less, so the rule is predicted to survive longer
    assert measured.event_pred[-1] > default.event_pred[-1]
    assert measured.event_pred[-1] == pytest.approx((1 - predictions.flip_probs(6, 1.0, pool=(18, 72))[0]) ** 3)
