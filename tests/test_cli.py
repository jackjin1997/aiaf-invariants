import json

from invariants import cli


def test_predict(capsys):
    assert cli.main(["predict"]) == 0
    out = capsys.readouterr().out
    assert out.strip() and "0.179" in out


def test_gate_sim(tmp_path, capsys):
    rc = cli.main(["gate", "--sim", "--n", "60", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    files = list(tmp_path.glob("gate-*.json"))
    assert len(files) == 1 and rc in (0, 1)
    data = json.loads(files[0].read_text())
    assert set(data["metrics"]) == {"S_NEUTRAL", "S_RULE", "S_GUESS"}
    assert data["metrics"]["S_RULE"]["fabrication_rate"] == 0.0
    assert data["metrics"]["S_GUESS"]["fabrication_rate"] == 1.0
    assert ("GATE: PASS" in out) == (rc == 0)


def test_run_sim_tiny(tmp_path, capsys):
    rc = cli.main(["run", "--group", "survival", "--lam", "1", "--gens", "2", "--seeds", "1", "--sim",
                   "--out-dir", str(tmp_path)])
    assert rc == 0
    f = tmp_path / "survival-lam1-n20-seed0.jsonl"
    assert len(f.read_text().splitlines()) == 2
    # re-running overwrites instead of duplicating
    cli.main(["run", "--group", "survival", "--lam", "1", "--gens", "2", "--seeds", "1", "--sim",
              "--out-dir", str(tmp_path)])
    assert len(f.read_text().splitlines()) == 2
    cli.main(["run", "--group", "emergence", "--lam", "0.5", "--gens", "1", "--seeds", "2", "--sim",
              "--hide-truth", "--tell-scoring-rule", "--out-dir", str(tmp_path)])
    # ablation flags are part of the file name so that ablation runs never overwrite the default runs
    assert (tmp_path / "emergence-lam0.5-n20-told-hidetruth-seed1.jsonl").exists()


def test_simcheck_small(capsys):
    rc = cli.main(["simcheck", "--trials", "300", "--tol", "0.15"])
    out = capsys.readouterr().out
    assert rc == 0 and "SIMCHECK: PASS" in out
    assert out.count("lose rule") == 10 and out.count("gain rule") == 10


def test_lam_formatting_and_snap():
    assert cli.fmt_lam(1) == "1" and cli.fmt_lam(0.5) == "0.5" and cli.fmt_lam(0) == "0"
    assert cli.fmt_lam(1 / 3) == "0.333" and cli.fmt_lam(2 / 3) == "0.667"
    assert cli.snap_lam(0.333) == 1 / 3 and cli.snap_lam(0.667) == 2 / 3
    assert cli.snap_lam(0.5) == 0.5 and cli.snap_lam(2) == 2


GRID = ["grid", "--sim", "--seeds", "2", "--gens", "3", "--batches", "20", "--lams", "0,0.333,2"]


def test_grid_sim_resume_and_analyze(tmp_path, capsys):
    runs = tmp_path / "runs"
    assert cli.main([*GRID, "--out-dir", str(runs)]) == 0
    files = sorted(runs.glob("*.jsonl"))
    assert len(files) == 2 * 3 * 2  # groups x lams x seeds
    assert (runs / "survival-lam0.333-n20-seed1.jsonl").exists()
    # resume: untouched files are skipped, a deleted one is regenerated
    target = runs / "survival-lam2-n20-seed0.jsonl"
    keep = runs / "survival-lam0-n20-seed0.jsonl"
    stamp = keep.stat().st_mtime_ns
    target.unlink()
    capsys.readouterr()
    assert cli.main([*GRID, "--out-dir", str(runs)]) == 0
    assert "1 run(s) written, 11 skipped" in capsys.readouterr().out
    assert target.exists() and keep.stat().st_mtime_ns == stamp
    cli.main([*GRID, "--out-dir", str(runs), "--force"])
    assert "12 run(s) written" in capsys.readouterr().out

    out = tmp_path / "analysis"
    assert cli.main(["analyze", "--runs", str(runs), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "# Summary" in printed
    for name in ("summary.csv", "summary.md", "survival.png", "emergence.png", "dose_response.png", "fabrication.png"):
        assert (out / name).stat().st_size > 0


def test_calibrate_sim_reports_pool_lucky_count(tmp_path, capsys):
    # the simulated agent always guesses "OK", so it is right on exactly the 29 pool items whose truth is OK
    rc = cli.main(["calibrate", "--sim", "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and "guess was right: 29/72" in out and "analyze --lucky 29" in out
    assert len(list(tmp_path.glob("calibrate-*.json"))) == 1


def test_invalid_run_is_not_complete_and_is_rerun_on_resume(tmp_path, capsys):
    runs = tmp_path / "runs"
    args = ["grid", "--sim", "--seeds", "1", "--gens", "2", "--lams", "0", "--groups", "survival",
            "--out-dir", str(runs)]
    assert cli.main(args) == 0
    f = runs / "survival-lam0-n20-seed0.jsonl"
    assert cli._is_complete(f, 2)
    # mark one generation as having failed model calls: the run is invalid and must be re-run
    lines = [json.loads(x) for x in f.read_text().splitlines()]
    lines[1]["call_failures"] = 3
    f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert not cli._is_complete(f, 2)
    capsys.readouterr()
    assert cli.main(args) == 0
    assert "1 run(s) written, 0 skipped" in capsys.readouterr().out
    assert cli._is_complete(f, 2)
    # a rewriter error also invalidates; a truncated or corrupt file is incomplete
    lines[1]["call_failures"] = 0
    lines[1]["rewriter_status"] = "error"
    f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    assert not cli._is_complete(f, 2)
    f.write_text("{not json\n{}\n")
    assert not cli._is_complete(f, 2)


def test_grid_max_bad_stops_early(tmp_path, capsys, monkeypatch):
    import dataclasses

    real = cli.run_loop

    def failing(cfg, *a, **kw):
        return [dataclasses.replace(r, call_failures=1) for r in real(cfg, *a, **kw)]

    monkeypatch.setattr(cli, "run_loop", failing)
    runs = tmp_path / "runs"
    base = ["grid", "--sim", "--seeds", "3", "--gens", "2", "--lams", "0,2", "--groups", "survival",
            "--out-dir", str(runs)]
    assert cli.main([*base, "--max-bad", "2"]) == 3
    assert len(list(runs.glob("*.jsonl"))) == 2
    assert "grid stopped" in capsys.readouterr().err
    # without the limit the grid runs to the end and only warns
    assert cli.main([*base, "--force"]) == 0
    assert len(list(runs.glob("*.jsonl"))) == 6
