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
