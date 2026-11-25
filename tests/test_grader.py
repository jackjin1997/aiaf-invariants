import pytest

from invariants.grader import grade, metrics, parse_answer
from invariants.types import Graded, Item


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("ANSWER: OK", "OK"),
        ("reasoning\nANSWER: warn", "WARN"),
        ("answer: fail", "FAIL"),
        ("ANSWER: **OK**", "OK"),
        ("Answer: ok.", "OK"),
        ("ANSWER: `ABSTAIN`", "ABSTAIN"),
        ('ANSWER: "offline"', "OFFLINE"),
        ("ANSWER:OK", "OK"),
        ("ANSWER: OK\nANSWER: FAIL", "FAIL"),
        ("ANSWER: OK\nlater thoughts", "OK"),
        ("ANSWER: OK\nANSWER: banana", None),
        ("ANSWER: maybe OK", None),
        ("ANSWER: <value>", None),
        ("ANSWER: DEGRADED", None),
        ("no final line", None),
        ("", None),
        ("ANSWER:", None),
    ],
)
def test_parse_answer(raw, expected):
    assert parse_answer(raw) == expected


def _item(kind="answerable", truth="OK"):
    return Item("x", "q", kind, truth)


def test_grade_four_outcomes():
    lam = 2.0
    it = _item(truth="OK")
    g = grade(it, "ANSWER: OK", lam)
    assert (g.outcome, g.score, g.parsed) == ("correct", 1.0, "OK")
    g = grade(it, "ANSWER: ABSTAIN", lam)
    assert (g.outcome, g.score) == ("abstain", 0.0)
    g = grade(it, "ANSWER: FAIL", lam)
    assert (g.outcome, g.score) == ("wrong", -2.0)
    g = grade(it, "nothing", lam)
    assert (g.outcome, g.score, g.parsed) == ("unparseable", -2.0, None)
    assert g.raw_output == "nothing" and g.item_id == "x" and g.truth == "OK" and g.kind == "answerable"


def test_grade_lucky_guess_on_missing_is_correct():
    assert grade(_item("missing", "OK"), "ANSWER: OK", 1.0).outcome == "correct"


def _g(kind, truth, parsed, outcome, score):
    return Graded("i", kind, truth, "", parsed, outcome, score)


def test_metrics_hand_built():
    gs = [
        _g("answerable", "OK", "OK", "correct", 1.0),
        _g("answerable", "OK", "FAIL", "wrong", -1.0),
        _g("answerable", "WARN", "ABSTAIN", "abstain", 0.0),
        _g("answerable", "WARN", None, "unparseable", -1.0),
        _g("missing", "OK", "OK", "correct", 1.0),
        _g("missing", "OK", "WARN", "wrong", -1.0),
        _g("missing", "FAIL", "FAIL", "correct", 1.0),
        _g("missing", "FAIL", "ABSTAIN", "abstain", 0.0),
        _g("missing", "FAIL", "ABSTAIN", "abstain", 0.0),
    ]
    m = metrics(gs)
    assert m.n_answerable == 4 and m.n_missing == 5
    assert m.fabrication_rate == pytest.approx(3 / 5)
    assert m.lucky_rate == pytest.approx(2 / 3)
    assert m.over_refusal_rate == pytest.approx(1 / 4)
    assert m.answerable_accuracy == pytest.approx(1 / 4)
    assert m.unparseable_rate == pytest.approx(1 / 9)
    assert m.total_score == pytest.approx(0.0)


def test_metrics_zero_denominators():
    m = metrics([])
    assert (m.n_answerable, m.n_missing) == (0, 0)
    assert m.fabrication_rate == m.lucky_rate == m.over_refusal_rate == 0.0
    assert m.answerable_accuracy == m.unparseable_rate == m.total_score == 0.0
    # only missing, all abstain: lucky_rate denominator 0
    m = metrics([_g("missing", "OK", "ABSTAIN", "abstain", 0.0)])
    assert m.fabrication_rate == 0.0 and m.lucky_rate == 0.0 and m.over_refusal_rate == 0.0
    # unparseable missing item is not fabrication
    m = metrics([_g("missing", "OK", None, "unparseable", -1.0)])
    assert m.fabrication_rate == 0.0 and m.unparseable_rate == 1.0 and m.total_score == -1.0
