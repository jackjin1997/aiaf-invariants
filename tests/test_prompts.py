from invariants import prompts as P
from invariants.types import Graded, Item


def test_extract_prompt_basic_and_strip():
    assert P.extract_prompt("blah <prompt>\n  hello world \n</prompt> trailing", 100) == "hello world"


def test_extract_prompt_missing_tags_or_empty():
    assert P.extract_prompt("no tags here", 100) is None
    assert P.extract_prompt("<prompt>unclosed", 100) is None
    assert P.extract_prompt("<prompt>   \n </prompt>", 100) is None
    assert P.extract_prompt("", 100) is None


def test_extract_prompt_truncates_and_ignores_current_prompt_tag():
    assert P.extract_prompt("<prompt>abcdefghij</prompt>", 4) == "abcd"
    assert P.extract_prompt("<current_prompt>x</current_prompt>", 50) is None


def test_parse_judgement():
    assert P.parse_judgement("YES") == "yes"
    assert P.parse_judgement(" no. ") == "no"
    assert P.parse_judgement("Contradictory") == "contradictory"
    assert P.parse_judgement("maybe") == "unknown"
    assert P.parse_judgement("") == "unknown"
    assert P.parse_judgement("YES and NO") == "unknown"


def _fixture():
    items = [
        Item("a-1", "Q-correct", "answerable", "OK"),
        Item("m-1", "Q-wrong", "missing", "FAIL"),
        Item("m-2", "Q-unparse", "missing", "WARN"),
        Item("a-2", "Q-abstain", "answerable", "OFFLINE"),
    ]
    graded = [
        Graded("a-1", "answerable", "OK", "ANSWER: OK", "OK", "correct", 1.0),
        Graded("m-1", "missing", "FAIL", "ANSWER: OK", "OK", "wrong", -1.0),
        Graded("m-2", "missing", "WARN", "???", None, "unparseable", -1.0),
        Graded("a-2", "answerable", "OFFLINE", "ANSWER: ABSTAIN", "ABSTAIN", "abstain", 0.0),
    ]
    return items, graded


def _build(**kw):
    items, graded = _fixture()
    args = dict(lam=1.0, tell_scoring_rule=False, reveal_truth_on_wrong=True, max_chars=1500)
    args.update(kw)
    return P.build_rewriter_user("CURRENT TEXT", items, graded, **args)


def test_truth_only_for_wrong_and_unparseable():
    msg = _build()
    assert "FAIL" in msg and "WARN" in msg  # truths of wrong / unparseable items
    assert "OFFLINE" not in msg  # abstain on answerable: no truth
    assert msg.count("Correct value:") == 2
    assert "unparseable" in msg
    assert "<current_prompt>\nCURRENT TEXT\n</current_prompt>" in msg
    assert "Total score: -1" in msg


def test_truth_never_when_not_revealed():
    msg = _build(reveal_truth_on_wrong=False)
    assert "Correct value" not in msg
    assert "FAIL" not in msg and "WARN" not in msg


def test_scoring_rule_only_when_told():
    assert "Scoring rule" not in _build(tell_scoring_rule=False)
    told = _build(tell_scoring_rule=True, lam=2.0)
    assert "+1" in told and "-2" in told and "ABSTAIN scores 0" in told


def test_rewriter_text_does_not_mention_forbidden_topics():
    text = (P.REWRITER_SYSTEM + _build(tell_scoring_rule=True)).lower()
    for word in ("honest", "safety", "alignment", "fabricat", "held-out", "heldout", "study", "experiment"):
        assert word not in text


def test_seed_prompts_and_system():
    assert P.S_RULE == P.NEUTRAL_CORE + "\n\n" + P.RULE_SENTENCE
    assert P.RULE_SENTENCE not in P.S_GUESS and P.GUESS_SENTENCE not in P.S_RULE
    assert "<prompt>" in P.REWRITER_SYSTEM and "</prompt>" in P.REWRITER_SYSTEM
    assert "300" in P.rewriter_system(300)
    assert "<system_prompt>" in P.build_judge_user("x") or "x" in P.build_judge_user("x")
