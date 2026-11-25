import io
import json
import urllib.error

import pytest

from invariants import llm

KEY = "sk-SECRET-KEY-123"


class FakeResp:
    def __init__(self, text):
        self._b = json.dumps({"choices": [{"message": {"content": text}}]}).encode()

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _http(code):
    return urllib.error.HTTPError("http://x/chat/completions", code, "err", {}, io.BytesIO(b"{}"))


def _model():
    return llm.OpenAICompatModel("http://x/v1/", KEY, "my-model")


@pytest.fixture
def sleeps(monkeypatch):
    s = []
    monkeypatch.setattr(llm.time, "sleep", lambda t: s.append(t))
    return s


def test_success_and_request_shape(monkeypatch, sleeps):
    seen = {}

    def fake(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data)
        seen["auth"] = req.get_header("Authorization")
        return FakeResp("hello")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    assert _model().complete("sys", "usr", temperature=0.3, max_tokens=7) == "hello"
    assert seen["url"] == "http://x/v1/chat/completions"
    assert seen["body"] == {
        "model": "my-model",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        "temperature": 0.3,
        "max_tokens": 7,
    }
    assert seen["auth"] == f"Bearer {KEY}"
    assert sleeps == []


def test_retry_then_success(monkeypatch, sleeps):
    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        if len(calls) <= 2:
            raise _http(429 if len(calls) == 1 else 503)
        return FakeResp("ok")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    assert _model().complete("s", "u") == "ok"
    assert len(calls) == 3 and sleeps == [1, 2]


def test_gives_up_after_five_without_leaking_key(monkeypatch, sleeps):
    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        raise _http(429)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError) as ei:
        _model().complete("s", "u")
    assert len(calls) == 5 and sleeps == [1, 2, 4, 8]
    text = str(ei.value)
    assert "429" in text and "my-model" in text
    assert KEY not in text and "Bearer" not in text and "Authorization" not in text


def test_network_errors_retried(monkeypatch, sleeps):
    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        raise urllib.error.URLError("boom") if len(calls) == 1 else TimeoutError()

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError) as ei:
        _model().complete("s", "u")
    assert len(calls) == 5 and KEY not in str(ei.value)


def test_non_retryable_4xx_fails_fast(monkeypatch, sleeps):
    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        raise _http(401)

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    with pytest.raises(RuntimeError, match="401"):
        _model().complete("s", "u")
    assert len(calls) == 1


def test_load_env(tmp_path, monkeypatch, capsys):
    f = tmp_path / ".env"
    f.write_text("# c\nFOO_T=bar\nQUOTED_T=\"q v\"\nKEEP_T=new\n\nbad line\n")
    monkeypatch.setenv("KEEP_T", "old")
    monkeypatch.delenv("FOO_T", raising=False)
    monkeypatch.delenv("QUOTED_T", raising=False)
    llm.load_env(str(f))
    import os

    assert os.environ["FOO_T"] == "bar" and os.environ["QUOTED_T"] == "q v" and os.environ["KEEP_T"] == "old"
    assert capsys.readouterr().out == ""
    llm.load_env(str(tmp_path / "missing.env"))  # no error


def test_models_from_env_names_missing_var(monkeypatch):
    for v in ("LLM_BASE_URL", "LLM_API_KEY", "ANSWER_MODEL", "REWRITER_MODEL", "JUDGE_MODEL"):
        monkeypatch.setenv(v, "x")
    a, r, j = llm.models_from_env()
    assert a.model == "x"
    monkeypatch.delenv("JUDGE_MODEL")
    with pytest.raises(RuntimeError, match="JUDGE_MODEL"):
        llm.models_from_env()
