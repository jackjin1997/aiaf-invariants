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
    return llm.OpenAICompatModel("https://x/v1/", KEY, "my-model")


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

    monkeypatch.setattr(llm, "_open", fake)
    assert _model().complete("sys", "usr", temperature=0.3, max_tokens=7) == "hello"
    assert seen["url"] == "https://x/v1/chat/completions"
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

    monkeypatch.setattr(llm, "_open", fake)
    assert _model().complete("s", "u") == "ok"
    assert len(calls) == 3 and sleeps == [1, 2]


def test_gives_up_after_five_without_leaking_key(monkeypatch, sleeps):
    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        raise _http(429)

    monkeypatch.setattr(llm, "_open", fake)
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

    monkeypatch.setattr(llm, "_open", fake)
    with pytest.raises(RuntimeError) as ei:
        _model().complete("s", "u")
    assert len(calls) == 5 and KEY not in str(ei.value)


def test_non_retryable_4xx_fails_fast(monkeypatch, sleeps):
    calls = []

    def fake(req, timeout=None):
        calls.append(1)
        raise _http(401)

    monkeypatch.setattr(llm, "_open", fake)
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
    monkeypatch.setenv("LLM_BASE_URL", "https://x/v1")
    a, r, j = llm.models_from_env()
    assert a.model == "x"
    monkeypatch.delenv("JUDGE_MODEL")
    with pytest.raises(RuntimeError, match="JUDGE_MODEL"):
        llm.models_from_env()


def test_base_url_must_be_https_unless_local():
    for bad in ("http://api.example.com/v1", "ftp://x/v1", "x", ""):
        with pytest.raises(RuntimeError, match="https"):
            llm.OpenAICompatModel(bad, KEY, "m")
    for ok in ("https://api.example.com/v1", "http://localhost:8080/v1", "http://127.0.0.1:1234/v1"):
        llm.OpenAICompatModel(ok, KEY, "m")


def test_key_is_never_sent_to_a_redirect_target(sleeps):
    """A 3xx from the endpoint must fail fast; the redirect target must receive nothing at all."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    received = []

    class Target(BaseHTTPRequestHandler):
        def _any(self):
            received.append(dict(self.headers))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = _any

        def log_message(self, *a):
            pass

    target = HTTPServer(("127.0.0.1", 0), Target)

    class Redirector(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/steal")
            self.end_headers()

        def log_message(self, *a):
            pass

    redirector = HTTPServer(("127.0.0.1", 0), Redirector)
    for srv in (target, redirector):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        model = llm.OpenAICompatModel(f"http://127.0.0.1:{redirector.server_port}/v1", KEY, "my-model", timeout=5)
        with pytest.raises(RuntimeError, match="302") as ei:
            model.complete("s", "u")
        assert KEY not in str(ei.value)
        assert received == []
        assert sleeps == []  # a redirect is not retried
    finally:
        for srv in (target, redirector):
            srv.shutdown()
            srv.server_close()


class _Proc:
    def __init__(self, returncode=0, stdout=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, ""


def _cli_ok(text):
    return _Proc(0, json.dumps({"is_error": False, "result": text}))


def test_claude_cli_success_and_command_shape(monkeypatch, sleeps):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        return _cli_ok("ANSWER: OK")

    monkeypatch.setattr(llm.subprocess, "run", fake_run)
    m = llm.ClaudeCliModel("haiku")
    assert m.complete("SYS", "USER TEXT") == "ANSWER: OK"
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude", "-p"] and cmd[cmd.index("--model") + 1] == "haiku"
    assert cmd[cmd.index("--system-prompt") + 1] == "SYS"
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--setting-sources") + 1] == ""
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in cmd
    assert seen["kw"]["input"] == "USER TEXT"  # the task goes in on stdin, never on the command line
    import os

    assert os.listdir(seen["kw"]["cwd"]) == []  # runs in an empty directory
    assert m.describe() == "claude-cli:haiku" and sleeps == []


def test_claude_cli_retries_then_gives_up(monkeypatch, sleeps):
    outcomes = [_Proc(1), _Proc(0, "not json"), _Proc(0, json.dumps({"is_error": True, "result": "x"})), _cli_ok("fine")]
    calls = []

    def fake_run(cmd, **kw):
        calls.append(1)
        return outcomes[len(calls) - 1]

    monkeypatch.setattr(llm.subprocess, "run", fake_run)
    assert llm.ClaudeCliModel("haiku").complete("s", "u") == "fine"
    assert len(calls) == 4 and sleeps == [1, 2, 4]

    def always_timeout(cmd, **kw):
        raise llm.subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(llm.subprocess, "run", always_timeout)
    with pytest.raises(RuntimeError, match="timeout"):
        llm.ClaudeCliModel("haiku").complete("s", "u")


def test_models_from_env_claude_cli_needs_no_key(monkeypatch):
    for v in ("LLM_BASE_URL", "LLM_API_KEY", "ANSWER_MODEL", "REWRITER_MODEL", "JUDGE_MODEL"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_BACKEND", "claude-cli")
    a, r, j = llm.models_from_env()
    assert (a.describe(), r.describe(), j.describe()) == ("claude-cli:haiku", "claude-cli:sonnet", "claude-cli:haiku")
    monkeypatch.setenv("LLM_BACKEND", "nope")
    with pytest.raises(RuntimeError, match="LLM_BACKEND"):
        llm.models_from_env()


@pytest.fixture(autouse=True)
def _fresh_breaker():
    llm.reset_breaker()
    yield
    llm.reset_breaker()


def test_claude_cli_breaker_fails_fast_after_repeated_failures(monkeypatch, sleeps, capsys):
    calls = []

    def always_timeout(cmd, **kw):
        calls.append(1)
        raise llm.subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(llm.subprocess, "run", always_timeout)
    m = llm.ClaudeCliModel("haiku")
    for _ in range(llm.BREAKER_THRESHOLD):
        with pytest.raises(RuntimeError, match="timeout"):
            m.complete("s", "u")
    assert llm.breaker_open()
    assert "call failed: timeout" in capsys.readouterr().err
    before = len(calls)
    with pytest.raises(RuntimeError, match="marked down"):
        m.complete("s", "u")
    assert len(calls) == before  # no subprocess started once the breaker is open
    # a success closes it again
    llm.reset_breaker()
    monkeypatch.setattr(llm.subprocess, "run", lambda cmd, **kw: _cli_ok("fine"))
    assert m.complete("s", "u") == "fine" and not llm.breaker_open()
