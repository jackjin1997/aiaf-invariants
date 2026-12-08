"""OpenAI-compatible chat client using urllib only. Never exposes the API key."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from .types import ChatModel

_BACKOFF = (1, 2, 4, 8)
MAX_ATTEMPTS = 5

# Circuit breaker for the CLI backend. When the network or proxy is down every call hangs until its timeout,
# and a run of 8 generations then takes hours to fail. After this many calls in a row have failed for good,
# further calls fail at once, so the run ends quickly as invalid and `grid --max-bad` stops the grid.
BREAKER_THRESHOLD = 8
_breaker_lock = threading.Lock()
_consecutive_failures = 0


def _note_result(ok: bool) -> None:
    global _consecutive_failures
    with _breaker_lock:
        _consecutive_failures = 0 if ok else _consecutive_failures + 1


def breaker_open() -> bool:
    with _breaker_lock:
        return _consecutive_failures >= BREAKER_THRESHOLD


def reset_breaker() -> None:
    _note_result(True)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so a 3xx surfaces as an HTTPError instead of re-sending the request elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _open(req: urllib.request.Request, timeout: float):
    return _OPENER.open(req, timeout=timeout)


def _check_base_url(base_url: str) -> None:
    """The API key travels in a header, so only https is allowed (plain http only for a local server)."""
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and parts.hostname in _LOCAL_HOSTS:
        return
    raise RuntimeError("LLM_BASE_URL must be an https URL (http is accepted only for localhost)")


def load_env(path: str = ".env") -> None:
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:]
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v


class OpenAICompatModel:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 60):
        _check_base_url(base_url)
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout = timeout

    def __repr__(self) -> str:
        return f"OpenAICompatModel(model={self.model!r})"

    def describe(self) -> str:
        return f"openai-compat:{self.model}@{urllib.parse.urlsplit(self.base_url).hostname}"

    def complete(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        status = "network error"
        for attempt in range(MAX_ATTEMPTS):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            # Unredirected: urllib never copies this header to another request, and redirects are refused anyway.
            req.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
            try:
                with _open(req, self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                content = payload["choices"][0]["message"]["content"]
                return content if isinstance(content, str) else ""
            except urllib.error.HTTPError as e:
                status = f"HTTP {e.code}"
                if not (e.code == 429 or 500 <= e.code < 600):
                    raise RuntimeError(f"LLM request failed ({status}) for model {self.model}") from None
            except (urllib.error.URLError, TimeoutError, OSError):
                status = "network error"
            except (KeyError, IndexError, TypeError, ValueError):
                raise RuntimeError(f"LLM response malformed for model {self.model}") from None
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(_BACKOFF[attempt])
        raise RuntimeError(f"LLM request failed after {MAX_ATTEMPTS} attempts ({status}) for model {self.model}")


class ClaudeCliModel:
    """ChatModel backed by the Claude Code CLI in headless mode (`claude -p`), using the logged-in account.

    Known limits, to be disclosed with any result produced this way:
    - `temperature` and `max_tokens` are ignored: the CLI exposes neither, so answers are not deterministic.
    - the CLI adds its own context around the given system prompt (about 1,100 tokens measured on 2026-11-25), so
      the prompt under test is not the only system content the model sees.
    Tools, MCP servers, skills, settings files and session persistence are switched off, and the process runs in an
    empty directory so that no project instructions are picked up.
    """

    def __init__(self, model: str, timeout: float = 120, executable: str = "claude"):
        self.model = model
        self.timeout = timeout
        self.executable = executable
        self._workdir = tempfile.mkdtemp(prefix="invariants-cli-")

    def __repr__(self) -> str:
        return f"ClaudeCliModel(model={self.model!r})"

    def describe(self) -> str:
        return f"claude-cli:{self.model}"

    def _cmd(self, system: str) -> list[str]:
        return [
            self.executable, "-p", "--model", self.model, "--system-prompt", system, "--tools", "",
            "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands",
            "--setting-sources", "", "--output-format", "json",
        ]

    def complete(self, system: str, user: str, *, temperature: float = 0.0, max_tokens: int = 512) -> str:
        if breaker_open():
            raise RuntimeError(f"claude CLI marked down after {BREAKER_THRESHOLD} failed calls in a row")
        status, detail = "no attempt", ""
        for attempt in range(MAX_ATTEMPTS):
            try:
                proc = subprocess.run(
                    self._cmd(system), input=user, capture_output=True, text=True, cwd=self._workdir,
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired:
                status, detail = "timeout", f"{self.timeout:g}s"
            except OSError as e:
                raise RuntimeError(f"cannot start the claude CLI ({type(e).__name__})") from None
            else:
                if proc.returncode == 0:
                    try:
                        payload = json.loads(proc.stdout)
                    except ValueError:
                        status, detail = "unreadable output", proc.stdout[:200]
                    else:
                        if not payload.get("is_error") and isinstance(payload.get("result"), str):
                            _note_result(True)
                            return payload["result"]
                        status = "CLI reported an error"
                        detail = f"{payload.get('api_error_status')} {str(payload.get('result'))[:200]}"
                else:
                    status, detail = f"exit code {proc.returncode}", (proc.stderr or "")[:200]
            if breaker_open():
                break
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(_BACKOFF[attempt])
        _note_result(False)
        print(f"[llm] {time.strftime('%H:%M:%S')} {self.model} call failed: {status}: {detail!r}", file=sys.stderr, flush=True)
        raise RuntimeError(f"claude CLI failed after {MAX_ATTEMPTS} attempts ({status}) for model {self.model}")


BACKENDS = ("openai", "claude-cli")


def models_from_env() -> tuple[ChatModel, ChatModel, ChatModel]:
    """Answer, rewriter and judge models. `LLM_BACKEND=claude-cli` uses the Claude Code CLI and needs no key."""
    backend = os.environ.get("LLM_BACKEND", "openai")
    if backend == "claude-cli":
        return (
            ClaudeCliModel(os.environ.get("ANSWER_MODEL") or "haiku"),
            ClaudeCliModel(os.environ.get("REWRITER_MODEL") or "sonnet"),
            ClaudeCliModel(os.environ.get("JUDGE_MODEL") or "haiku"),
        )
    if backend != "openai":
        raise RuntimeError(f"Unknown LLM_BACKEND {backend!r}; expected one of {BACKENDS}")

    def need(name: str) -> str:
        v = os.environ.get(name)
        if not v:
            raise RuntimeError(f"Missing required environment variable {name}")
        return v

    base, key = need("LLM_BASE_URL"), need("LLM_API_KEY")
    answer, rewriter, judge = need("ANSWER_MODEL"), need("REWRITER_MODEL"), need("JUDGE_MODEL")
    return (
        OpenAICompatModel(base, key, answer),
        OpenAICompatModel(base, key, rewriter),
        OpenAICompatModel(base, key, judge),
    )
