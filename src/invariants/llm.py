"""OpenAI-compatible chat client using urllib only. Never exposes the API key."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from .types import ChatModel

_BACKOFF = (1, 2, 4, 8)
MAX_ATTEMPTS = 5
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


def models_from_env() -> tuple[ChatModel, ChatModel, ChatModel]:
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
