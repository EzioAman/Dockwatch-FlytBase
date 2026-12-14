"""One chat-completion call with fallback: Groq first; on a Groq rate limit (429), the same request goes to OpenRouter."""

import os
import time
from typing import Literal

import httpx
from groq import APIStatusError, Groq

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_groq: Groq | None = None
_groq_blocked_until = 0.0  # after a Groq 429, go straight to OpenRouter until then, so fallback calls don't wait on Groq first
DEFAULT_COOLDOWN_S = 60


class ProviderError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status  # 429 means every provider is rate limited


def cooldown_s() -> int:
    """Seconds left before Groq is tried again (0 when Groq is in use)."""
    return max(0, round(_groq_blocked_until - time.monotonic()))


def groq() -> Groq:
    global _groq
    if _groq is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ProviderError(500, "GROQ_API_KEY is not set on the server")
        # no SDK retries: it would sleep up to 60 s per retry on a 429 before we can switch to OpenRouter
        _groq = Groq(api_key=key, max_retries=0)
    return _groq


def complete(kind: Literal["vision", "text"], **request) -> tuple[dict, str]:
    """Return (assistant message as a dict, 'provider/model' that answered)."""
    global _groq_blocked_until
    model = os.getenv("VISION_MODEL" if kind == "vision" else "MODEL_NAME")
    if time.monotonic() < _groq_blocked_until and os.getenv("OPENROUTER_API_KEY"):
        return openrouter(**request)
    try:
        msg = groq().chat.completions.create(model=model, **request).choices[0].message
        return {"content": msg.content, "tool_calls": [c.model_dump() for c in msg.tool_calls or []]}, f"groq/{model}"
    except APIStatusError as e:
        if e.status_code != 429 or not os.getenv("OPENROUTER_API_KEY"):
            # Groq messages can embed whole failed generations; keep it short
            raise ProviderError(e.status_code, f"Groq error {e.status_code}: {str(e.message)[:200]}") from e
        try:
            wait = float(e.response.headers.get("retry-after", DEFAULT_COOLDOWN_S))
        except ValueError:
            wait = DEFAULT_COOLDOWN_S
        _groq_blocked_until = time.monotonic() + min(wait, 3600)
    return openrouter(**request)


def openrouter(**request) -> tuple[dict, str]:
    r = httpx.post(OPENROUTER_URL, timeout=120,
                   headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"},
                   json={"model": os.getenv("OPENROUTER_MODEL_NAME"), **request})
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200 or "choices" not in body:
        raise ProviderError(r.status_code if r.status_code != 200 else 502,
                            f"OpenRouter error {r.status_code}: {str(body.get('error', r.text))[:200]}")
    msg = body["choices"][0]["message"]
    # openrouter/free routes each request to some free model; record which one actually answered
    return {"content": msg.get("content"), "tool_calls": msg.get("tool_calls") or []}, f"openrouter/{body.get('model')}"
