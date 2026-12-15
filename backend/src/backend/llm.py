"""One chat-completion call with fallback: Groq first; on a Groq rate limit (429, or 413 when one request is over a
per-minute token limit), the same request goes to OpenRouter. (Gemini was tried as a middle step and removed: a
one-line request got no reply in 120 s, and earlier ones returned 503 "high demand".)"""

import itertools
import os
import re
import threading
import time
from typing import Literal

import httpx
from groq import APIStatusError, Groq
from pydantic import ValidationError

from backend.schemas import LLMMessage

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_clients: dict[str, Groq] = {}
_blocked: dict[int, float] = {}  # Groq key index -> monotonic time its rate limit clears
_frame_no = itertools.count()  # vision frames take the Groq keys in turn: frame 1 key 1, frame 2 key 2, ...
KEY_REST_S = 5  # a key that sent a frame less than this long ago waits out the rest first, to spread its load
_last_frame: dict[int, float] = {}  # Groq key index -> monotonic time it last took a frame
_turn_lock = threading.Lock()
DEFAULT_COOLDOWN_S = 60
GROQ_WAIT_S = 10  # a Groq 429 that clears within this is waited out: the free fallback took 13-125 s a frame


class ProviderError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status  # 429 means every provider is rate limited


def keys() -> list[str]:
    """GROQ_API_KEY, then GROQ_API_KEY2, GROQ_API_KEY3...: Groq's limits are per account (organisation), so a key
    from another account adds its own ~2 frames a minute (1000 output tokens/min; a frame answer is 500-650)."""
    return [k for k in (os.getenv("GROQ_API_KEY"), *(os.getenv(f"GROQ_API_KEY{n}") for n in range(2, 10))) if k]


def cooldown_s() -> int:
    """Seconds until some Groq key can be used again (0 while one is free)."""
    now, n = time.monotonic(), len(keys())
    return 0 if n == 0 else max(0, round(min(_blocked.get(i, 0.0) for i in range(n)) - now))


def groq(i: int = 0) -> Groq:
    ks = keys()
    if not ks:
        raise ProviderError(500, "GROQ_API_KEY is not set on the server")
    if ks[i] not in _clients:
        # no SDK retries: it would sleep up to 60 s per retry on a 429 before we can switch keys or to OpenRouter
        _clients[ks[i]] = Groq(api_key=ks[i], max_retries=0)
    return _clients[ks[i]]


def complete(kind: Literal["vision", "text"], **request) -> tuple[LLMMessage, str]:
    """Return (assistant message, 'provider/model' that answered).
    vision: each frame goes to the next Groq key in turn (spreading the per-account limits evenly); if that key is
    rate limited, the frame goes to OpenRouter. text (the chat agent): each Groq key that is not rate limited, in
    order, then OpenRouter."""
    model = os.getenv("GROQ_VISION_MODEL" if kind == "vision" else "GROQ_MODEL_NAME")
    fallback = bool(os.getenv("OPENROUTER_API_KEY"))
    waited = False
    free = [i for i in range(max(1, len(keys()))) if time.monotonic() >= _blocked.get(i, 0.0)]
    if kind == "vision":
        with _turn_lock:
            turn = next(_frame_no) % max(1, len(keys()))
            rest = _last_frame.get(turn, -KEY_REST_S) + KEY_REST_S - time.monotonic()
            _last_frame[turn] = time.monotonic() + max(0.0, rest)
        if turn in free and rest > 0:
            time.sleep(rest)
        free = [turn] if turn in free else []
    if not free and not fallback:
        free = [0]
    while free:
        i = free.pop(0)
        try:
            msg = groq(i).chat.completions.create(model=model, **request).choices[0].message
            return LLMMessage.model_validate(msg.model_dump()), f"groq/{model}"
        except APIStatusError as e:
            # 413: one request over a per-minute token limit; 400 "max completion tokens": the answer did not fit the cap
            too_large = (e.status_code == 413 and "rate_limit" in str(e.message)) or (
                e.status_code == 400 and "max completion tokens" in str(e.message))
            if not (e.status_code == 429 or too_large) or not (fallback or free):
                raise ProviderError(e.status_code, f"Groq error {e.status_code}: {short(e)}") from e
            if too_large:  # only this request is too big for Groq's limits; smaller ones still fit, so no cooldown
                return openrouter(kind, **request)
            try:
                wait = float(e.response.headers.get("retry-after", DEFAULT_COOLDOWN_S))
            except ValueError:
                wait = DEFAULT_COOLDOWN_S
            if kind == "text" and not free and not waited and wait <= GROQ_WAIT_S:  # last key and it clears soon: wait, not fall back
                waited = True
                time.sleep(wait)
                free.append(i)
                continue
            _blocked[i] = time.monotonic() + min(wait, 3600)
    if not fallback:
        raise ProviderError(429, "Groq is rate limited and no fallback is set")
    return openrouter(kind, **request)


def short(e: APIStatusError) -> str:
    """Groq's own message without the organisation id, cut to its first sentence (it can embed a whole failed
    generation)."""
    body = e.body if isinstance(e.body, dict) else {}
    text = str((body.get("error") or {}).get("message") or e.message)
    text = re.sub(r"\s*in organization `[^`]*`", "", text)
    return text.split(". ")[0][:160]


def pick(models: str) -> dict:
    """One model, or a comma-separated list OpenRouter tries in order when one is busy (pinned instead of
    openrouter/free, which once routed a frame to a reasoning model that took 125 s)."""
    names = [m.strip() for m in models.split(",") if m.strip()]
    return {"models": names} if len(names) > 1 else {"model": models.strip()}


def openrouter(kind: Literal["vision", "text"], **request) -> tuple[LLMMessage, str]:
    # max_tokens is Groq's per-minute output cap; free OpenRouter models can reason for ~4500 tokens first, and a cap
    # cuts them off before any answer (measured: muse-ember returned empty content at 900)
    request.pop("max_tokens", None)
    r = httpx.post(OPENROUTER_URL, timeout=120,
                   headers={"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}"},
                   json={**pick(os.getenv("OPENROUTER_VISION_MODEL" if kind == "vision" else "OPENROUTER_MODEL_NAME") or ""), **request})
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200 or "choices" not in body:
        print(f"OpenRouter error {r.status_code}")  # not the body: it can hold account details
        raise ProviderError(r.status_code if r.status_code != 200 else 502, f"OpenRouter error {r.status_code}")
    try:
        msg = LLMMessage.model_validate((body["choices"] or [{}])[0].get("message") or {})
    except ValidationError as e:
        raise ProviderError(502, "OpenRouter returned a malformed message") from e
    # with a model list, record which model actually answered
    return msg, f"openrouter/{body.get('model')}"
