"""Fallback order: Groq first; OpenRouter only on a Groq 429; errors keep their status."""

import httpx
import pytest
from groq import APIStatusError
from types import SimpleNamespace as NS

from backend import llm


def groq_error(status):
    return APIStatusError("limited", response=httpx.Response(status, request=httpx.Request("POST", "https://x")), body=None)


def fake_groq(monkeypatch, outcome):
    def create(**kw):
        if isinstance(outcome, Exception):
            raise outcome
        return NS(choices=[NS(message=NS(content=outcome, tool_calls=None))])
    monkeypatch.setattr(llm, "groq", lambda: NS(chat=NS(completions=NS(create=create))))


def fake_openrouter(monkeypatch, status, body, calls):
    def post(url, **kw):
        calls.append(kw["json"])
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))
    monkeypatch.setattr(llm.httpx, "post", post)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setattr(llm, "_groq_blocked_until", 0.0)
    monkeypatch.setenv("VISION_MODEL", "qwen/vision")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "openrouter/free")


def test_groq_answer_is_used_without_calling_openrouter(monkeypatch):
    calls = []
    fake_groq(monkeypatch, "hello")
    fake_openrouter(monkeypatch, 200, {}, calls)
    assert llm.complete("vision", messages=[]) == ({"content": "hello", "tool_calls": []}, "groq/qwen/vision")
    assert calls == []


def test_groq_rate_limit_falls_back_to_openrouter_with_same_request(monkeypatch):
    calls = []
    fake_groq(monkeypatch, groq_error(429))
    fake_openrouter(monkeypatch, 200, {"model": "nvidia/x:free", "choices": [{"message": {"content": "hi"}}]}, calls)
    msg, model = llm.complete("vision", messages=[{"role": "user", "content": "q"}], temperature=0)
    assert msg == {"content": "hi", "tool_calls": []} and model == "openrouter/nvidia/x:free"
    assert calls == [{"model": "openrouter/free", "messages": [{"role": "user", "content": "q"}], "temperature": 0}]


def test_other_groq_errors_do_not_fall_back(monkeypatch):
    calls = []
    fake_groq(monkeypatch, groq_error(400))
    fake_openrouter(monkeypatch, 200, {}, calls)
    with pytest.raises(llm.ProviderError) as e:
        llm.complete("text", messages=[])
    assert e.value.status == 400 and calls == []


def test_both_rate_limited_reports_429(monkeypatch):
    fake_groq(monkeypatch, groq_error(429))
    fake_openrouter(monkeypatch, 429, {"error": {"message": "slow down"}}, [])
    with pytest.raises(llm.ProviderError) as e:
        llm.complete("text", messages=[])
    assert e.value.status == 429


def test_after_a_groq_429_groq_is_skipped_until_retry_after(monkeypatch):
    calls, groq_calls = [], []
    err = APIStatusError("limited", response=httpx.Response(429, headers={"retry-after": "30"}, request=httpx.Request("POST", "https://x")), body=None)
    def create(**kw):
        groq_calls.append(1); raise err
    monkeypatch.setattr(llm, "groq", lambda: NS(chat=NS(completions=NS(create=create))))
    fake_openrouter(monkeypatch, 200, {"model": "m", "choices": [{"message": {"content": "hi"}}]}, calls)
    llm.complete("vision", messages=[]); llm.complete("vision", messages=[])
    assert len(groq_calls) == 1 and len(calls) == 2
    monkeypatch.setattr(llm.time, "monotonic", lambda: 10**9)  # cooldown over: Groq is tried again
    llm.complete("vision", messages=[])
    assert len(groq_calls) == 2
