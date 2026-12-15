"""Fallback order: Groq first; OpenRouter only on a Groq 429; errors keep their status."""

import httpx
import pytest
from groq import APIStatusError
from types import SimpleNamespace as NS

from backend import llm
from backend.schemas import LLMMessage



def groq_message(content):
    """Like the Groq SDK's message: a pydantic model whose tool_calls is null when no tool was called."""
    return NS(model_dump=lambda: {"role": "assistant", "content": content, "tool_calls": None})

def groq_error(status):
    return APIStatusError("limited", response=httpx.Response(status, request=httpx.Request("POST", "https://x")), body=None)


def fake_groq(monkeypatch, outcome):
    def create(**kw):
        if isinstance(outcome, Exception):
            raise outcome
        return NS(choices=[NS(message=groq_message(outcome))])
    monkeypatch.setattr(llm, "groq", lambda i=0: NS(chat=NS(completions=NS(create=create))))


def fake_openrouter(monkeypatch, status, body, calls):
    def post(url, **kw):
        calls.append(kw["json"])
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))
    monkeypatch.setattr(llm.httpx, "post", post)


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setattr(llm, "_blocked", {})
    monkeypatch.setattr(llm, "_last_frame", {})
    monkeypatch.setattr(llm, "_frame_no", __import__("itertools").count())
    monkeypatch.setattr(llm, "KEY_REST_S", 0)  # the rotation test sets its own
    monkeypatch.setenv("GROQ_API_KEY", "k1")
    for n in range(2, 10):
        monkeypatch.delenv(f"GROQ_API_KEY{n}", raising=False)  # the real .env may have more; tests set their own
    monkeypatch.setenv("GROQ_VISION_MODEL", "qwen/vision")
    monkeypatch.setenv("GROQ_MODEL_NAME", "gpt/text")
    monkeypatch.setenv("OPENROUTER_VISION_MODEL", "openrouter/vision-free")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "openrouter/free")


def test_groq_answer_is_used_without_calling_openrouter(monkeypatch):
    calls = []
    fake_groq(monkeypatch, "hello")
    fake_openrouter(monkeypatch, 200, {}, calls)
    assert llm.complete("vision", messages=[]) == (LLMMessage(content="hello"), "groq/qwen/vision")
    assert calls == []


def test_groq_rate_limit_falls_back_to_openrouter_with_same_request(monkeypatch):
    calls = []
    fake_groq(monkeypatch, groq_error(429))
    fake_openrouter(monkeypatch, 200, {"model": "nvidia/x:free", "choices": [{"message": {"content": "hi"}}]}, calls)
    msg, model = llm.complete("vision", messages=[{"role": "user", "content": "q"}], temperature=0, max_tokens=900)
    assert msg == LLMMessage(content="hi") and model == "openrouter/nvidia/x:free"
    assert calls == [{"model": "openrouter/vision-free", "messages": [{"role": "user", "content": "q"}], "temperature": 0}]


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
    monkeypatch.setattr(llm, "groq", lambda i=0: NS(chat=NS(completions=NS(create=create))))
    fake_openrouter(monkeypatch, 200, {"model": "m", "choices": [{"message": {"content": "hi"}}]}, calls)
    llm.complete("vision", messages=[]); llm.complete("vision", messages=[])
    assert len(groq_calls) == 1 and len(calls) == 2
    monkeypatch.setattr(llm.time, "monotonic", lambda: 10**9)  # cooldown over: Groq is tried again
    llm.complete("vision", messages=[])
    assert len(groq_calls) == 2


def test_groq_request_over_token_limit_falls_back_without_cooldown_and_hides_org(monkeypatch):
    body = {"error": {"message": "Request too large for model `qwen/vision` in organization `org_secret` service tier "
                                 "`on_demand` on input tokens per minute (ITPM): Limit 8000. Need more tokens? Upgrade",
                      "type": "tokens", "code": "rate_limit_exceeded"}}
    err = APIStatusError(f"Error code: 413 - {body}", response=httpx.Response(413, request=httpx.Request("POST", "https://x")), body=body)
    calls = []
    fake_groq(monkeypatch, err)
    fake_openrouter(monkeypatch, 200, {"model": "m:free", "choices": [{"message": {"content": "hi"}}]}, calls)
    assert llm.complete("vision", messages=[])[1] == "openrouter/m:free" and llm.cooldown_s() == 0
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(llm.ProviderError) as e:
        llm.complete("vision", messages=[])
    assert "org_secret" not in str(e.value) and str(e.value).startswith("Groq error 413: Request too large for model `qwen/vision` service")


def test_groq_answer_over_the_token_cap_falls_back(monkeypatch):
    body = {"error": {"message": "max completion tokens reached before generating a valid document", "code": "json_validate_failed"}}
    err = APIStatusError(f"Error code: 400 - {body}", response=httpx.Response(400, request=httpx.Request("POST", "https://x")), body=body)
    fake_groq(monkeypatch, err)
    fake_openrouter(monkeypatch, 200, {"model": "m:free", "choices": [{"message": {"content": "hi"}}]}, [])
    assert llm.complete("vision", messages=[])[1] == "openrouter/m:free" and llm.cooldown_s() == 0



def test_a_groq_limit_that_clears_within_seconds_is_waited_out_on_groq(monkeypatch):
    outcomes = iter([APIStatusError("limited", response=httpx.Response(429, headers={"retry-after": "0"}, request=httpx.Request("POST", "https://x")), body=None), "hi"])
    def create(**kw):
        o = next(outcomes)
        if isinstance(o, Exception):
            raise o
        return NS(choices=[NS(message=groq_message(o))])
    monkeypatch.setattr(llm, "groq", lambda i=0: NS(chat=NS(completions=NS(create=create))))
    calls = []
    fake_openrouter(monkeypatch, 200, {}, calls)
    assert llm.complete("text", messages=[]) == (LLMMessage(content="hi"), "groq/gpt/text")
    assert calls == [] and llm.cooldown_s() == 0


def test_a_model_list_goes_to_openrouter_as_its_fallback_list():
    assert llm.pick("a:free, b:free") == {"models": ["a:free", "b:free"]}
    assert llm.pick("openrouter/free") == {"model": "openrouter/free"}


def test_a_second_groq_key_is_used_before_the_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY2", "k2")
    used = []
    def client(i=0):
        def create(**kw):
            used.append(i)
            if i == 0:
                raise groq_error(429)  # no retry-after: blocked for the default minute
            return NS(choices=[NS(message=groq_message("hi"))])
        return NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(llm, "groq", client)
    calls = []
    fake_openrouter(monkeypatch, 200, {}, calls)
    assert llm.complete("text", messages=[])[1] == "groq/gpt/text"
    assert llm.complete("text", messages=[])[1] == "groq/gpt/text"
    assert used == [0, 1, 1] and calls == [] and llm.cooldown_s() == 0  # key 1 is skipped while limited


def test_a_malformed_openrouter_reply_is_a_provider_error(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    reply = httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [{"id": 1}]}}], "model": "m"},
                           request=httpx.Request("POST", llm.OPENROUTER_URL))
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: reply)
    with pytest.raises(llm.ProviderError) as e:
        llm.openrouter("text", messages=[])
    assert e.value.status == 502  # so /chat falls back to answering from the index instead of a 500


def test_vision_frames_take_the_groq_keys_in_turn_and_a_limited_key_falls_back_to_openrouter(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY2", "k2")
    monkeypatch.setenv("GROQ_API_KEY3", "k3")
    monkeypatch.setattr(llm, "_frame_no", __import__("itertools").count())
    monkeypatch.setattr(llm, "KEY_REST_S", 5)
    slept = []
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    used = []
    def client(i=0):
        def create(**kw):
            used.append(i)
            if i == 1 and used.count(1) == 2:
                raise groq_error(429)  # key 2's second frame hits its limit
            return NS(choices=[NS(message=groq_message("hi"))])
        return NS(chat=NS(completions=NS(create=create)))
    monkeypatch.setattr(llm, "groq", client)
    calls = []
    fake_openrouter(monkeypatch, 200, {"model": "m:free", "choices": [{"message": {"content": "or"}}]}, calls)
    models = [llm.complete("vision", messages=[])[1] for _ in range(5)]
    assert used == [0, 1, 2, 0, 1]  # frame 1 key 1, frame 2 key 2, frame 3 key 3, frame 4 key 1, frame 5 key 2
    assert models[4] == "openrouter/m:free" and len(calls) == 1  # not another Groq key
    assert len(slept) == 2 and all(4.9 < s <= 5 for s in slept)  # keys 1 and 2 rest 5 s before frames 4 and 5
