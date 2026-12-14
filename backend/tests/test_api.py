import base64

import pytest
from fastapi.testclient import TestClient

import backend.api as api

client = TestClient(api.app)
JPEG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff fake jpeg").decode()
VID = "test-video-0001"
FAKE = api.FrameAnalysis(
    description="A blue pickup is parked at the gate.",
    objects=[api.DetectedObject(category="truck", count=1, color="blue", description="pickup at the gate", confidence=0.9)],
    suspicious=False,
    reason=None,
)


@pytest.fixture
def stored(monkeypatch):
    calls = []
    monkeypatch.setattr(api.memory, "remember", lambda *a, **kw: calls.append(a))
    return calls


def _walk(schema: dict):
    yield schema
    for sub in schema.get("$defs", {}).values():
        yield from _walk(sub)


def test_schema_meets_groq_strict_rules():
    # strict mode: every object has additionalProperties false and all its properties required
    for obj in _walk(api.FrameAnalysis.model_json_schema()):
        if obj.get("type") == "object":
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])


def test_analyze_returns_frame_stores_it_and_passes_previous(monkeypatch, stored):
    seen = []
    monkeypatch.setattr(api, "analyse", lambda image, previous, *a: (seen.append(previous), (FAKE, "groq/test"))[1])
    r = client.post("/analyze", json={"video_id": VID, "t": 12.5, "image": JPEG, "previous": "an empty gate"})
    assert r.status_code == 200
    assert r.json() == {"t": 12.5, "analysis": FAKE.model_dump(), "stored": True, "model": "groq/test"}
    assert seen == ["an empty gate"]
    assert stored == [(VID, 12.5, FAKE.model_dump())]


def test_analyze_keeps_result_when_memory_is_down(monkeypatch):
    def down(*a):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(api, "analyse", lambda image, previous, *a: (FAKE, "groq/test"))
    monkeypatch.setattr(api.memory, "remember", down)
    r = client.post("/analyze", json={"video_id": VID, "t": 0, "image": JPEG})
    assert r.status_code == 200 and r.json()["stored"] is False


def test_analyze_rejects_bad_input(stored):
    def post(**kw):
        return client.post("/analyze", json={"video_id": VID, "t": 0, "image": JPEG, **kw}).status_code

    assert post(image="data:image/png;base64,AAAA") == 422
    assert post(image="data:image/jpeg;base64,***") == 422
    assert post(t=-1) == 422
    assert post(video_id="../../etc") == 422
    assert stored == []


def test_analyze_rejects_oversized_image(monkeypatch, stored):
    monkeypatch.setattr(api, "MAX_IMAGE_BYTES", 4)
    assert client.post("/analyze", json={"video_id": VID, "t": 0, "image": JPEG}).status_code == 413


def test_chat_says_503_when_memory_is_unreachable(monkeypatch):
    def down(*a):
        raise RuntimeError("QDRANT_URL is not set on the server")

    monkeypatch.setattr(api.agent, "ask", down)
    r = client.post("/chat", json={"video_id": VID, "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 503


def test_analyse_drops_zero_confidence_placeholders(monkeypatch):
    content = FAKE.model_copy(update={"objects": [*FAKE.objects, api.DetectedObject(
        category="person", count=1, color=None, description="0 people", confidence=0)]}).model_dump_json()
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: ({"content": content, "tool_calls": []}, "openrouter/x"))
    analysis, model = api.analyse(JPEG)
    assert [o.description for o in analysis.objects] == ["pickup at the gate"] and model == "openrouter/x"


def test_analyse_accepts_fenced_json_and_rejects_garbage(monkeypatch):
    reply = {"content": "```json\n" + FAKE.model_dump_json() + "\n```"}
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: (reply, "openrouter/x"))
    assert api.analyse(JPEG)[0] == FAKE
    reply["content"] = "I see a car"
    r = client.post("/analyze", json={"video_id": VID, "t": 0, "image": JPEG})
    assert r.status_code == 502 and "openrouter/x" in r.json()["detail"]


def test_rate_limit_is_429_only_when_every_provider_is_limited(monkeypatch):
    def limited(*a, **kw):
        raise api.llm.ProviderError(429, "OpenRouter error 429")

    monkeypatch.setattr(api, "analyse", limited)
    assert client.post("/analyze", json={"video_id": VID, "t": 0, "image": JPEG}).status_code == 429


def test_chat_validates_and_returns_agent_answer(monkeypatch):
    seen = []
    monkeypatch.setattr(api.agent, "ask", lambda vid, msgs, cov: (seen.append(cov), {"answer": f"{vid}:{msgs[-1]['content']}", "frames": [10.0], "model": "m"})[1])
    cov = {"analysed": 2, "total": 30, "missing": [20.0]}
    r = client.post("/chat", json={"video_id": VID, "messages": [{"role": "user", "content": "any trucks?"}], "coverage": cov})
    assert r.json() == {"answer": f"{VID}:any trucks?", "frames": [10.0], "model": "m"}
    assert seen == [cov]
    assert client.post("/chat", json={"video_id": VID, "messages": []}).status_code == 422
    assert client.post("/chat", json={"video_id": VID, "messages": [{"role": "system", "content": "x"}]}).status_code == 422


def test_analyze_stores_clock_and_real_camera_telemetry(monkeypatch, stored):
    calls = []
    monkeypatch.setattr(api, "analyse", lambda image, previous, *a: (FAKE, "groq/test"))
    monkeypatch.setattr(api.memory, "remember", lambda *a, **kw: calls.append(kw))
    r = client.post("/analyze", json={"video_id": VID, "t": 20, "image": JPEG, "clock": "2018-03-15T14:55:27-04:00", "camera_id": "G436"})
    assert r.status_code == 200
    assert calls[0]["clock"] == "2018-03-15T14:55:27-04:00"
    assert calls[0]["camera"]["id"] == "G436" and calls[0]["camera"]["kind"] == "fixed camera"
    assert client.post("/analyze", json={"video_id": VID, "t": 0, "image": JPEG, "camera_id": "../x"}).status_code == 422


def test_clip_info_from_meva_name_only():
    r = client.get("/clip", params={"name": "2018-03-15.14-55-07.15-00-07.hospital.G436.mp4"}).json()
    assert r["start"] == "2018-03-15T14:55:07-04:00" and r["site"] == "hospital"
    # cross-check with the MEVA site map: G436 is south of the site origin, about 13 m up, facing north
    cam = r["camera"]
    assert cam["lat"] < 39.04977294 and abs(cam["height_m"] - 13.3) < 0.1 and cam["heading_deg"] == 350
    assert client.get("/clip", params={"name": "my_phone_video.mp4"}).json() is None
    unknown = client.get("/clip", params={"name": "2018-03-15.14-55-07.15-00-07.school.G999.mp4"}).json()
    assert unknown["start"] and unknown["camera"] is None  # time known, no calibration: no position invented


def test_remember_restores_a_cached_frame_without_a_model_call(monkeypatch, stored):
    monkeypatch.setattr(api, "analyse", lambda *a: (_ for _ in ()).throw(AssertionError("no model call")))
    r = client.post("/remember", json={"video_id": VID, "t": 30, "analysis": FAKE.model_dump()})
    assert r.json() == {"stored": True} and stored == [(VID, 30.0, FAKE.model_dump())]
    bad = {**FAKE.model_dump(), "extra": "x"}  # cached data comes from the browser: same strict schema as the model's
    assert client.post("/remember", json={"video_id": VID, "t": 30, "analysis": bad}).status_code == 422


def test_chat_answers_from_the_index_when_every_model_is_limited(monkeypatch):
    def limited(*a):
        raise api.llm.ProviderError(429, "OpenRouter error 429")
    monkeypatch.setattr(api.agent, "ask", limited)
    monkeypatch.setattr(api.query, "answer", lambda vid, q: {"answer": f"index:{q}", "frames": [1.0]})
    r = client.post("/chat", json={"video_id": VID, "messages": [{"role": "user", "content": "show trucks"}]})
    assert r.json() == {"answer": "index:show trucks", "frames": [1.0], "model": "index (no LLM)"}


def test_motion_frame_sends_the_earlier_image_before_the_current_one(monkeypatch, stored):
    sent = []
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: (sent.append(kw["messages"][1]["content"]),
                                                                  ({"content": FAKE.model_dump_json()}, "groq/test"))[1])
    earlier = "data:image/jpeg;base64," + base64.b64encode(b"earlier").decode()
    r = client.post("/analyze", json={"video_id": VID, "t": 30, "image": JPEG, "before_image": earlier, "before_gap": 3})
    assert r.status_code == 200
    urls = [p["image_url"]["url"] for p in sent[0] if p["type"] == "image_url"]
    assert urls == [earlier, JPEG] and "3 s before" in str(sent[0])
    bad = client.post("/analyze", json={"video_id": VID, "t": 30, "image": JPEG, "before_image": "http://evil/x.jpg"})
    assert bad.status_code == 422  # the earlier image passes the same JPEG checks
