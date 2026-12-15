import json
import base64
import json
import os

import pytest
from fastapi.testclient import TestClient

import backend.api as api
from backend.schemas import LLMMessage

client = TestClient(api.app)
JPEG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff fake jpeg").decode()
VID = "test-video-0001"
FAKE = api.FrameAnalysis(
    description="A blue pickup is parked at the gate.",
    objects=[api.DetectedObject(category="truck", count=1, color="blue", description="pickup at the gate", confidence=0.9, name="blue pickup")],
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


def test_analyze_returns_frame_stores_it_and_passes_history(monkeypatch, stored):
    seen = []
    monkeypatch.setattr(api, "analyse", lambda image, history, *a: (seen.append(history), (FAKE, "groq/test"))[1])
    history = [{"t": 3.0, "analysis": FAKE.model_dump()}]
    r = client.post("/analyze", json={"video_id": VID, "t": 12.5, "image": JPEG, "history": history})
    assert r.status_code == 200
    assert r.json() == {"t": 12.5, "analysis": FAKE.model_dump(), "stored": True, "model": "groq/test"}
    assert [h.model_dump() for h in seen[0]] == history
    assert stored == [(VID, 12.5, FAKE.model_dump())]
    # strict: an extra field or a fourth frame is refused before any model call
    bad = [{"t": 1.0, "analysis": {**FAKE.model_dump(), "extra": 1}}]
    assert client.post("/analyze", json={"video_id": VID, "t": 1, "image": JPEG, "history": bad}).status_code == 422
    assert client.post("/analyze", json={"video_id": VID, "t": 1, "image": JPEG, "history": history * 4}).status_code == 422
    assert len(seen) == 1


def test_analyze_keeps_result_when_memory_is_down(monkeypatch):
    def down(*a):
        raise ConnectionError("qdrant down")

    monkeypatch.setattr(api, "analyse", lambda image, history, *a: (FAKE, "groq/test"))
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
        category="person", count=1, color=None, description="0 people", confidence=0, name="nobody")]}).model_dump_json()
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: (LLMMessage(content=content), "openrouter/x"))
    analysis, model = api.analyse(JPEG)
    assert [o.description for o in analysis.objects] == ["pickup at the gate"] and model == "openrouter/x"


def test_analyse_accepts_fenced_json_and_rejects_garbage(monkeypatch):
    reply = LLMMessage(content="```json\n" + FAKE.model_dump_json() + "\n```")
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: (reply, "openrouter/x"))
    assert api.analyse(JPEG)[0] == FAKE
    reply.content = "I see a car"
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
    monkeypatch.setattr(api, "analyse", lambda image, history, *a: (FAKE, "groq/test"))
    monkeypatch.setattr(api.memory, "remember", lambda *a, **kw: calls.append(kw))
    r = client.post("/analyze", json={"video_id": VID, "t": 20, "image": JPEG, "clock": "2018-03-15T14:55:27-04:00", "camera_id": "G436"})
    assert r.status_code == 200
    assert calls[0]["clock"] == "2018-03-15T14:55:27-04:00"
    assert calls[0]["camera"]["id"] == "G436" and calls[0]["camera"]["kind"] == "docked drone, on station"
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
                                                                  (LLMMessage(content=FAKE.model_dump_json()), "groq/test"))[1])
    earlier = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff earlier").decode()
    r = client.post("/analyze", json={"video_id": VID, "t": 30, "image": JPEG, "before_image": earlier, "before_gap": 3})
    assert r.status_code == 200
    urls = [p["image_url"]["url"] for p in sent[0] if p["type"] == "image_url"]
    assert urls == [earlier, JPEG] and "3 s before" in str(sent[0])
    bad = client.post("/analyze", json={"video_id": VID, "t": 30, "image": JPEG, "before_image": "http://evil/x.jpg"})
    assert bad.status_code == 422  # the earlier image passes the same JPEG checks


def test_track_upload_starts_one_job_and_reports_it(monkeypatch):
    runs = []
    monkeypatch.setattr(api.tracking, "JOBS", {})
    def run(vid, path, start):
        runs.append((vid, open(path, "rb").read(), start))
        os.unlink(path)  # the real job deletes the upload when it ends
    monkeypatch.setattr(api.tracking, "run", run)
    files = {"video": ("clip.mp4", b"fake video bytes", "video/mp4")}
    r = client.post("/track", data={"video_id": VID, "start": "2018-03-07T11:55:01-05:00"}, files=files)
    assert r.status_code == 200 and r.json()["status"] == "running"
    assert runs[0][0] == VID and runs[0][1] == b"fake video bytes" and runs[0][2].isoformat() == "2018-03-07T11:55:01-05:00"
    client.post("/track", data={"video_id": VID}, files=files)
    assert len(runs) == 1  # a running job is not started twice
    assert client.get(f"/track/{VID}").json()["status"] == "running"
    assert client.get("/track/unknown-video-01").status_code == 404
    bad = client.post("/track", data={"video_id": "other-video-01"}, files={"video": ("x.txt", b"hi", "text/plain")})
    assert bad.status_code == 415
    assert client.get(f"/track/{VID}").status_code == 200  # a rejected upload stops nothing
    client.post("/track", data={"video_id": "other-video-01"}, files=files)
    assert client.get(f"/track/{VID}").status_code == 404  # the newest video takes the tracker


def test_detector_sets_people_and_vehicles_the_vlm_only_describes():
    said = [api.DetectedObject(category="car", count=16, color="white", description="16 cars", confidence=0.8, name="cars"),
            api.DetectedObject(category="car", count=1, color="white", description="white SUV driving away",
                               confidence=0.9, name="car#14"),
            api.DetectedObject(category="animal", count=1, color="brown", description="dog", confidence=0.7, name="dog")]
    detected = [{"name": "car#14", "category": "car", "box": [0.5, 0.5, 0.1, 0.1], "moving": True, "confidence": 0.82},
                {"name": "truck#1", "category": "truck", "box": [0.2, 0.6, 0.1, 0.1], "moving": False, "confidence": 0.9}]
    out = api.from_detector(said, detected)
    assert [(o.name, o.category, o.count, o.color, o.confidence) for o in out] == [
        ("car#14", "car", 1, "white", 0.82), ("truck#1", "truck", 1, None, 0.9), ("dog", "animal", 1, "brown", 0.7)]


def test_nothing_moved_per_tracker_answers_without_a_model_call(monkeypatch, stored):
    monkeypatch.setattr(api, "analyse", lambda *a: (_ for _ in ()).throw(AssertionError("no model call")))
    parked = [{"name": "truck#1", "category": "truck", "box": [0.5, 0.5, 0.1, 0.1], "moving": False, "confidence": 0.9}]
    monkeypatch.setattr(api.tracking, "detections", lambda *a: parked)
    prev = FAKE.model_copy(update={"objects": [FAKE.objects[0].model_copy(update={"name": "truck#1"})]})
    history = [{"t": 3.0, "analysis": prev.model_dump()}]
    r = client.post("/analyze", json={"video_id": VID, "t": 6, "image": JPEG, "history": history})
    body = r.json()
    assert r.status_code == 200 and body["model"] == "tracker/no-change" and body["analysis"]["description"] == "No change."
    assert [(o["name"], o["color"]) for o in body["analysis"]["objects"]] == [("truck#1", "blue")] and stored
    # something moving, or a new object, goes to the model
    calls = []
    monkeypatch.setattr(api, "analyse", lambda *a: (calls.append(1), (FAKE, "groq/test"))[1])
    monkeypatch.setattr(api.tracking, "detections", lambda *a: [{**parked[0], "moving": True}])
    assert client.post("/analyze", json={"video_id": VID, "t": 9, "image": JPEG, "history": history}).json()["model"] == "groq/test"
    assert calls == [1]


def test_analyse_retries_once_when_a_fallback_model_breaks_the_schema(monkeypatch):
    replies = iter([(LLMMessage(content="I see a car"), "openrouter/nano"), (LLMMessage(content=FAKE.model_dump_json()), "openrouter/gemma")])
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: next(replies))
    assert api.analyse(JPEG) == (FAKE, "openrouter/gemma")
    calls = []
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: (calls.append(1), (LLMMessage(content="no"), "groq/qwen"))[1])
    with pytest.raises(api.llm.ProviderError):
        api.analyse(JPEG)
    assert len(calls) == 1  # Groq follows the schema; a miss there is not luck of the router


def test_public_abuse_limits(monkeypatch, stored):
    monkeypatch.setattr(api.llm, "complete", lambda kind, **kw: (LLMMessage(content=FAKE.model_dump_json()), "groq/test"))
    png = "data:image/jpeg;base64," + base64.b64encode(b"\x89PNG not a jpeg").decode()
    assert client.post("/analyze", json={"video_id": VID, "t": 0, "image": png}).status_code == 422
    assert client.post("/analyze", json={"video_id": VID, "t": "inf", "image": JPEG}).status_code == 422
    huge = {**FAKE.model_dump(), "description": "x" * 30_000}
    assert client.post("/remember", json={"video_id": VID, "t": 1, "analysis": huge}).status_code == 413
    assert client.delete("/track/..%5C..%5Cfrontend%5Cpackage").status_code == 422
    assert client.post("/track", content=b"x", headers={"content-length": str(300 * 1024 * 1024), "content-type": "multipart/form-data; boundary=b"}).status_code == 413
    codes = [client.post("/chat", json={"video_id": VID, "messages": []}).status_code for _ in range(11)]
    assert codes[:10] == [422] * 10 and codes[10] == 429  # 10 chats a minute per client


def test_model_boxes_are_corrected_for_qwen_and_bad_ones_dropped():
    import cv2, numpy as np
    def objs(box): return [api.DetectedObject(box=box, category="animal", count=1, color=None, description="bear", name="b", confidence=0.8)]
    # measured on the bear clip: Qwen's y is relative to the image width, so y * 640/360 is the real fraction
    o = objs([0.42, 0.47, 0.15, 0.08]); api.clean_boxes(o, "groq/qwen/qwen3.8-27b", 640 / 360)  # the real bear answer
    assert o[0].box == [0.42, 0.8356, 0.15, 0.1422]
    o = objs([0.2, 0.3, 0.2, 0.4]); api.clean_boxes(o, "openrouter/google/gemma", 640 / 360)
    assert o[0].box == [0.2, 0.3, 0.2, 0.4]  # other models: as given
    for bad in ([0.1, 0.2, 0.3], [0.5, 0.5, 0, 0.1], [0.5, 0.5, 2, 0.1], [0.5, 0.7, 0.1, 0.2]):
        o = objs(bad); api.clean_boxes(o, "groq/qwen/x", 640 / 360)
        assert o[0].box is None, bad  # wrong length, empty, out of range, below the image after correction
    o = objs([0.42, 0.47, 0.15, 0.08]); api.clean_boxes(o, "groq/qwen/x", None)
    assert o[0].box is None  # image size unknown
    old = {"category": "animal", "count": 1, "color": None, "description": "bear", "name": "b", "confidence": 0.8}
    assert api.DetectedObject.model_validate(old).box is None  # analyses cached before boxes existed still load
    assert "box" in api.FrameAnalysis.model_json_schema()["$defs"]["DetectedObject"]["required"]


def test_a_detector_hit_the_vision_model_rejects_is_kept_as_unconfirmed(monkeypatch):
    from types import SimpleNamespace as NS
    from backend import memory
    stored = []
    monkeypatch.setattr(memory, "db", lambda: NS(upsert=lambda _c, points: stored.extend(points)))
    monkeypatch.setattr(memory, "embed", lambda text: [0.0])
    vlm = [api.DetectedObject(category="person", count=1, color=None, description="actually a bear", name="person#1", confidence=0.4, seen=False),
           api.DetectedObject(category="animal", count=1, color="black", description="bear on driveway", name="animal#1", confidence=0.8, box=[0.4, 0.8, 0.1, 0.1])]
    det = [{"name": "person#1", "category": "person", "confidence": 0.36, "box": [0.4, 0.8, 0.1, 0.1], "moving": True},
           {"name": "car#1", "category": "car", "confidence": 0.9, "box": [0.3, 0.5, 0.2, 0.3], "moving": False}]
    objs = api.from_detector(vlm, det)
    assert [(o.name, o.seen) for o in objs] == [("person#1", False), ("car#1", True), ("animal#1", True)]  # kept, not deleted
    a = api.FrameAnalysis(description="A bear walks.", objects=objs, suspicious=True, reason="An animal on the property.").model_dump()
    assert "person: actually a bear (detector only, unconfirmed by the vision model)" in memory.frame_text(a)
    memory.remember("v", 9.0, a)
    assert stored[0].payload["categories"] == ["animal", "car"]  # a 'person' search does not find it
    old = {"category": "car", "count": 1, "color": None, "description": "x", "name": "car#1", "confidence": 0.8}
    assert api.DetectedObject.model_validate(old).seen is True  # older cached analyses still load as seen
    assert "seen" in api.FrameAnalysis.model_json_schema()["$defs"]["DetectedObject"]["required"]


def test_votes_come_only_from_the_vision_model_and_are_bounded(monkeypatch):
    import pydantic
    det = [{"name": "car#1", "category": "car", "confidence": 0.9, "box": [0.3, 0.5, 0.2, 0.3], "moving": False}]
    vlm = [api.DetectedObject(category="car", count=1, color="red", description="parked", name="car#1", confidence=0.7)]
    assert api.from_detector(vlm, det)[0].vote == 0.7  # the vision model's own confidence
    prev = api.from_detector(vlm, det)  # its confidence is now the detector's 0.9
    assert api.from_detector(prev, det, carry=True)[0].vote == 0.7  # no-change frame: the earlier vote, not 0.9
    prev[0].vote = None
    assert api.from_detector(prev, det, carry=True)[0].vote is None  # never the detector's confidence
    for bad in (5, -3, float("nan"), float("inf")):
        with pytest.raises(pydantic.ValidationError):
            api.DetectedObject(category="car", count=1, color=None, description="x", name="car#1", confidence=0.5, vote=bad)
    job = {"status": "running", "boxes": [{"name": "car#1"}]}
    monkeypatch.setitem(api.tracking.JOBS, "vote-video-1", job)
    api.tracking.vote("vote-video-1", 3.0, [{"name": "car#1", "vote": 0.8}, {"name": "car#999", "vote": 1.0}])
    assert job["votes"] == {"car#1": {"3.0": 0.8}}  # names the tracker never made are ignored


def test_a_tracked_animal_is_an_animal_object_not_a_crash():
    # the tracker's classes include dog, bear...; the frame schema only has "animal"
    det = [{"name": "bear#1", "category": "bear", "confidence": 0.6, "box": [0.4, 0.8, 0.1, 0.1], "moving": True}]
    vlm = [api.DetectedObject(category="animal", count=1, color="black", description="bear crossing", name="bear#1", confidence=0.9)]
    objs = api.from_detector(vlm, det)
    assert [(o.name, o.category, o.description) for o in objs] == [("bear#1", "animal", "bear crossing")]  # once, not twice


def test_tracker_jobs_leave_the_api_in_their_schema(monkeypatch):
    job = {"status": "done", "progress": 1.0, "events": [], "boxes": [], "seen": 33.8, "votes": {}, "internal": "x"}
    monkeypatch.setitem(api.tracking.JOBS, "schema-video-1", job)
    body = TestClient(api.app).get("/track/schema-video-1").json()
    assert body["status"] == "done" and "internal" not in body
