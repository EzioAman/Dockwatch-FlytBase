import base64

from fastapi.testclient import TestClient

import backend.api as api

client = TestClient(api.app)
JPEG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff fake jpeg").decode()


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


def test_analyze_returns_validated_frame(monkeypatch):
    fake = api.FrameAnalysis(
        description="A blue pickup is parked at the gate.",
        objects=[api.DetectedObject(category="truck", count=1, color="blue", description="pickup at the gate", confidence=0.9)],
        suspicious=False,
        reason=None,
    )
    monkeypatch.setattr(api, "analyse", lambda image: fake)
    r = client.post("/analyze", json={"t": 12.5, "image": JPEG})
    assert r.status_code == 200
    assert r.json() == {"t": 12.5, "analysis": fake.model_dump()}


def test_analyze_rejects_non_jpeg_and_bad_base64():
    assert client.post("/analyze", json={"t": 0, "image": "data:image/png;base64,AAAA"}).status_code == 422
    assert client.post("/analyze", json={"t": 0, "image": "data:image/jpeg;base64,***"}).status_code == 422
    assert client.post("/analyze", json={"t": -1, "image": JPEG}).status_code == 422


def test_analyze_rejects_oversized_image(monkeypatch):
    monkeypatch.setattr(api, "MAX_IMAGE_BYTES", 4)
    assert client.post("/analyze", json={"t": 0, "image": JPEG}).status_code == 413
