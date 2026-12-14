"""Memory against an in-memory Qdrant and the agent graph with a scripted model: no network, no quota."""

import hashlib
import json
from types import SimpleNamespace as NS

import pytest
from qdrant_client import QdrantClient

from backend import agent, memory

VID, OTHER = "video-aaaa-0001", "video-bbbb-0002"


def fake_embed(text: str) -> list[float]:
    # deterministic stand-in for the ONNX model; shared words give similar vectors
    v = [0.0] * memory.DIM
    for w in text.lower().split():
        v[int(hashlib.md5(w.strip(".,:;").encode()).hexdigest(), 16) % memory.DIM] += 1
    return v


def frame(desc, *objs, suspicious=False, reason=None):
    return {"description": desc, "suspicious": suspicious, "reason": reason,
            "objects": [{"category": c, "count": 1, "color": col, "description": d, "confidence": 0.9} for c, col, d in objs]}


@pytest.fixture
def mem(monkeypatch):
    db = QdrantClient(":memory:")
    memory.ensure_collection(db)
    monkeypatch.setattr(memory, "_db", db)
    monkeypatch.setattr(memory, "embed", fake_embed)
    memory.remember(VID, 0.0, frame("Empty kerb beside a road.", ))
    memory.remember(VID, 10.0, frame("Three people wait at the kerb.", ("person", None, "group at kerb")))
    memory.remember(VID, 20.0, frame("A grey car stops at the kerb.", ("car", "grey", "car at kerb"), ("person", None, "group")))
    memory.remember(VID, 30.0, frame("A person climbs the fence.", ("person", None, "on fence"), suspicious=True, reason="climbing fence"))
    memory.remember(OTHER, 5.0, frame("A grey car in another video.", ("car", "grey", "other video")))
    return db


def test_filters_by_category_time_and_suspicion(mem):
    assert [f["t"] for f in memory.search(VID, category="person")] == [10.0, 20.0, 30.0]
    assert [f["t"] for f in memory.search(VID, t_from=5, t_to=25)] == [10.0, 20.0]
    assert [f["t"] for f in memory.search(VID, suspicious_only=True)] == [30.0]


def test_semantic_search_ranks_and_never_leaks_other_videos(mem):
    hits = memory.search(VID, query="grey car kerb", limit=1)
    assert [f["t"] for f in hits] == [20.0]
    assert all(f["video_id"] == VID for f in memory.search(VID, query="grey car", limit=30))


def test_reanalysing_a_frame_overwrites_it(mem):
    memory.remember(VID, 0.0, frame("Kerb still empty."))
    assert [f["description"] for f in memory.search(VID, t_to=0)] == ["Kerb still empty."]


def scripted_model(monkeypatch, replies):
    """Make the agent's model return the given messages in order and record what it was sent."""
    sent = []

    def complete(kind, **kw):
        sent.append(kw["messages"])
        return replies.pop(0), "test/model"

    monkeypatch.setattr(agent.llm, "complete", complete)
    return sent


def tool_call(**args):
    return {"content": None, "tool_calls": [{"id": "c1", "type": "function",
                                             "function": {"name": "search_frames", "arguments": json.dumps(args)}}]}


def answer(text):
    return {"content": text, "tool_calls": []}


def test_agent_retrieves_then_answers_from_its_own_video(mem, monkeypatch):
    sent = scripted_model(monkeypatch, [tool_call(category="car", video_id=OTHER), answer("A grey car stopped at 0:20.")])
    out = agent.ask(VID, [{"role": "user", "content": "Which cars came?"}])
    assert out == {"answer": "A grey car stopped at 0:20.", "frames": [20.0], "model": "test/model"}
    tool_result = json.loads(sent[1][-1]["content"])
    assert [f["t"] for f in tool_result] == [20.0]  # the model's video_id argument was ignored


def test_agent_reports_bad_tool_args_to_the_model(mem, monkeypatch):
    sent = scripted_model(monkeypatch, [tool_call(category="spaceship"), answer("No matching frames.")])
    out = agent.ask(VID, [{"role": "user", "content": "spaceships?"}])
    assert out["answer"] == "No matching frames." and out["frames"] == []
    assert "error" in json.loads(sent[1][-1]["content"])


def test_partial_video_is_told_to_the_model(mem, monkeypatch):
    sent = scripted_model(monkeypatch, [answer("So far, people wait at the kerb.")])
    agent.ask(VID, [{"role": "user", "content": "what happened?"}], {"analysed": 4, "total": 30, "missing": [40.0, 75.0]})
    system = sent[0][0]["content"]
    assert "Only 4 of 30" in system and "0:40, 1:15" in system and "only part of the video" in system
    sent = scripted_model(monkeypatch, [answer("done")])
    agent.ask(VID, [{"role": "user", "content": "x"}], {"analysed": 30, "total": 30, "missing": []})
    assert "sampled frames have been analysed" not in sent[0][0]["content"]  # complete video: no partial warning


def test_falls_back_to_local_store_when_cloud_is_unreachable(monkeypatch, tmp_path):
    real = memory.QdrantClient

    def client(**kw):
        if "url" in kw:
            raise memory.ResponseHandlingException(ConnectionError("reset"))
        return real(location=":memory:")
    monkeypatch.setattr(memory, "QdrantClient", client)
    monkeypatch.setattr(memory, "_db", None)
    monkeypatch.setenv("QDRANT_URL", "https://cloud.example")
    assert memory.db().collection_exists(memory.COLLECTION) and memory.store == "local"
