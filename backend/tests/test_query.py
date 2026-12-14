"""No-LLM answers from the frame index: the PDF's examples ("show all truck events", loitering, what objects)."""

from backend import memory, query
from test_memory_agent import OTHER, VID, frame, mem  # noqa: F401  (fixture)


def test_show_all_truck_events_lists_only_trucks_with_site_time(mem):
    memory.remember(VID, 40.0, frame("A blue truck at the gate.", ("truck", "blue", "pickup at gate")), clock="2018-03-15T14:55:47-04:00")
    out = query.answer(VID, "show all truck events")
    assert out["frames"] == [40.0]
    assert "14:55:47 (0:40): 1 blue truck" in out["answer"] and "without an AI model" in out["answer"]


def test_show_persons_and_time_ranges(mem):
    assert query.answer(VID, "show persons")["frames"] == [10.0, 20.0, 30.0]
    assert query.answer(VID, "people between 0:15 and 0:35")["frames"] == [20.0, 30.0]
    assert query.answer(VID, "any boats?")["answer"].startswith("No boat events")


def test_alerts_and_objects(mem):
    assert query.answer(VID, "show alerts")["frames"] == [30.0]
    out = query.answer(VID, "What objects were in the video?")
    assert "person (in 3 frames), car (in 1 frame)" in out["answer"]


def test_loitering_needs_people_across_60_seconds(mem):
    assert "No loitering" in query.answer(VID, "who is loitering?")["answer"]  # people 10-30 s: only 20 s
    for t in (50.0, 70.0):
        memory.remember(VID, t, frame("Person still by the gate.", ("person", None, "by gate")))
    out = query.answer(VID, "who is loitering?")
    assert "from 0:10 to 1:10 (60 s)" in out["answer"] and out["frames"] == [10.0, 20.0, 30.0, 50.0, 70.0]


def test_other_videos_never_leak(mem):
    assert all(t != 5.0 for t in query.answer(VID, "show cars")["frames"])
