from backend.tracking import events
from backend import tracking


def track(cls, t0, t1, x0, y0, x1=None, y1=None, w=0.05, h=0.1, conf=0.8, fps=5):
    """A straight-line track from (x0, y0) at t0 to (x1, y1) at t1."""
    x1, y1 = (x0 if x1 is None else x1), (y0 if y1 is None else y1)
    n = int((t1 - t0) * fps) + 1
    return {"cls": cls, "pts": [(t0 + (t1 - t0) * i / (n - 1), x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1),
                                 w, h, conf) for i in range(n)]}


def kinds(log):
    return [(e["kind"], e["subject"]) for e in log]


def test_parked_car_and_passing_car():
    log = events([track("car", 0, 300, 0.5, 0.8, w=0.1, h=0.1),
                  track("car", 12, 25, 0.01, 0.77, 0.69, 0.6)], 300)
    assert log[0]["text"] == "In view at the start: car#1"
    assert kinds(log)[1:] == [("arrived", "car#2"), ("left", "car#2")]
    assert log[1]["t"] == 12 and log[1]["text"] == "car#2 entered"


def test_flicker_and_late_detected_parked_car_are_not_events():
    log = events([track("car", 40, 41, 0.3, 0.3),               # under 1.5 s: flicker
                  track("truck", 50, 80, 0.73, 0.7, conf=0.2),  # low confidence
                  track("car", 60, 300, 0.4, 0.5)], 300)        # parked, detected late, never moves
    assert log == []


def test_split_track_is_stitched_into_one_object():
    log = events([track("car", 10, 20, 0.01, 0.5, 0.5, 0.5), track("car", 21, 30, 0.52, 0.5, 0.99, 0.5)], 300)
    assert kinds(log) == [("arrived", "car#1"), ("left", "car#1")]


def car_parked_then_leaving(t_leave):
    return {"cls": "car", "pts": track("car", 0, t_leave - 5, 0.5, 0.5, w=0.2, h=0.1)["pts"]
            + track("car", t_leave - 4.8, t_leave, 0.52, 0.5, 0.99, 0.5, w=0.2, h=0.1)["pts"]}


def test_person_gets_into_a_car_that_then_drives_off():
    log = events([car_parked_then_leaving(60), track("person", 10, 35, 0.0, 0.5, 0.5, 0.5)], 300)
    assert "person#1 got into car#1" in [e["text"] for e in log]


def test_person_gets_out_of_a_car_that_just_arrived():
    car = {"cls": "car", "pts": track("car", 20, 30, 0.0, 0.5, 0.5, 0.5, w=0.2, h=0.1)["pts"]
           + track("car", 30.2, 300, 0.5, 0.5, w=0.2, h=0.1)["pts"]}
    log = events([car, track("person", 50, 70, 0.5, 0.5, 0.99, 0.5)], 300)
    assert "person#1 got out of car#1" in [e["text"] for e in log]


def test_walking_behind_a_parked_van_is_not_getting_in():
    van = track("truck", 0, 300, 0.5, 0.5, w=0.2, h=0.1)
    log = events([van, track("person", 10, 35, 0.0, 0.5, 0.5, 0.5)], 300)
    assert [e["text"] for e in log][-1] == "person#1 went out of view"


def test_loitering_needs_long_stay_and_little_movement():
    log = events([track("person", 5, 90, 0.40, 0.5, 0.45, 0.5)], 300)
    assert ("loitering", "person#1") in kinds(log)
    assert "in view 85 s" in next(e["text"] for e in log if e["kind"] == "loitering")
    walker = events([track("person", 5, 90, 0.0, 0.5, 0.99, 0.5)], 300)
    assert "loitering" not in [k for k, _ in kinds(walker)]
    short = events([track("person", 5, 40, 0.40, 0.5)], 300)
    assert "loitering" not in [k for k, _ in kinds(short)]


def test_boxes_follow_the_named_objects():
    from backend.tracking import boxes, objects
    out = boxes(objects([track("car", 0, 2, 0.1, 0.5, 0.2, 0.5), track("car", 0, 1, 0.9, 0.9, conf=0.1)]))
    assert [b["name"] for b in out] == ["car#1"]  # the low-confidence track is dropped
    assert out[0]["pts"][0] == [0, 0.1, 0.5, 0.05, 0.1] and len(out[0]["pts"]) == 11


def test_job_publishes_events_while_tracking(monkeypatch, tmp_path):
    from backend import tracking
    seen = []

    def fake_track(path, on_progress):
        raw = [track("car", 0, 10, 0.01, 0.5, 0.9, 0.5)]
        on_progress(0.5, raw, 5.0)  # halfway: the car is still in view, so it has not left yet
        seen.append([e["kind"] for e in tracking.JOBS["vid-live-001"]["events"]])
        return raw, 300.0

    monkeypatch.setattr(tracking, "track_video", fake_track)
    monkeypatch.setitem(tracking.JOBS, "vid-live-001", {"status": "running", "progress": 0.0, "events": []})
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    tracking.run("vid-live-001", str(video))
    assert seen == [["in_view"]]
    job = tracking.JOBS["vid-live-001"]
    assert job["status"] == "done" and [e["kind"] for e in job["events"]] == ["in_view", "left"] and not video.exists()


def test_detections_use_tracker_ids_once_tracking_has_passed_the_frame(monkeypatch):
    from backend import tracking
    car = {"name": "car#14", "cls": "car", "conf": 0.8,
           "pts": [[t / 5, 0.1 + 0.05 * t, 0.5, 0.1, 0.06] for t in range(0, 30)]}  # driving right
    parked = {"name": "car#2", "cls": "car", "conf": 0.9, "pts": [[t / 5, 0.7, 0.8, 0.1, 0.06] for t in range(0, 30)]}
    monkeypatch.setitem(tracking.JOBS, "vid-det-0001", {"status": "running", "seen": 6.0, "boxes": [car, parked]})
    found = tracking.detections("vid-det-0001", 3.0, b"")
    assert [(d["name"], d["moving"]) for d in found] == [("car#14", True), ("car#2", False)]
    assert found[0]["box"] == [0.85, 0.5, 0.1, 0.06]
    # tracking has not reached t (and the wait is over): falls back to YOLO on the frame, which cannot decode it
    monkeypatch.setattr(tracking, "WAIT_FOR_TRACKER_S", 0)
    import pytest
    with pytest.raises(ValueError):
        tracking.detections("vid-det-0001", 5.5, b"not a jpeg")


def test_names_shown_while_tracking_never_change():
    from backend.tracking import objects
    names: dict = {}
    parked = track("car", 0, 30, 0.8, 0.8, conf=0.3)       # weak at first: filtered out until it turns confident
    mover = track("car", 12, 20, 0.0, 0.5, 0.6, 0.5)
    assert [o["name"] for o in objects([parked, mover], names)] == ["car#2"]  # car#1 waits for the parked car, in view first
    parked_later = {**parked, "pts": parked["pts"] + [(t, 0.8, 0.8, 0.05, 0.1, 0.9) for t in range(31, 120)]}
    assert [(o["name"], o["pts"][0][0]) for o in objects([parked_later, mover], names)] == [("car#1", 0), ("car#2", 12)]
    assert [o["name"] for o in objects([parked_later, mover])] == ["car#1", "car#2"]  # without names: same order


def test_an_object_once_shown_stays_when_its_confidence_dips():
    from backend.tracking import objects
    names: dict = {}
    car = track("car", 0, 10, 0.5, 0.5, conf=0.5)
    assert [o["name"] for o in objects([car], names)] == ["car#1"]
    dipped = {**car, "pts": car["pts"] + [(t, 0.5, 0.5, 0.05, 0.1, 0.1) for t in range(11, 100)]}  # whole mean 0.14
    assert [o["name"] for o in objects([dipped], names)] == ["car#1"]
    assert objects([dipped]) == []  # never shown live: dropped as before


def test_a_removed_job_stops_tracking(monkeypatch, tmp_path):
    from backend import tracking
    progressed = []

    def fake_track(path, on_progress):
        assert tracking.VIDEOS["vid-stop-0001"] == path  # single frames are read from the upload while it is tracked
        on_progress(0.1, [], 2.0)
        tracking.JOBS.pop("vid-stop-0001")  # DELETE /track/{id} while it runs
        on_progress(0.2, [], 4.0)
        progressed.append("ran on")
        return [], 300.0

    monkeypatch.setattr(tracking, "track_video", fake_track)
    tracking.JOBS["vid-stop-0001"] = {"status": "running", "progress": 0.0, "events": []}
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    tracking.run("vid-stop-0001", str(video))
    assert progressed == [] and "vid-stop-0001" not in tracking.JOBS | tracking.VIDEOS and not video.exists()


def test_a_frame_waits_for_the_tracker_to_reach_it(monkeypatch):
    import threading
    from backend import tracking
    car = {"name": "car#1", "cls": "car", "conf": 0.8, "pts": [[t / 5, 0.5, 0.5, 0.1, 0.06] for t in range(0, 60)]}
    job = {"status": "running", "seen": 2.0, "boxes": []}
    monkeypatch.setitem(tracking.JOBS, "vid-wait-0001", job)
    threading.Timer(0.3, lambda: job.update(seen=10.0, boxes=[car])).start()
    assert [d["name"] for d in tracking.detections("vid-wait-0001", 8.0, b"")] == ["car#1"]


def test_a_finished_job_survives_a_restart_until_cleared(monkeypatch, tmp_path):
    from backend import tracking
    monkeypatch.setattr(tracking, "track_video", lambda path, on_progress: ([], 300.0))
    tracking.JOBS["vid-keep-0001"] = {"status": "running", "progress": 0.0, "events": []}
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    tracking.run("vid-keep-0001", str(video))
    tracking.JOBS.clear()  # backend restart
    assert tracking.find_job("vid-keep-0001")["status"] == "done"
    assert tracking.forget("vid-keep-0001") and tracking.find_job("vid-keep-0001") is None
    assert tracking.find_job("../../etc") is None


def test_a_frame_lists_cars_whose_track_spans_it_even_without_a_sample_near_it(monkeypatch):
    from backend import tracking
    flicker = {"name": "car#3", "cls": "car", "conf": 0.5, "pts": [[0.4, 0.3, 0.6, 0.1, 0.06], [6.0, 0.3, 0.6, 0.1, 0.06]]}
    late = {"name": "car#16", "cls": "car", "conf": 0.5, "pts": [[0.8, 0.5, 0.5, 0.1, 0.06], [9.0, 0.5, 0.5, 0.1, 0.06]]}
    later = {"name": "car#20", "cls": "car", "conf": 0.5, "pts": [[4.0, 0.5, 0.5, 0.1, 0.06], [9.0, 0.5, 0.5, 0.1, 0.06]]}
    monkeypatch.setitem(tracking.JOBS, "vid-span-001", {"status": "done", "boxes": [flicker, late, later]})
    assert [d["name"] for d in tracking.detections("vid-span-001", 0.0, b"")] == ["car#3", "car#16"]
    assert [(d["name"], d["moving"]) for d in tracking.detections("vid-span-001", 2.0, b"")] == [("car#3", False), ("car#16", False)]


def test_an_animal_is_an_alert():
    log = events([track("bear", 5, 20, 0.0, 0.8, 0.9, 0.8, w=0.2, h=0.1)], 300)
    assert ("animal", "bear#1") in kinds(log)


def test_a_tracker_event_shows_at_once_and_hides_only_when_the_vision_model_rejects_it():
    job = {"status": "done", "events": [
        {"t": 0.0, "kind": "in_view", "subject": None, "text": "In view at the start: car#1, person#1",
         "subjects": {"car#1": 0.9, "person#1": 0.36}},
        {"t": 17.2, "kind": "arrived", "subject": "person#1", "text": "person#1 appeared", "confidence": 0.36},
        {"t": 27.0, "kind": "arrived", "subject": "car#20", "text": "car#20 entered", "confidence": 0.30},
        {"t": 30.0, "kind": "left", "subject": "car#1", "text": "car#1 left", "confidence": 0.9},
        {"t": 31.0, "kind": "arrived", "subject": "car#9", "text": "car#9 entered", "confidence": 0.95}],
        "votes": {"car#1": {"0": 0.9, "9": 0.8}, "person#1": {"18": 0.0, "20": 0.0}, "car#20": {"30": 0.9}}}
    shown = tracking.shown_events(job)
    # car#1 0.7 + 0.3*0.85; car#20 (far, YOLO 0.30) 0.7 + 0.3*0.9; car#9 not looked at yet 0.7 + 0.3; person#1 rejected 0.7
    assert [(e["kind"], e["subject"], e.get("score")) for e in shown] == [
        ("in_view", None, None), ("arrived", "car#20", 0.97), ("left", "car#1", 0.955), ("arrived", "car#9", 1.0)]
    assert shown[0]["text"] == "In view at the start: car#1"
    assert tracking.held_back(job, shown) == 1  # only the rejected one


def test_a_job_saved_before_the_vote_is_tracked_again(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(tracking, "TRACKS_DIR", tmp_path)
    old = {"status": "done", "events": [{"t": 0.0, "kind": "in_view", "subject": None, "text": "In view at the start: car#1"}]}
    (tmp_path / "old-video-1.json").write_text(json.dumps(old))
    assert tracking.find_job("old-video-1") is None  # the browser gets 404 and uploads the video again


def test_a_truncated_job_file_is_no_job(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "TRACKS_DIR", tmp_path)
    (tmp_path / "cut-video-1.json").write_text('{"status": "done", "events": [{"t": 1')
    assert tracking.find_job("cut-video-1") is None


def test_a_person_on_site_at_night_is_an_after_hours_alert():
    from datetime import datetime
    night = events([track("person", 30, 40, 0.4, 0.5)], 300, start=datetime(2018, 3, 7, 23, 59, 50))
    assert ("after_hours", "person#1") in kinds(night)
    assert "00:00" in next(e["text"] for e in night if e["kind"] == "after_hours")  # 23:59:50 + 30 s
    assert all(e["clock"] for e in night)
    day = events([track("person", 30, 40, 0.4, 0.5), track("car", 30, 40, 0.1, 0.5, 0.9, 0.5)], 300,
                 start=datetime(2018, 3, 7, 11, 55, 1))
    assert "after_hours" not in [k for k, _ in kinds(day)]
    assert "after_hours" not in [k for k, _ in kinds(events([track("person", 30, 40, 0.4, 0.5)], 300))]  # no clock, no rule
