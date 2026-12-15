"""Object tracking: YOLO finds people and vehicles in every sampled frame, ByteTrack keeps each one's ID across
frames, and plain rules turn the tracks into events (arrived, left, got into / out of a car, loitering).

Measured on the two MEVA clips (5 min each, CPU): YOLO26s at 5 frames/s takes about 3 min per clip and found every
moving car, the walkers and the cyclist in G328 at the right times. At 3 frames/s it lost the start of a fast car
and missed the cyclist; YOLO26n was 2.7x faster but also missed the cyclist.
"""

import json
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from backend.schemas import TrackJob

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "yolo26s.pt"
SAMPLE_FPS = 5
# YOLO's input size. 640 found 5-6 of ~16 people on G436 (most are 10-40 px tall); 960 found 11-12, with no false
# detections seen, at ~1.7x the time. Measured on 3 frames of one clip.
IMGSZ = 960
# COCO class ids YOLO uses: person, bicycle, car, motorcycle, bus, truck, and animals a site camera may see. No
# animal at conf >= 0.1 in 121 frames each of G328 / G436, so no false alarms there; but YOLO26s does not see the
# bear in the night driveway clip either (best: "bear" 0.06 in one frame), so that one is left to the vision model
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
           15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 21: "bear"}
VEHICLES = {"car", "truck", "bus", "motorcycle"}
ANIMALS = {"cat", "dog", "horse", "sheep", "cow", "bear"}

# Rules. Positions are fractions of the frame width / height.
MIN_SECONDS = 1.5      # shorter tracks are detection flicker
MIN_CONF = 0.35        # mean detector confidence a track needs
# The 70/30 vote on each tracker event. YOLO's vote is 1 for every track it kept (mean confidence >= MIN_CONF): far
# objects score low on raw confidence (a real car at 0.30), so raw confidence hid real events. The vision model's vote
# is the mean of its per-frame votes (its confidence when it sees the object, 0 when it rejects it), presumed 1 until
# it has looked. score = 0.7 + 0.3 x vision vote, shown at >= 0.75: an event shows at once and is hidden only when
# the vision model rejects the object (vision vote under 0.17).
YOLO_WEIGHT, VLM_WEIGHT, EVENT_CUTOFF = 0.7, 0.3, 0.75
MERGE_GAP_S = 3.0      # a track that restarts this soon...
MERGE_DIST = 0.08      # ...this close to where another one ended is the same object
MOVED = 0.4            # a track that travels further than this many of its own box sizes was moving (so distant,
                       # small people count; a parked car's detection jitter is well under this)
EDGE = 0.04            # how close to the frame edge counts as coming in from outside
LOITER_S = 60.0        # a person in view this long...
LOITER_SPREAD = 0.15   # ...without moving further than this is loitering
NIGHT = (22, 5)        # site-clock hours [from, to): a person on site in these hours is an after-hours alert
CAR_MARGIN = 0.02      # a person this close to a car's box is at the car
CAR_TRIP_S = 120.0     # got in = the car drives off within this long; got out = it arrived this long before

_model = None
_lock = threading.Lock()  # ByteTrack state lives on the model, so one video at a time


MAX_VIDEO_S = 15 * 60
# a small JPEG can claim huge dimensions; cap what cv2 will decode (read when cv2 is first imported)
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(4096 * 4096))
PARTIAL_EVERY_S = 1.0  # while tracking, publish the events found so far every this many seconds of video


def load_yolo():
    """YOLO26s from backend/weights (AGPL-3.0, Ultralytics), downloaded into the working folder if missing.
    Ultralytics' usage analytics are turned off first. Imported here: the import is slow."""
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    return YOLO(str(WEIGHTS) if WEIGHTS.exists() else "yolo26s.pt")


def warm() -> None:
    """Load YOLO and run it once at startup, so the first upload doesn't wait ~5 s for imports and setup."""
    import numpy as np

    global _model
    with _lock:
        if _model is None:
            _model = load_yolo()
        _model.track(np.zeros((540, 960, 3), np.uint8), persist=False, tracker="bytetrack.yaml", imgsz=IMGSZ, verbose=False)


def track_video(path: str, on_progress=lambda done, raw, t: None) -> tuple[list[dict], float]:
    """Run detection + tracking over the video. Returns raw tracks and the video's length in seconds.
    on_progress(fraction done, tracks so far, seconds of video read) is called every PARTIAL_EVERY_S of video."""
    import cv2

    global _model
    with _lock:
        if _model is None:
            _model = load_yolo()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("The video could not be opened")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        if total / fps > MAX_VIDEO_S:  # one tracker for everyone: an hour-long upload would hold it for an hour
            raise ValueError(f"the video is longer than {MAX_VIDEO_S // 60} minutes")
        step = max(1, round(fps / SAMPLE_FPS))
        every = max(step, round(fps * PARTIAL_EVERY_S))
        tracks: dict[int, dict] = {}
        i = 0
        try:
            while cap.grab():
                if i % step == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    # agnostic_nms: one box per object; without it the same van came out as both a truck and a car
                    r = _model.track(frame, persist=i > 0, tracker="bytetrack.yaml", classes=list(CLASSES), imgsz=IMGSZ, agnostic_nms=True, verbose=False)[0]
                    if r.boxes.id is not None:
                        for tid, c, (x, y, w, h), conf in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(),
                                                              r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
                            tracks.setdefault(tid, {"cls": CLASSES[c], "pts": []})["pts"].append(
                                (round(i / fps, 2), x, y, w, h, conf))
                    if i % every == 0:
                        on_progress(i / total, list(tracks.values()), i / fps)
                i += 1
        finally:
            cap.release()
        return list(tracks.values()), i / fps


def _spread(pts) -> float:
    x0, y0 = pts[0][1], pts[0][2]
    return max(math.hypot(p[1] - x0, p[2] - y0) for p in pts)


def _at_edge(p) -> bool:
    _, x, y, w, h, _ = p
    return x - w / 2 < EDGE or x + w / 2 > 1 - EDGE or y - h / 2 < EDGE or y + h / 2 > 1 - EDGE


def _car_at(p, cars, t, got_in: bool) -> dict | None:
    """The car whose box contains point p at time t (closest sample within 1 s). People walking past a parked van
    vanish behind it too, so it only counts when the car drives off soon after (got in) or had just arrived (got out)."""
    for c in cars:
        if not c["moved"] or not (0 <= c["pts"][-1][0] - t <= CAR_TRIP_S if got_in else 0 <= t - c["pts"][0][0] <= CAR_TRIP_S):
            continue
        near = [q for q in c["pts"] if abs(q[0] - t) <= 1.0]
        if near:
            _, x, y, w, h, _ = min(near, key=lambda q: abs(q[0] - t))
            if abs(p[1] - x) <= w / 2 + CAR_MARGIN and abs(p[2] - y) <= h / 2 + CAR_MARGIN:
                return c
    return None


def _continues(tr, prev) -> bool:
    """tr starts soon after and close to where prev ended: ByteTrack lost the object for a moment and gave a new ID."""
    a, b = prev["pts"][-1], tr["pts"][0]
    return prev["cls"] == tr["cls"] and 0 <= b[0] - a[0] <= MERGE_GAP_S and math.hypot(b[1] - a[1], b[2] - a[2]) <= MERGE_DIST


def objects(raw: list[dict], names: dict | None = None) -> list[dict]:
    """Drop flicker, stitch split tracks and name each object (car#1, person#3) in order of first appearance.
    names: kept between calls while a video is still being tracked, so a name once shown never changes or vanishes.
    A track gets its number once it has lasted MIN_SECONDS, even while its confidence is still too low to show it:
    a parked car in view from the start that turns confident only later still gets a lower number than a car that
    arrived after it. The cost is a gap in the numbers for each such track that never turns confident."""
    names = {} if names is None else names
    key = lambda tr: (tr["cls"], *(round(v, 4) for v in tr["pts"][0][:3]))
    mean = lambda tr: sum(p[5] for p in tr["pts"]) / len(tr["pts"])
    count = lambda cls: len({n for n in names.values() if n.startswith(cls + "#")})
    long = sorted((tr for tr in ({"cls": tr["cls"], "pts": sorted(tr["pts"])} for tr in raw)
                   if tr["pts"][-1][0] - tr["pts"][0][0] >= MIN_SECONDS), key=lambda tr: (tr["pts"][0][0], -mean(tr)))
    for tr in long:
        if key(tr) not in names:
            prev = next((p for p in long if key(p) in names and _continues(tr, p)), None)  # a new ID keeps its number
            names[key(tr)] = names[key(prev)] if prev else f'{tr["cls"]}#{1 + count(tr["cls"])}'
    rank = {k: i for i, k in enumerate(names)}
    # ("shown", ...) marks a track already shown: it stays even if its mean confidence later dips under MIN_CONF
    kept = sorted((tr for tr in long if mean(tr) >= MIN_CONF or ("shown", *key(tr)) in names),
                  key=lambda tr: (tr["pts"][0][0], rank[key(tr)]))
    for tr in kept:
        names[("shown", *key(tr))] = names[key(tr)]

    # ByteTrack starts a new ID when an object is lost for a moment; stitch those pieces back together
    found: list[dict] = []
    for tr in kept:
        prev = next((o for o in found if _continues(tr, o)), None)
        if prev:
            prev["pts"] += tr["pts"]
        else:
            found.append(tr)

    used = set()
    for o in found:
        k = key(o)
        if names[k] in used:  # rare: a new ID inherited the number of an object that is still shown on its own
            names[k] = f'{o["cls"]}#{1 + count(o["cls"])}'
        used.add(names[k])
        o["name"] = names[k]
        size = sum(max(p[3], p[4]) for p in o["pts"]) / len(o["pts"])
        o["moved"] = _spread(o["pts"]) > MOVED * size
    return found


def boxes(objs: list[dict]) -> list[dict]:
    """Per object, its box at each sampled moment, for drawing on the video: [t, x, y, w, h] (centre, fractions)."""
    return [{"name": o["name"], "cls": o["cls"], "conf": round(sum(p[5] for p in o["pts"]) / len(o["pts"]), 2),
             "pts": [[round(p[0], 2), *(round(v, 4) for v in p[1:5])] for p in o["pts"]]} for o in objs]


_detector = None
_detect_lock = threading.Lock()  # its own model: tracking keeps ByteTrack state on _model for a whole video


WAIT_FOR_TRACKER_S = 90  # longest a frame waits for tracking to reach it (it reads ~1 s of video per second at 960)
AHEAD_S = MIN_SECONDS + 0.5  # tracking must be this far past a frame: an object counts only once tracked MIN_SECONDS


def detections(video_id: str, t: float, jpeg: bytes) -> list[dict]:
    """People and vehicles in one frame, for the VLM to describe instead of counting them itself. From the tracker,
    with its IDs (car#14), waiting up to WAIT_FOR_TRACKER_S for tracking to pass t, so frame names match the Events
    tab; YOLO on this frame alone (exact counts, no IDs) only if there is no tracking job or it is too far behind."""
    job = find_job(video_id)
    deadline = time.monotonic() + WAIT_FOR_TRACKER_S
    while job and job["status"] == "running" and job.get("seen", 0) < t + AHEAD_S and time.monotonic() < deadline:
        time.sleep(0.1)
        job = JOBS.get(video_id)  # gone if the browser cleared this video
    if job and (job["status"] == "done" or job.get("seen", 0) >= t + AHEAD_S):
        found = []
        for o in job.get("boxes", []):
            # in the frame if its track spans t (1 s slack, as "in view at the start"): a parked car the detector
            # misses in some samples is still there; requiring a sample near t dropped such cars from frame lists
            if not o["pts"][0][0] - 1.0 <= t <= o["pts"][-1][0] + 1.0:
                continue
            around = [p for p in o["pts"] if abs(p[0] - t) <= 1.0]
            _, x, y, w, h = min(o["pts"], key=lambda p: abs(p[0] - t))
            # moving: its centre shifted more than a quarter of its box size within 1 s either side
            moving = len(around) > 1 and math.hypot(around[-1][1] - around[0][1], around[-1][2] - around[0][2]) > 0.25 * max(w, h)
            found.append({"name": o["name"], "category": o["cls"], "box": [round(v, 3) for v in (x, y, w, h)],
                          "moving": moving, "confidence": o["conf"]})
        return found

    import cv2
    import numpy as np

    global _detector
    frame = None
    if video_id in VIDEOS:  # the uploaded video's own frame: sharper than the browser's 640 px JPEG
        cap = cv2.VideoCapture(VIDEOS[video_id])
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        cap.release()
    if frame is None:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("the frame could not be decoded")
    with _detect_lock:
        if _detector is None:
            _detector = load_yolo()
        r = _detector.predict(frame, classes=list(CLASSES), conf=MIN_CONF, imgsz=IMGSZ, agnostic_nms=True, verbose=False)[0]
    counts: dict[str, int] = {}
    found = []
    for c, xywh, conf in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist(), r.boxes.conf.tolist()):
        cls = CLASSES[c]
        counts[cls] = counts.get(cls, 0) + 1
        # no "#": these are not tracker IDs and do not carry over to the next frame
        found.append({"name": f"{cls} {counts[cls]}", "category": cls, "box": [round(v, 3) for v in xywh],
                      "moving": None, "confidence": round(conf, 2)})
    return found


def at_night(clock: datetime) -> bool:
    return clock.hour >= NIGHT[0] or clock.hour < NIGHT[1]


def events(raw: list[dict], duration: float, names: dict | None = None, start: datetime | None = None) -> list[dict]:
    """Turn raw tracks into a time-ordered event log. Each event: t, kind, subject (e.g. 'car#2'), text, and clock
    (site time) when the video's start time is known."""
    objects_ = objects(raw, names)
    cars = [o for o in objects_ if o["cls"] in VEHICLES]

    log: list[dict] = []
    conf = {o["name"]: round(sum(p[5] for p in o["pts"]) / len(o["pts"]), 3) for o in objects_}
    add = lambda t, kind, o, text: log.append({"t": round(t, 1), "kind": kind, "subject": o["name"], "text": text,
                                               "confidence": conf[o["name"]]})
    at_start = [o for o in objects_ if o["pts"][0][0] <= 1.0]
    if at_start:
        names = ", ".join(o["name"] for o in at_start)
        log.append({"t": 0.0, "kind": "in_view", "subject": None, "text": f"In view at the start: {names}",
                    "subjects": {o["name"]: conf[o["name"]] for o in at_start}})

    for o in objects_:
        first, last = o["pts"][0], o["pts"][-1]
        stay = last[0] - first[0]
        if first[0] > 1.0:
            car = _car_at(first, cars, first[0], got_in=False) if o["cls"] == "person" else None
            if car:
                add(first[0], "got_out", o, f'{o["name"]} got out of {car["name"]}')
            elif o["moved"] or _at_edge(first) or (o["cls"] == "person" and stay >= 10):
                add(first[0], "arrived", o, f'{o["name"]} {"entered" if _at_edge(first) else "appeared"}')
            # else: a parked object that was detected late, not an arrival
        if last[0] < duration - 1.0:
            car = _car_at(last, cars, last[0], got_in=True) if o["cls"] == "person" else None
            if car:
                add(last[0], "got_in", o, f'{o["name"]} got into {car["name"]}')
            elif o["moved"] or _at_edge(last):
                add(last[0], "left", o, f'{o["name"]} {"left" if _at_edge(last) else "went out of view"}')
        if o["cls"] == "person" and stay >= LOITER_S and _spread(o["pts"]) <= LOITER_SPREAD:
            add(first[0], "loitering", o, f'{o["name"]} loitering: in view {stay:.0f} s with little movement')
        if o["cls"] in ANIMALS:
            add(first[0], "animal", o, f'{o["name"]} in view')
        if o["cls"] == "person" and start and at_night(seen := start + timedelta(seconds=first[0])):
            add(first[0], "after_hours", o, f'{o["name"]} on site after hours ({seen:%H:%M})')
    for e in log:
        e["clock"] = (start + timedelta(seconds=e["t"])).isoformat() if start else None
    log.sort(key=lambda e: e["t"])
    return log


# shortcut: running jobs live in this process's memory (a restart loses them and the browser re-uploads); finished
# ones are also saved to TRACKS_DIR. Move both to a shared store before running more than one backend worker
JOBS: dict[str, dict] = {}
TRACKS_DIR = Path(__file__).resolve().parents[2] / ".tracks"


def find_job(video_id: str) -> dict | None:
    """The tracking job for a video: in memory, else a finished one saved before a restart."""
    if video_id in JOBS or not re.fullmatch(r"[A-Za-z0-9-]{8,64}", video_id):
        return JOBS.get(video_id)
    try:  # a missing, truncated or out-of-date file is treated as no job: the browser uploads the video again
        job = TrackJob.model_validate_json((TRACKS_DIR / f"{video_id}.json").read_text(encoding="utf-8")).model_dump()
    except (OSError, ValueError):  # pydantic's ValidationError is a ValueError
        return None
    # saved before 'in view at the start' named its objects one by one: the vote can't filter it, so track again
    if any(e["subjects"] is None for e in job["events"] if e["kind"] == "in_view"):
        return None
    JOBS[video_id] = job
    return job


LOCK = threading.Lock()  # guards changes to a job and its file (vote, publish, final save) against readers


def save(video_id: str, job: dict) -> None:
    """Write the job file whole or not at all (a half-written file would lose the job at the next restart)."""
    TRACKS_DIR.mkdir(exist_ok=True)
    tmp = TRACKS_DIR / f"{video_id}.json.tmp"
    tmp.write_text(json.dumps(job), encoding="utf-8")
    os.replace(tmp, TRACKS_DIR / f"{video_id}.json")


def score(votes: dict | None) -> float:
    """The 70/30 vote on a tracked object (see YOLO_WEIGHT)."""
    vision = sum(votes.values()) / len(votes) if votes else 1.0
    return round(YOLO_WEIGHT * 1.0 + VLM_WEIGHT * vision, 3)


def vote(video_id: str, t: float, objects: list[dict]) -> None:
    """Record the vision model's vote on each tracked object in one frame (re-analysing a frame replaces its vote)."""
    job = find_job(video_id)
    if job is None:
        return
    with LOCK:
        tracked = {b["name"] for b in job.get("boxes", [])}  # only real tracker names: the browser can send anything
        for o in objects:
            if o.get("vote") is not None and o.get("name") in tracked:
                job.setdefault("votes", {}).setdefault(o["name"], {})[str(t)] = o["vote"]
        if job.get("status") == "done":  # keep votes across a restart
            save(video_id, job)


def shown_events(job: dict) -> list[dict]:
    """Events the vote passes (score >= EVENT_CUTOFF), each with its score; 'in view at the start' lists only those."""
    with LOCK:
        votes = json.loads(json.dumps(job.get("votes", {})))
    out = []
    for e in job.get("events", []):
        if e["kind"] == "in_view":
            ok = [n for n in e.get("subjects", {}) if score(votes.get(n)) >= EVENT_CUTOFF]
            if ok:
                out.append({**e, "text": "In view at the start: " + ", ".join(ok)})
        elif (s := score(votes.get(e["subject"]))) >= EVENT_CUTOFF:
            out.append({**e, "score": s})
    return out


def held_back(job: dict, shown: list[dict]) -> int:
    """How many events the vision model has rejected."""
    return sum(e["kind"] != "in_view" for e in job.get("events", [])) - sum(e["kind"] != "in_view" for e in shown)


def forget(video_id: str) -> bool:
    (TRACKS_DIR / f"{video_id}.json").unlink(missing_ok=True)
    return JOBS.pop(video_id, None) is not None
VIDEOS: dict[str, str] = {}  # video id -> its uploaded file while it is being tracked (kept out of JOBS: sent to the browser)


class Cancelled(Exception):
    pass


def run(video_id: str, path: str, start: datetime | None = None) -> None:
    """Background job: track the video, then publish its events in JOBS[video_id]."""
    job = JOBS[video_id]
    names: dict = {}
    VIDEOS[video_id] = path
    try:
        def publish(raw: list[dict], seen_s: float, **done) -> None:
            if JOBS.get(video_id) is not job:
                raise Cancelled  # the browser cleared this video: stop and free the tracker for the next one
            # events up to what has been read so far: objects still in view are not "gone" yet
            log = events(raw, seen_s, names, start)
            # shortcut: boxes are resent whole on every poll (a few hundred KB per 5 min clip); send only new ones if it gets slow
            update = dict(events=log, boxes=boxes(objects(raw, names)), seen=round(seen_s, 1), **done)
            with LOCK:
                job.update(update)

        raw, duration = track_video(path, lambda done, raw, t: publish(raw, t, progress=round(done, 3)))
        publish(raw, duration, status="done", progress=1.0, duration=round(duration, 1))
        with LOCK:
            save(video_id, job)
    except Cancelled:
        print(f"tracking cancelled for {video_id}")
    except Exception as e:  # report it to the browser instead of leaving the job "running" forever
        print(f"tracking failed for {video_id}: {e!r}")
        # our own ValueErrors are meant for the user; anything else (cv2, torch) stays in the server log
        job.update(status="error", error=str(e) if isinstance(e, ValueError) else "the video could not be tracked")
    finally:
        VIDEOS.pop(video_id, None)
        Path(path).unlink(missing_ok=True)
