"""Answers basic questions straight from the frame index, with no LLM call: the fallback when every model provider
is rate limited. It reads keywords from the question and runs the same filtered search the agent's tool uses."""

import re

from backend import memory, tracking

from backend.schemas import CATEGORIES
WORDS = {  # question word -> stored category
    "person": "person", "persons": "person", "people": "person", "man": "person", "men": "person", "woman": "person",
    "women": "person", "pedestrian": "person", "pedestrians": "person", "someone": "person",
    "car": "car", "cars": "car", "truck": "truck", "trucks": "truck", "pickup": "truck", "bus": "bus", "buses": "bus",
    "motorcycle": "motorcycle", "motorcycles": "motorcycle", "motorbike": "motorcycle",
    "bicycle": "bicycle", "bicycles": "bicycle", "bike": "bicycle", "bikes": "bicycle", "cyclist": "bicycle",
    "boat": "boat", "boats": "boat", "animal": "animal", "animals": "animal", "dog": "animal", "dogs": "animal",
}
# Loitering rule (ours, not from the dataset): people visible in frames covering at least this long, with no gap
# between those frames longer than MAX_GAP_S (sampled frames are 10 s apart; skipped unchanged ones up to 40 s).
LOITER_MIN_S = 60
MAX_GAP_S = 45
TIME = r"(\d{1,2}):(\d{2})"


def when(f: dict) -> str:
    t = f"{int(f['t'] // 60)}:{int(f['t'] % 60):02d}"
    return f"{f['clock'][11:19]} ({t})" if f.get("clock") else t


def line(f: dict, category: str | None = None) -> str:
    objs = [o for o in f["objects"] if category is None or o["category"] == category]
    seen = ", ".join(f"{o['count']} {o['color'] + ' ' if o['color'] else ''}{o['category']}" for o in objs)
    return f"- {when(f)}: {seen + '. ' if seen else ''}{f['description']}"


def time_range(q: str) -> tuple[float | None, float | None]:
    secs = [int(m) * 60 + int(s) for m, s in re.findall(TIME, q)]
    if len(secs) >= 2:
        return min(secs[:2]), max(secs[:2])
    if secs and re.search(r"\b(after|from|since)\b", q):
        return secs[0], None
    if secs and re.search(r"\b(before|until|till)\b", q):
        return None, secs[0]
    if secs:
        return max(0, secs[0] - 5), secs[0] + 5  # "at 3:20": the frame nearest that moment
    return None, None


def loitering(frames: list[dict]) -> list[tuple[dict, dict]]:
    runs, start, prev = [], None, None
    for f in frames:
        if start is None or f["t"] - prev["t"] > MAX_GAP_S:
            if start and prev["t"] - start["t"] >= LOITER_MIN_S:
                runs.append((start, prev))
            start = f
        prev = f
    if start and prev["t"] - start["t"] >= LOITER_MIN_S:
        runs.append((start, prev))
    return runs


def answer(video_id: str, question: str) -> dict:
    q = question.lower()
    words = re.findall(r"[a-z]+", q)
    category = next((WORDS[w] for w in words if w in WORDS), None)
    t_from, t_to = time_range(q)
    note = "\n\n(Answered from the frame index without an AI model: the model providers are busy.)"

    # the tracker's event log is the most reliable source for who came, went or loitered
    job = tracking.find_job(video_id)
    if job and job.get("events") and re.search(r"\b(loiter\w*|arriv\w*|enter\w*|left|leav\w*|got|events?|came|went|happened)\b", q):
        kind = "loitering" if "loiter" in q else None
        shown = tracking.shown_events(job)
        if held := tracking.held_back(job, shown):
            note = f"\n\n({held} more tracker events are not confirmed by the vision model.)" + note
        hits = [e for e in shown if (kind is None or e["kind"] == kind)
                and (category is None or (e["subject"] or "").split("#")[0] == category)
                and (t_from is None or e["t"] >= t_from) and (t_to is None or e["t"] <= t_to)]
        if job["status"] != "done":
            note = f"\n\n(Tracking has covered the video up to {job.get('seen', 0):.0f} s so far.)" + note
        if not hits:
            return {"answer": f"No matching events in the object tracker's log." + note, "frames": []}
        return {"answer": "From the object tracker:\n" + "\n".join(f"- {when(e)}: {e['text']}" for e in hits) + note,
                "frames": [e["t"] for e in hits]}

    if "loiter" in q:
        frames = memory.search(video_id, category="person", t_from=t_from, t_to=t_to, limit=memory.MAX_RESULTS)
        runs = loitering(frames)
        if not runs:
            return {"answer": f"No loitering found: people were not seen across frames spanning {LOITER_MIN_S} s or more." + note,
                    "frames": [f["t"] for f in frames]}
        text = "\n".join(f"- People visible from {when(a)} to {when(b)} ({int(b['t'] - a['t'])} s)" for a, b in runs)
        return {"answer": f"Possible loitering (people seen for {LOITER_MIN_S} s or more; frames cannot tell if it is the same person):\n{text}" + note,
                "frames": [f["t"] for a, b in runs for f in frames if a["t"] <= f["t"] <= b["t"]]}

    if re.search(r"\b(objects?|what was seen|what did you see|everything)\b", q) and not category:
        frames = memory.search(video_id, t_from=t_from, t_to=t_to, limit=memory.MAX_RESULTS)
        totals: dict[str, int] = {}
        for f in frames:
            for o in f["objects"]:
                totals[o["category"]] = totals.get(o["category"], 0) + 1
        if not totals:
            return {"answer": "No objects found in the analysed frames." + note, "frames": []}
        text = ", ".join(f"{c} (in {n} frame{'s' if n > 1 else ''})" for c, n in sorted(totals.items(), key=lambda x: -x[1]))
        return {"answer": f"Objects seen across {len(frames)} analysed frames: {text}." + note, "frames": [f["t"] for f in frames]}

    suspicious = bool(re.search(r"\b(suspicious|alerts?|flagged|unusual)\b", q))
    if category or suspicious or t_from is not None or t_to is not None:
        frames = memory.search(video_id, category=category, t_from=t_from, t_to=t_to, suspicious_only=suspicious,
                               limit=memory.MAX_RESULTS)
        what = " ".join(x for x in ("suspicious" if suspicious else "", f"{category} events" if category else "frames") if x)
        if not frames:
            return {"answer": f"No {what} found in the analysed frames." + note, "frames": []}
        return {"answer": f"{len(frames)} {what}:\n" + "\n".join(line(f, category) for f in frames) + note,
                "frames": [f["t"] for f in frames]}

    # anything else: closest frames by meaning (local embedding, still no LLM)
    frames = memory.search(video_id, query=question, limit=5)
    if not frames:
        return {"answer": "Nothing in the analysed frames yet." + note, "frames": []}
    return {"answer": "Closest matching frames (by meaning, no AI summary):\n" + "\n".join(line(f) for f in frames) + note,
            "frames": [f["t"] for f in frames]}
