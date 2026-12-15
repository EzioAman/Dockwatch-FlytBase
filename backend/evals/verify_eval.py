"""End-to-end checks of the frame pipeline on a running backend (real YOLO, real models, real memory and chat).

    python evals/verify_eval.py --url http://localhost:8010

Checks:
- bear clip: at 0:09 the vision model lists an animal with a box and flags the frame (an animal on the property is
  not routine). The tracker's events are scored by the 70/30 vote; the report lists shown and held-back events.
- school clip (G328, real people and cars): the vision model rejects at most 1 in 10 detector entries.
- Real-Time mode: a frame sent with realtime=true is answered without tracker names (no YOLO), and its time is logged.
Writes evals/verify_eval_results.md.
"""
import argparse
import base64
import time
import uuid
from pathlib import Path

import cv2
import httpx

VIDEOS = Path(__file__).resolve().parents[2] / "dataset" / "videos"
BEAR = VIDEOS / "Surveillance_camera_captures_bear_in_Franklin_County_for_first_time_in_nearly_20_years.webm"
SCHOOL = VIDEOS / "2018-03-07.11-55-01.12-00-01.school.G328.mp4"


def jpeg(path: Path, t: float) -> str:
    c = cv2.VideoCapture(str(path)); c.set(cv2.CAP_PROP_POS_MSEC, t * 1000); ok, f = c.read(); c.release()
    assert ok, f"no frame at {t} s in {path.name}"
    f = cv2.resize(f, (640, round(640 * f.shape[0] / f.shape[1])))
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


def run(api: str, path: Path, times: list[float], question: str | None, realtime: bool = False) -> tuple[dict, list[dict], str | None]:
    vid = "eval" + uuid.uuid4().hex[:20]
    if not realtime:
        with open(path, "rb") as fh:
            httpx.post(f"{api}/track", data={"video_id": vid}, files={"video": (path.name, fh, "video/mp4")}, timeout=120).raise_for_status()
    frames, history = [], []
    for t in times:
        for _ in range(3):
            t0 = time.perf_counter()
            r = httpx.post(f"{api}/analyze", json={"video_id": vid, "t": t, "image": jpeg(path, t), "history": history[-1:],
                                                  "realtime": realtime}, timeout=300)
            if r.status_code != 429:
                break
            time.sleep(20)
        r.raise_for_status()
        j = r.json()
        frames.append({"t": t, "model": j["model"], "seconds": round(time.perf_counter() - t0, 1), **j["analysis"]})
        history.append({"t": t, "analysis": j["analysis"]})
    answer = None
    if question:
        r = httpx.post(f"{api}/chat", json={"video_id": vid, "messages": [{"role": "user", "content": question}]}, timeout=300)
        r.raise_for_status()
        answer = r.json()["answer"]
    job = {}
    if not realtime:
        while (job := httpx.get(f"{api}/track/{vid}").json())["status"] == "running":
            time.sleep(2)
        httpx.delete(f"{api}/track/{vid}")
    return job, frames, answer


def scored(job: dict) -> tuple[list[str], list[str]]:
    """The backend's own vote (tracking.shown_events) on the finished job: (shown, hidden)."""
    from backend import tracking
    shown = tracking.shown_events(job)
    keep = {(e["t"], e["subject"]) for e in shown}
    return ([f"{e['text']} ({e['score']:.2f})" for e in shown if e["kind"] != "in_view"],
            [e["text"] for e in job.get("events", []) if e["kind"] != "in_view" and (e["t"], e["subject"]) not in keep])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8010")
    api = p.parse_args().url.rstrip("/")
    lines, ok_all = ["# Vision-verifies-detector eval", ""], True

    job, frames, answer = run(api, BEAR, [0, 9, 18, 20], "What happened in the video?")
    lines += ["## Bear clip", "", "| t | model | s | animals with a box | flagged | description |", "|---|---|---|---|---|---|"]
    for f in frames:
        animals = [o["name"] for o in f["objects"] if o["category"] == "animal" and o.get("box")]
        lines.append(f"| {f['t']:g} | {f['model']} | {f['seconds']} | {', '.join(animals)} | {f['reason'] if f['suspicious'] else ''} | {f['description']} |")
        if f["t"] == 9:
            ok = bool(animals) and f["suspicious"]
            ok_all &= ok
            print("PASS" if ok else "FAIL", f"bear 0:09: animal boxes {animals}, flagged {f['suspicious']}: {f['reason']} [{f['model']}]")
    shown, held = scored(job)
    print("INFO bear events shown:", shown, "| held back:", held)
    print("INFO bear chat:", answer)
    lines += ["", "Events shown by the 70/30 vote: " + ("; ".join(shown) or "none"), "",
              "Held back: " + ("; ".join(held) or "none"), "", f"Chat: *What happened in the video?* -> {answer}", ""]

    job, frames, _ = run(api, SCHOOL, [0, 10, 20, 30, 40], None)
    det = [(f["t"], o) for f in frames for o in f["objects"] if "#" in o["name"]]
    rejected = [(t, o) for t, o in det if o["seen"] is False]
    ok = len(rejected) <= len(det) / 10
    ok_all &= ok
    print("PASS" if ok else "FAIL", f"school: {len(rejected)} of {len(det)} detector entries rejected:",
          [(t, o["name"], o["description"]) for t, o in rejected])
    lines += ["## School clip G328 (real people and cars)", "",
              f"{len(rejected)} of {len(det)} detector entries rejected (limit 1 in 10). Result: {'PASS' if ok else 'FAIL'}", ""]
    lines += [f"- {t:g} s {o['name']}: {o['description']}" for t, o in rejected]
    shown, held = scored(job)
    print(f"INFO school events: {len(shown)} shown, {len(held)} held back:", held[:8])
    lines += ["", f"Events: {len(shown)} shown, {len(held)} held back: " + "; ".join(held), ""]

    _, frames, _ = run(api, BEAR, [9], None, realtime=True)
    f = frames[0]
    ok = not any("#" in o["name"] for o in f["objects"]) and f["model"] != "tracker/no-change"
    ok_all &= ok
    print("PASS" if ok else "FAIL", f"real-time 0:09: {f['seconds']} s via {f['model']}, objects {[o['name'] for o in f['objects']]}, flagged {f['suspicious']}")
    lines += ["## Real-Time mode (no YOLO)", "", f"0:09 answered in {f['seconds']} s via {f['model']}; objects: "
              + ", ".join(o["name"] for o in f["objects"]) + f"; flagged: {f['reason'] if f['suspicious'] else 'no'}. Result: {'PASS' if ok else 'FAIL'}", ""]

    lines.insert(1, f"**{'ALL PASS' if ok_all else 'FAILURES'}**, {time.strftime('%Y-%m-%d %H:%M')}, {api}")
    out = Path(__file__).with_name("verify_eval_results.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("ALL PASS" if ok_all else "FAILURES", "; report:", out)


if __name__ == "__main__":
    main()
