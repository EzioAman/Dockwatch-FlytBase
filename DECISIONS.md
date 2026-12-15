# Decisions: Dockwatch, a drone security analyst agent

This file records every design choice we made for the FlytBase "Agentic AI Engineer" assignment, with a short reason for each and the trade-off it costs us. It is written for a reader who has not seen the code.

**How to read it.** Each decision has a number (D1, D2, …), a status, the choice, why we made it, and what it costs. *Accepted* means it is in the build today. *Replaced* decisions stay in the file, marked with what replaced them, so the reasoning is not lost. Numbers are measurements from this project unless marked otherwise.

**The brief in one line (from the assignment PDF).** A docked drone watches a property. The agent takes in telemetry and video, recognises objects and activity, keeps them for later reference, raises alerts, indexes frames so they can be queried by time or object, and answers follow-up questions. Graders open a deployed link, read a report and watch a 5 to 8 minute video. Deadline: Wed 16 Dec 2026, 11:00 IST.

---

## At a glance

| # | Decision | Status |
|---|---|---|
| D1 | Real security-camera video (MEVA), not text-only frames | Accepted |
| D2 | Simulated docked-drone telemetry, held at a real MEVA camera's calibration | Accepted |
| D3 | Two models in the pipeline: YOLO + tracker measures, a vision model describes and judges | Accepted |
| D4 | YOLO gets the larger say: the 70/30 vote on every event | Accepted |
| D5 | The vision model trusts the detector unless it can point to the mistake | Accepted |
| D6 | Look at the video every 3 s, send a frame only when something moved | Accepted (experimental switch, on by default) |
| D7 | One frame in flight at a time | Accepted |
| D8 | Speed: warm start, short waits, newest video wins | Accepted |
| D9 | Real-Time mode: skip YOLO entirely | Accepted (experimental switch, off by default) |
| D10 | Alerts: tracker rules plus the vision model's own judgement, no fixed list | Accepted |
| D11 | Frame index in Qdrant with local embeddings | Accepted |
| D12 | A LangGraph agent with two tools, and no server-side chat memory | Accepted |
| D13 | Groq first, OpenRouter as fallback; Gemini removed | Accepted |
| D14 | Public-endpoint safety limits | Accepted |
| D15 | Stack: Python 3.14 + FastAPI, Next.js dashboard | Accepted |
| D16 | Hosting | **Open** |

---

## Data

### D1. Real security-camera video, not text-only frames — Accepted
- **Choice:** two 5-minute clips from the MEVA dataset (Kitware Inc. and IARPA, CC BY 4.0), filmed by fixed security cameras at the Muscatatuck training site, Indiana, in March 2018. G328 is a quiet parking lot; G436 is a busy kerb with a pickup and a U-turn. A clip of a bear filmed by a home security camera is used as an extra night-time test; its source and licence are not recorded yet, so record them before showing it.
- **Why:** the PDF allows simulated text frames, but grading asks that frames are "described meaningfully". Real video lets a vision model describe what is actually there.
- **Cost:** real video needs real models, which brings rate limits and speed problems (D6–D9). Credit MEVA in the report and the video.
- **Not used:** MEVA's example videos, which have the answers drawn on them. Full provenance and checksums are in `dataset/README.md`.

### D2. Simulated docked-drone telemetry, held at a real MEVA camera's calibration — Accepted
- **Choice:** position, height, heading, tilt and field of view are computed from MEVA's camera calibration files (KRTD), not invented. G328: 39.050499, -85.528535, 5.9 m up, facing 152°, view 67.5°. The site time is the start time in the file name (UTC-4) plus seconds into the video.
- **Why:** the brief asks for telemetry; real numbers can be checked. They match the camera arrows on MEVA's site-map PDF and the view cone drawn on the satellite map.
- **Cost:** MEVA has no drone flight logs for these clips. The setup is a docked drone holding station over the property: its telemetry (position, altitude, heading, tilt, field of view) is simulated, held at a real MEVA camera's calibration, and the dashboard labels it "Simulated telemetry". Say this plainly.

---

## The pipeline

### D3. YOLO + tracker measures, the vision model describes and judges — Accepted
```
Video ─┬─> YOLO26s + ByteTrack, whole video, 5 frames/s ──> events: arrived, left, got in/out, loitering, animal, after hours
       │                                                                 │ (each event voted on, D4)
       └─> browser looks every 3 s, sends a frame on motion (D6) ──> /analyze:
             detector objects at that moment ─> vision model: colour, what each is doing, anything the
             detector can't see (animals, fire, smoke) with a box, and a "suspicious" judgement
             ─> frame index (Qdrant, D11) ──────────────────────────> chat agent (D12) reads both
```
- **Why:** the vision model alone could not be trusted with counts or timing. It re-counted the same parked row differently in every frame and repeated its last description. A detector plus a tracker gives each object an ID (car#14) and exact times; the vision model adds what a detector cannot say: colour, what someone is doing, and whether it matters.
- **Option rejected:** letting the vision model carry object IDs between frames. It only sees frames sent on motion, at least 9 s apart, so it would have to guess that a car now is the car from 9 s ago, and it misses short actions in between.
- **Measured:** YOLO26s at 5 frames/s took 195 s for G328 and 181 s for G436 (5 minutes each) on this laptop's CPU. YOLO26n was 2.7x faster but missed the cyclist; 3 frames/s lost the start of a fast car.
- **Cost:** about 3 minutes of CPU per 5-minute clip, and the ultralytics licence is AGPL-3.0. Very distant people are missed, and overlapping people split into extra IDs (three walkers became five).

### D4. YOLO gets the larger say: the 70/30 vote — Accepted
- **Choice:** every tracker event gets a score = 0.7 × YOLO's vote + 0.3 × the vision model's vote, and is shown at 0.75 or more.
  - YOLO's vote is 1 for every track it kept (mean confidence ≥ 0.35).
  - The vision model's vote is the average of its votes across frames: its own confidence when it sees the object, 0 when it rejects it. Until it has looked, it is assumed to agree.
  - In practice an event shows the moment the tracker finds it, and is hidden only if the vision model rejects the object.
- **Why YOLO gets the larger say:**
  - **Accuracy:** YOLO measures every 0.2 s; the vision model sees a few still frames. Measurement should outrank a description.
  - **Speed:** waiting for the vision model before showing an event took minutes on the free tier (D13). With YOLO leading, events appear as fast as tracking runs.
  - **The vision model still has a veto:** it catches detector mistakes it can point to (D5).
- **How we got here (replaced versions):**
  1. *Both must agree, with YOLO's raw confidence:* 0.7 × confidence + 0.3 × vision vote ≥ 0.6. It held back 27 of 29 events on G328, and hid a real car (car#20) because far cars score about 0.30 on raw confidence.
  2. *Cutoff lowered to 0.5:* car#20 still scored 0.48 and stayed hidden.
  3. *Current version:* a kept track counts as a full YOLO vote.
- **Cost:** a detector mistake the vision model does not notice still shows. The vision model only votes on frames that were sent, so an object seen only between sent frames is never checked.

### D4b. YOLO input size 960, not 640 — Accepted
- **Choice:** YOLO runs at 960 pixels (`IMGSZ = 960`).
- **Why:** at 640 it found 5–6 of about 16 people on the hospital clip (most are 10–40 px tall); at 960 it found 11–12, with no false detections seen.
- **Cost:** about 1.7 times the time. Measured on 3 frames of one clip only.

### D5. The vision model trusts the detector unless it can point to the mistake — Accepted
- **Choice:** the prompt says the detector measured these objects, so treat every entry as real. The model may mark one as not seen only when nothing is at its box or the box clearly holds a different kind of thing, and must then say what it really is. Small, far, dark or partly hidden is not a mistake.
- **Why:** on the bear clip YOLO took a mailbox for a person; on G328 the vision model rejected none of 82 real people and cars. We want it to argue with the detector only with evidence.
- **Replaced:** a hard-coded line ("a mailbox or post is not a person"), removed because rules must not be written for one test case.
- **Also:** a rejected object is kept, marked "unconfirmed by the vision model", never deleted, because at night the vision model can miss a small, far person.

---

## Speed

### D6. Look every 3 s, send a frame only when something moved — Accepted (experimental switch, on by default)
- **Choice:** the browser takes a smoothed 64×36 grey thumbnail every 3 s and compares it with the one from 3 s before. It sends the frame when at least 2 pixels changed by more than 40 brightness levels, no sooner than 9 s after the last send. The first frame is always sent. A sent frame carries the image from 3 s earlier, so the model can say what moved.
- **Why:**
  - **Speed and quota:** the free vision model answers about 2 frames a minute (D13). Sending every frame of a 5-minute video would take most of an hour.
  - **Accuracy:** an earlier version sampled every 10 s and missed motion. A maroon car crossing G328 at 0:26–0:34 was caught in one frame, and the agent answered "no car crossed" because a single still cannot show motion. Comparing frames 3 s apart catches it, and the earlier image shows the direction.
- **Measured on G328:** 10 frames sent out of 100 looks, at 0:00, 0:12, 0:21, 0:30, 0:39, 0:48, 3:03, 3:12, 4:03 and 4:12. That covers both cars, the walkers and the cyclist. On a still scene the thumbnail changes 0–1 pixels; the moving cars change 2–14.
- **Cost:** movement smaller than 2 thumbnail pixels in 3 s is never sent (very small, distant or slow). Thresholds were tuned on two clips. Each send carries two images, so it uses more tokens. On the busy G436 clip, motion is constant and the 9 s spacing caps it at 34 sends per 5 minutes.

### D7. One frame in flight at a time — Accepted
- **Choice:** the browser sends the next frame only after the previous one is answered.
- **Why:** each frame is sent with the previous frame's analysis as context, so it must be finished first. Sending two at once caused trouble in testing and was rolled back.
- **Cost:** no parallel speed-up; the order of frames is always right.

### D8. Speed fixes: warm start, short waits, newest video wins — Accepted
- **YOLO warms up when the server starts**, so the first upload skips about 5 s of model loading. First frame after upload: 4.4–8.8 s in our tests.
- **Frames take the Groq keys in turn:** frame 1 goes to key 1, frame 2 to key 2, frame 3 to key 3, frame 4 to key 1, and so on. A key that took a frame less than 5 s ago waits out the rest of the 5 s first. If that key is rate limited, the frame goes straight to OpenRouter. This spreads the per-account limits evenly. A third key answered a real frame in 1.3–2.5 s.
- **The chat agent keeps the old rule:** the first Groq key that is not rate limited, a limit under 10 s is waited out (the free fallback took 13–125 s), then OpenRouter.
- **NVIDIA's free API was tried and not used:** its vision model (Nemotron 3.5 Super VL) took 20–26 s a frame and missed the bear alert; Kimi returned "overloaded".
- **The newest uploaded video wins:** a still-running tracking job from an earlier video is dropped. Before this fix, a leftover job made the next video wait 91.5 s per frame.
- **Tracking publishes its events every 1 s of video**, so frames and the chat can use the part already tracked.
- **More Groq keys** (each from another Groq account) multiply capacity. Groq's free limit is per account: about 1,000 output tokens a minute, and one frame answer uses about 500–650, so each account adds about 2 frames a minute.

### D9. Real-Time mode: skip YOLO entirely — Accepted (experimental switch, off by default)
- **Choice:** a switch that sends frames straight to the vision model, with no upload for tracking and no wait for the tracker.
- **Why:** to show the speed ceiling of the vision model on its own, and to be honest about where the time goes.
- **Measured:** the bear at 0:09 was found and flagged in 14.4 s (on the OpenRouter fallback; Groq was busy).
- **Cost:** no tracker IDs, no events (arrived, left, loitering), less exact counts.
- **Honest limit:** this is not real-time. The bottleneck is the free vision model, not YOLO. Real real-time needs a paid or local vision model.

---

## Alerts

### D10. Tracker rules plus the vision model's own judgement, no fixed list — Accepted
- **Tracker events (rules on measured tracks):** arrived/entered, left/went out of view, got into a car (only if that car drives off within 120 s), got out of a car (only if it arrived within 120 s before), loitering (a person in view ≥ 60 s who moves less than 15% of the frame), an animal in view, and a person on site after hours (first seen between 22:00 and 05:00 site time, the PDF's "loitering at midnight" example; only for clips whose start time is known). Loitering, animals and after-hours people are alerts: their objects get a red box and a toast.
- **Vision-model alerts:** the model flags a frame when what it sees, taken together, would need a security guard's attention: a hazard, an intrusion, a risk to a person, an animal or the property, or people, vehicles and animals interacting in a way that is not routine. It gives a reason in under 12 words and a box for anything the detector does not track (the bear, fire, smoke). The whole picture gets a red outline.
- **Why no fixed list:** a real case can be anything. An earlier prompt listed fire, climbing, weapons and so on; it was replaced so the model judges by meaning.
- **Night-time and "midnight" rules:** dropped by choice. The clips are daytime and the site clock comes from the file name.
- **Measured:** on the bear clip at 0:09, the animal got a box and the frame was flagged "Animal moving through the property at night".
- **Recommendations:** every flagged frame also carries a short recommended action (at most 160 characters), for example "Guard to check driveway and safely remove animal from property". It shows in the alert notification, the frame list and the agent's answer.
- **Fix found on the way:** Qwen measures a box's height against the image width. Its boxes were corrected by the image's width-to-height ratio, which matched the tracker's boxes to within 0.01.

---

## Memory and the agent

### D10b. Answer from memory when every model is rate limited — Accepted
- **Choice:** `query.py` reads keywords from the question and runs the same filtered frame search the agent uses, with no LLM call.
- **Why:** the chat still answers basic questions when Groq and OpenRouter are both rate limited.
- **Cost:** keyword matching only; no reasoning across frames.

### D11. Frame index in Qdrant with local embeddings — Accepted
- **Choice:** every analysed frame is turned into a 384-number vector on the server (FastEmbed `BAAI/bge-small-en-v1.5`, no API) and stored in Qdrant with its time, site clock, object categories and the suspicious flag. It can be searched by meaning, time range, object category or flagged-only.
- **Why:** the PDF asks for an index queryable by time or by object; vector search also lets "a grey car stopping at the kerb" find the right frame.
- **Cost:** Qdrant Cloud was unreachable from the development machine, so the backend falls back to Qdrant on local disk with the same code. Analysed frames are also cached in the browser, so reloading a video makes no new model calls.

### D12. A LangGraph agent with two tools, and no server-side chat memory — Accepted
- **Choice:** a LangGraph loop (model → tools → model) with two tools: `search_frames` (the frame index) and `list_events` (the tracker's log, after the vote). It must answer only from what the tools return, in a fixed format: one bold sentence, then at most 3 timed bullets. Only the frames the answer mentions are linked under it.
- **Memory, and why there is no LangGraph `MemorySaver`:**
  - **Conversation memory:** the browser sends the whole chat, up to 20 messages, with every question, so follow-ups work without server state.
  - **Video memory:** the agent pulls it through its tools, from the frame index and the tracker log. That is what keeps context across the whole video.
  - **Why not `MemorySaver`:** it would keep the same chat again in server memory, it is lost on restart, and it breaks with more than one server worker.
- **Measured:** 10 of 11 chat eval questions passed on the 15 Dec run (the miss, "when did the person appear", was a re-tracked ID mismatch in the test setup); an earlier run passed 11 of 11 (`backend/evals/chat_eval.py`), including a follow-up, a time between frames, a nonexistent object, an off-topic question and a prompt-injection attempt.
- **Cost:** while a video is still processing, answers cover only part of it; the agent says how far, and the dashboard shows a highlighted "still processing" notice.

---

## Models and providers

### D13. Groq first, OpenRouter as fallback; Gemini removed — Accepted
- **Choice:** vision `qwen/qwen3.8-27b` and the agent `openai/gpt-oss-120b`, both on Groq's free tier. On a Groq rate limit, the same request goes to OpenRouter's free models, tried in a fixed order (Gemma 4 31B, Nemotron 3.5 Super VL, Muse Ember).
- **Why:** free, and Groq is fast (a frame in 4–9 s). Only one Groq model on this account takes images.
- **Measured cost of "free":** about 2 frames a minute per Groq account; a frame via OpenRouter took 15–80 s. Free fallback models vary in quality, so their output is checked against the schema and retried once.
- **Gemini, removed:** a one-line request got no answer in 120 s, and earlier calls returned "high demand" errors. It made the fallback slower, not faster.
- **Key rotation:** Groq's limits are per account, so vision frames take the Groq keys in turn (GROQ_API_KEY, GROQ_API_KEY2, ...), and each key rests 5 s between frames to spread its load. If the key whose turn it is is rate limited, that frame goes straight to OpenRouter. The agent uses the first free key.
- **Bug found:** the Groq SDK silently retried each rate-limited request with long waits before our fallback could react. Its retries are now off.

---

## Safety

### D14. Public-endpoint safety limits — Accepted
- API keys stay on the server, never in the browser or in logs.
- Rate limits per minute: analyse 30, remember 300, track 10, chat 10.
- Uploads: videos up to 200 MB and 15 minutes; frames must be JPEG; stored analyses are capped in size; video IDs must match a strict pattern, so no file paths can be smuggled in.
- The vision model's votes are bounded to 0–1, and only names the tracker made are accepted.
- The agent can only search the video it was asked about, and refuses questions about anything else.

---

## Stack and hosting

### D15. Python 3.14 + FastAPI backend, Next.js dashboard — Accepted
- **Backend:** Python 3.14 with uv, FastAPI, LangGraph, ultralytics 8.4.239 (YOLO26s, CPU), Qdrant, FastEmbed, pytest (69 tests). 3.14 because onnxruntime, which FastEmbed needs, had no wheels for 3.15.
- **Frontend:** Next.js 16.5.1, React 19, Tailwind 4, shadcn, pnpm. Layout: frames on the left, satellite map in the centre, video and chat on the right; the map is Leaflet with Esri imagery.
- **Why:** FastAPI and LangGraph were already familiar; a real dashboard is a brownie point in the PDF.

### D16. Hosting — Open
- Needs: a backend host with about 2 GB of memory for CPU YOLO and the embedding model, one server worker (tracking jobs live in memory and frames are kept on local disk), the frontend's address allowed, and the API keys set as secrets.
- Candidates noted but not decided: Hugging Face Spaces (Docker), Render, Railway, Fly.io; Vercel for the frontend. Free tiers and their sleep rules were not verified.

---

## Known limits to state in the report
- Free-tier rate limits make a 5-minute video take many minutes to analyse.
- Night footage is harder: a mailbox was taken for a person.
- The tracker's rules and the motion thresholds were tuned on two clips.
- The drone's telemetry is simulated and constant (a docked drone holding station), taken from a real MEVA camera's calibration; the footage is from that camera, about 6 m up, not from a flying drone.
- The ultralytics licence is AGPL-3.0.

## Sources
- MEVA dataset: https://mevadata.org · AWS listing https://registry.opendata.aws/mevadata/ · paper https://arxiv.org/abs/2012.00914 (licence CC BY 4.0)
- MEVA camera calibration: https://gitlab.kitware.com/meva/meva-data-repo/-/tree/master/metadata/camera-models/krtd
- MEVA site map: https://mevadata-public-01.s3.amazonaws.com/phase2-known-facility-site-map.pdf
- Decision-record format, adapted from Michael Nygard's ADRs (context, decision, status, consequences): https://www.martinfowler.com/bliki/ArchitectureDecisionRecord.html
