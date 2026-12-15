# Notes for the 5–8 minute video

Talking points about decisions and trade-offs, with the numbers we actually measured. These are not a finished script. Every number has its source next to it.

## Data and telemetry

- **Test footage:** two clips from the MEVA dataset (Kitware Inc. and IARPA, CC BY 4.0), both from fixed security cameras at the Muscatatuck training site in Indiana. G436 shows a pickup and a U-turn; G328 is a quiet parking lot. Full provenance is in `dataset/README.md`.
- **Real telemetry:** the camera position and angles are computed from MEVA's own calibration files, not made up.
  - G436: 39.048601, -85.529009, 13.3 m up, facing 350°, tilt -8.9°, field of view 28.7°.
  - Cross-checks: the site-map PDF's camera arrows, and the view cone drawn over satellite imagery.
- **Honest limit:** MEVA has no drone flight logs for these clips. The setup is a docked drone holding station; its telemetry is simulated, held at a real MEVA camera's calibration, and labelled "Simulated telemetry" on the map.
- **Site time:** the time on screen is the file-name time (UTC-4, per MEVA's GPS readme) plus seconds into the video. So "14:58:27" means 3:20 into the G436 clip.

## Sampling history: a frame every 10 s (the mode used when "send only frames with motion" is off)

- A 5-minute video at 10 s gives 30 frames; at 15 s, 20 frames; at 20 s, 15 frames.
- **The core requirement** is logging arrivals and departures ("which car came and left"). A car driving through G436's narrow 29° view is on screen for only a few seconds, so the longer the gap, the more such events disappear completely.
- **What a longer gap would save:** fewer model calls. At 10 s per frame, Groq's free daily vision quota of about 100 requests covers only about 3 videos (that quota figure is from our notes, not rechecked).
- **The rejected idea:** analysing the first 20 s densely to get a faster first answer. What makes the first answer slow is the model's speed and rate-limit waits, not how often we sample. Dense sampling just uses up the quota sooner.

## Experimental: watch every 3 s, send only on motion

**How it got here:**
- **Version 1** compared each frame with the last frame sent, 10 s apart, and sent the frame if more than 0.5% of pixels had changed. It sent too many frames on the quiet clip, for two reasons:
  - It forced a send every 40 s, which alone means 8 or more frames per 5 minutes.
  - I picked the threshold from ffmpeg thumbnails, but the browser's direct downscale is much noisier: 0.2–0.8% on a still scene.
- **Version 1 also missed the event that mattered.** In G328, a maroon car drives across from 0:26 to 0:34. Sampling every 10 s caught it in one frame, which the model described as "a maroon car on the road". The agent then answered "no car crossed", because a single still can't show motion.

**Current rule:**
- **Every 3 s:** take a smoothed 64×36 grey thumbnail in the browser (256 px first, then 64 px) and compare it with the thumbnail from 3 s before.
- **Send** when at least 2 pixels changed by more than 40 brightness levels, and no sooner than 9 s after the last send. The first frame is always sent.
- **With a sent frame:** include the image from 3 s earlier, and tell the model that motion was detected, so it can say what moved.

**Measured: changed pixels in the 64×36 thumbnail between looks 3 s apart.**

| G328 (quiet parking lot) | Changed pixels |
|---|---|
| Still background (most of the clip) | 0–1 |
| White car, 0:12–0:21 | 2–9 |
| Maroon car, 0:27–0:39 | 2–14 |
| Three people walking, 3:03–3:18 | 2 |
| Cyclist, 4:03–4:15 | 2–3 |

- **G328 result:** 10 frames sent out of 100 checked, at 0:00, 0:12, 0:21, 0:30, 0:39, 0:48, 3:03, 3:12, 4:03 and 4:12. That covers both cars, the walkers and the cyclist.
- **G436 (busy kerb):** above the threshold almost the whole time, so the 9-second spacing caps it at 34 sends per 5 minutes.

**What the model said, checked against the footage frame by frame:**
- 0:12: "a white car entering from the left"
- 0:21: "a white car driving away from the camera along the curved road"
- 0:30: "a maroon car driving from left to right along the road"
- 0:39: the maroon car still moving, further back. I checked the crop: it is still driving into the back lot.
- 3:12: "two people walking left away from the white van"
- 4:03: "a person riding a bicycle from left to right along the foreground road"

**Trade-offs to say plainly:**
- Anything that changes fewer than 2 thumbnail pixels within 3 s is never sent: very small, very distant or very slow movement.
- The thresholds were tuned on two clips only.
- Every send now carries two images, so each request uses more tokens.
- A pitfall worth telling: Python's simple test server can't serve byte ranges, so the browser couldn't seek in the 24 MB clip and every measurement read the same frame. The app itself loads uploads from memory and isn't affected.

## Rate limits and the fallback provider

- **Normal path:** Groq. Vision uses `qwen/qwen3.8-27b`; the agent uses `openai/gpt-oss-120b`.
- **On a Groq rate limit:** the same request goes to OpenRouter's free models, tried in a fixed order (Gemma 4 31B, Nemotron 3.5 Super VL, Muse Ember); it first used `openrouter/free`, which picked a random model per request. Groq is then skipped for as long as Groq asks us to wait (17 minutes in one live test), so later frames don't waste time on Groq first.
- **Bug found and fixed:** the Groq SDK silently retried each rate-limited request twice, waiting up to 60 s each time, before our fallback could react. We turned SDK retries off.
- **Measured:** a frame via OpenRouter took about 20 s, versus a few seconds on Groq. The agent's answer via OpenRouter took 7–9 s.
- **The cost of "free":** OpenRouter picks a different free model for each request, and quality varies.
  - One model listed fake entries like "0 people" at confidence 0; these are dropped.
  - One wrapped its JSON in code fences; these are stripped.
  - One called a ground-level camera an "aerial view", which is why the prompt now says it is a docked, fixed camera.
- **What the user sees:** a toast the moment Groq is rate-limited, plus a label on every frame and answer saying which model produced it.

## Memory and the agent (RAG)

- Every analysed frame is embedded locally (FastEmbed `BAAI/bge-small-en-v1.5`, 384 dimensions) and stored in Qdrant with its site time, the object categories and the suspicious flag.
- **The agent** is a LangGraph loop (model → tools → model) with two tools: `search_frames` (the frame index; by meaning, category, time range or flagged-only) and `list_events` (the tracker's event log, after the vote). It must answer only from what the tools return. Under each answer, only the frames the answer mentions are linked.
- **Where the memory is (say this when asked "where is the LangGraph memory?"):**
  - **Conversation memory:** the browser sends the whole chat, up to 20 messages, with every question. Follow-ups work without server state; the follow-up eval passed.
  - **Video memory:** the agent pulls it through its tools: indexed frames from Qdrant (`search_frames`) and the tracker's event log (`list_events`). That is what keeps context across the whole video, which is the PDF's "reasoning" criterion.
  - **Why not LangGraph's `MemorySaver`:** it would keep the same chat again in server memory, it is lost on restart, and it breaks with more than one server worker.
  - One line for the video: "LangGraph runs the reasoning loop. Memory is the frame index in Qdrant plus the tracker log, and the conversation travels with each request."
- **Partial videos:** the agent is told how many frames are still missing and must say its answer covers only part of the video. The UI asks the user to wait for the whole video to be processed.
- **Qdrant Cloud was unreachable** from the development machine (connection reset while Cloudflare WARP was running). The backend falls back to a local on-disk Qdrant with the same code path.
- **Browser cache:** analysed frames are also cached in the browser, so reloading or re-uploading the same file makes no new model calls. Cached frames are re-saved to memory through a strict, schema-checked endpoint.

## Known limits to mention

- Free-tier quotas limit how much video can be analysed per day.
- Free fallback models are less accurate than the primary model.
- The vision model sees each frame with only the previous frame's analysis as context; timing and identity across frames come from the tracker.
- Night footage is harder: on the bear clip, YOLO took a mailbox for a person.

## Detector + tracker before the VLM (D21)

- **Why:** the VLM alone re-counted the same parked row differently in every frame and kept repeating its last description. A detector plus tracker gives each object an ID and exact times; the VLM now adds colour and detail, and the agent joins the two.
- **The decision (say this in the video):** to get events like "car#1 arrived, person#3 got into car#1, car#1 left", something has to keep each object's identity across frames. Two options were weighed:
  - **A. Let the VLM carry the IDs.** Send it the previous frame's objects with IDs and ask it to reuse them and emit events. No new packages, fits the existing pipeline. Rejected: the VLM only sees frames sent on motion (at least 9 s apart), so it would have to *guess* that a car now is the car from 9 s ago, and it already miscounted a parked row frame to frame. Short actions between two sent frames are invisible to it.
  - **B. Detector + tracker (chosen).** YOLO sees every 0.2 s and ByteTrack links boxes by position and motion, so identity and timing come from measurement, not a language model's guess. Cost: a new pipeline, about 3 minutes of CPU per 5-minute clip, and an AGPL licence.
  - The VLM is kept for what a detector can't say (colour, what someone is doing); the agent joins the two by time.
- **What runs:** YOLO26s reads 5 frames/s, ByteTrack keeps the IDs, and plain rules make the events: arrived, left / went out of view, got into or out of a car, loitering (a person in view ≥ 60 s who barely moves).
- **Speed (this laptop, CPU):** 195 s for G328 and 181 s for G436, each 5 minutes of video.
- **G328, checked against the footage:**
  - White car 0:12–0:25, maroon car 0:25–0:40: correct.
  - Walkers 3:00–3:25: found, but three people became five IDs.
  - Cyclist 3:55–4:09: correct.
  - A car driving off into the far lot 4:00–4:45: correct (checked the crops).
- **G436, checked against the footage:**
  - Three loitering events: people standing on the kerb or in front of the far building. Matches.
  - "person#23 got into car#19" at 3:05: a person at the door of a silver car that pulled up at 2:22 and drove off at 3:38. Matches.
- **Measured trade-offs:**
  - YOLO26n was 2.7x faster but missed the cyclist.
  - At 3 frames/s the tracker lost the start of the fast car.
  - "Got into car" first fired on people walking past a parked van. It now counts only if that car drives off within 2 minutes.
- **Limits to say plainly:**
  - Very distant people are missed.
  - Overlapping people split into extra IDs.
  - The rules were tuned on two clips.
  - The ultralytics licence is AGPL-3.0.

## One frame, end to end (show docs/pipeline-flow.html)
Recorded on G328 on 2026-12-15 with the real backend code (`docs/flow-recording.md` holds the full payloads).

Lines to show on screen:
```
POST /track      G328.mp4, 6.4 MB            -> {"status": "running", "progress": 0.0, "events": []}
POST /analyze    t=12, frame 40 KB + frame from 3 s earlier + last answer
detector @12s    16 objects, car#15 moving: true (car#1..car#14, truck#1 parked)
vision model     "car#15 is driving into the frame from the left along the parking lot road."   (OpenRouter, 27.4 s)
events           0:12 car#15 entered   0:25.8 car#18 entered   0:26 car#15 went out of view
```
Timings: frame 0:00 took 19.8 s (about 17 s waiting for the tracker model to load, 2.5 s on Groq); frame 0:12 took 44.4 s (16.5 s tracker, 27.4 s OpenRouter).
Honest limits seen in this run: the white van was detected twice (truck#1 and car#10, same box); with a 15-object list Groq's qwen gave every car the colour "unknown"; two parked cars (car#16, car#17) only passed the confidence filter after the frame had been sent.
Only one Groq model on this account takes images (qwen/qwen3.8-27b), so the fallback is OpenRouter's free models.

## Why YOLO gets the larger say (the 70/30 vote, D4)

- **The rule:** every tracker event gets score = 0.7 × YOLO's vote + 0.3 × the vision model's vote, shown at 0.75 or more. YOLO's vote is 1 for every track it kept; the vision model's is the average of its votes (its confidence when it sees the object, 0 when it rejects it), assumed to agree until it has looked. So an event shows the moment the tracker finds it, and is hidden only if the vision model rejects the object.
- **The proper reason (accuracy):** YOLO measures every 0.2 s; the vision model sees a handful of still frames. A measurement should outrank a description. The vision model keeps a veto for mistakes it can point to, and its prompt tells it to trust the detector unless it can (small, far or dark is not a mistake).
- **The speed reason:** on the free tier the vision model answers about 2 frames a minute. If every event waited for its vote, events would appear minutes late. With YOLO leading, events appear as fast as tracking runs.
- **How we got here, with numbers (good material for "what I tried"):**
  1. Both must agree, using YOLO's raw confidence (0.7 × confidence + 0.3 × vision ≥ 0.6): 27 of 29 G328 events were held back, and a real far car (car#20, YOLO confidence about 0.30) was hidden.
  2. Cutoff lowered to 0.5: car#20 still scored 0.48.
  3. Now: a kept track counts as a full YOLO vote, and car#20 shows.
- **The case that motivated the vote:** on the bear clip, YOLO tracked a mailbox as person#1. The vision model is the check on that.
- **Measured:** on G328 the vision model rejected 0 of 82 real people and cars, so the veto does not eat real detections.

## The speed logic, end to end (what takes the time, and what we did)

| Where the time goes | What we did | Result |
|---|---|---|
| Vision model on the free tier: about 2 frames a minute per Groq account (about 1,000 output tokens a minute; a frame answer uses 500–650) | Send frames only on motion (every 3 s look, at least 9 s between sends); a second Groq key from another account; wait out Groq limits under 10 s instead of falling back | G328: 10 frames sent out of 100 looks |
| The free fallback (OpenRouter): 15–80 s a frame | Fixed model order instead of a random free model; Gemini removed (no answer in 120 s) | Fallback answers reliably, just slowly |
| YOLO model loading on the first upload (about 5 s) | Load and run YOLO once when the server starts | First frame 4.4–8.8 s after upload |
| A leftover tracking job from the previous video | The newest video wins | Was 91.5 s per frame, now gone |
| Waiting for a frame's vote before showing an event | YOLO leads the vote | Events show as soon as they are tracked |
| Waiting for the tracker at all | Real-Time mode skips YOLO | Bear found and flagged in 14.4 s (fallback model) |

- **The honest line for the video:** "The slow part is the free vision model, not YOLO. Real-Time mode shows that: even with no tracker, a frame takes seconds to a minute on free models. Real real-time needs a paid or local vision model; the pipeline would not change."
- **Why one frame at a time:** each frame is sent with the previous frame's analysis as context, so it must finish first. Sending two at once caused trouble in testing and was rolled back.
