# Notes for the 5–8 minute video

Talking points about decisions and trade-offs, with the numbers we actually measured. These are not a finished script. Every number has its source next to it.

## Data and telemetry

- **Test footage:** two clips from the MEVA dataset (Kitware Inc. and IARPA, CC BY 4.0), both from fixed security cameras at the Muscatatuck training site in Indiana. G436 shows a pickup and a U-turn; G328 is a quiet parking lot. Full provenance is in `dataset/README.md`.
- **Real telemetry:** the camera position and angles are computed from MEVA's own calibration files, not made up.
  - G436: 39.048601, -85.529009, 13.3 m up, facing 350°, tilt -8.9°, field of view 28.7°.
  - Cross-checks: the site-map PDF's camera arrows, and the view cone drawn over satellite imagery.
- **Honest limit:** MEVA has no drone flight logs for these clips. The fixed camera stands in for a docked drone; its telemetry is real but static.
- **Site time:** the time on screen is the file-name time (UTC-4, per MEVA's GPS readme) plus seconds into the video. So "14:58:27" means 3:20 into the G436 clip.

## Sampling: why a frame every 10 s, and not every 15 or 20 s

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
- **On a Groq rate limit:** the same request goes to OpenRouter's free router (`openrouter/free`). Groq is then skipped for as long as Groq asks us to wait (17 minutes in one live test), so later frames don't waste time on Groq first.
- **Bug found and fixed:** the Groq SDK silently retried each rate-limited request twice, waiting up to 60 s each time, before our fallback could react. We turned SDK retries off.
- **Measured:** a frame via OpenRouter took about 20 s, versus a few seconds on Groq. The agent's answer via OpenRouter took 7–9 s.
- **The cost of "free":** OpenRouter picks a different free model for each request, and quality varies.
  - One model listed fake entries like "0 people" at confidence 0; these are dropped.
  - One wrapped its JSON in code fences; these are stripped.
  - One called a ground-level camera an "aerial view", which is why the prompt now says it is a docked, fixed camera.
- **What the user sees:** a toast the moment Groq is rate-limited, plus a label on every frame and answer saying which model produced it.

## Memory and the agent (RAG)

- Every analysed frame is embedded locally (FastEmbed `BAAI/bge-small-en-v1.5`, 384 dimensions) and stored in Qdrant with its site time, the object categories and the suspicious flag.
- **The agent** is a LangGraph loop with one tool, `search_frames`. It can filter by meaning, category, time range or flagged-only. It must answer only from the frames it finds, and it cites their times as clickable links.
- **Partial videos:** the agent is told how many frames are still missing and must say its answer covers only part of the video. The UI asks the user to wait for the whole video to be processed.
- **Qdrant Cloud was unreachable** from the development machine (connection reset while Cloudflare WARP was running). The backend falls back to a local on-disk Qdrant with the same code path.
- **Browser cache:** analysed frames are also cached in the browser, so reloading or re-uploading the same file makes no new model calls. Cached frames are re-saved to memory through a strict, schema-checked endpoint.

## Known limits to mention

- Free-tier quotas limit how much video can be analysed per day.
- Free fallback models are less accurate than the primary model.
- Each frame is described on its own, with only the previous frame's description as context. Events like "arrived" and "left" are not yet derived from consecutive frames.
