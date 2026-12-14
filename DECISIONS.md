# DECISIONS.md: Drone Security Analyst Agent

Deadline: **Wed 16 Dec 2026, 11:00 IST**. Graders open the deployed link, read the report and watch the video. They do not read the code.
Mark each choice with `[x]`. Anything marked ⚠ is unverified and must be checked before you lock it.

---

## 0. Versions checked on 2026-12-14

| Tool | On your machine | Latest | Note |
|---|---|---|---|
| Python | 3.15.0 | — | **onnxruntime 1.32 has no 3.15 wheel** (wheels stop at 3.14). torch 2.15, pyarrow 26 and fastapi support 3.15. |
| uv | 0.13.9 | — | Already installed. |
| Node | 26.13.1 | LTS 26.15.0 | OK. |
| pnpm | **not installed** | 12.29.0 | Install with `npm i -g pnpm`. ⚠ Not checked whether corepack still ships with Node 26. |
| npm | 11.20.0 | — | Works if you skip pnpm. |
| ffmpeg | **not installed** | — | Only needed if you cut frames with ffmpeg; OpenCV can do it instead. |
| Docker | **not installed** | — | Only needed if the host requires it. |
| GPU | RTX 3050 Laptop, 4 GB | — | Enough for small YOLO models locally. Free hosts usually have no GPU (⚠ check the chosen host). |

| Package | Latest | Requires Python |
|---|---|---|
| fastapi | 0.168.0 | ≥3.11 |
| uvicorn | 0.56.0 | ≥3.11 |
| pydantic | 2.14.4 | ≥3.10 |
| ultralytics | 8.4.238 | ≥3.8 |
| torch | 2.15.0 | wheels 3.11–3.15 |
| opencv-python-headless | 5.1.0.95 | abi3 |
| lancedb | 0.42.1 | ≥3.11 |
| chromadb | 1.5.9 | ≥3.9 |
| anthropic / openai / google-genai | 2.20.0 / 3.68.0 / 3.9.0 | ≥3.10 / ≥3.10 / ≥3.11 |
| pytest | 9.2.0 | ≥3.10 |
| vite / react / next | 8.4.3 / 19.3.1 / 16.5.1 | — |
| tailwindcss / typescript | 4.3.5 / 7.0.2 | — |

**Recommended Python: 3.14** (`uv python pin 3.14`). It is the newest version every package above ships wheels for. Use 3.15 only if you choose no onnxruntime.

---

## 1. Problems we will hit, and their fixes

| # | Problem | Fix |
|---|---|---|
| P1 | Two days, and the report and video carry as much weight as the build. | Freeze scope early. Leave about 40% of the time for the report and video. |
| P2 | It must be a **deployed** link, but vision models need a GPU and free hosts have none. | Run detection offline on your laptop and ship the results (JSON/DB) with the app. Make only the LLM calls live. See D2. |
| P3 | The PDF asks for *simulated* frames ("Frame 1: blue truck at gate"), yet grading checks that frames are "described meaningfully". | Pick text-only, a real video, or both (D1). |
| P4 | Loitering, entered-twice and midnight rules need **context over time**, not single frames. | Keep track state (object id, first and last seen, zone, count) and run the rules over that state, not per frame. |
| P5 | Recognising "a blue Ford F150" means colour and make. YOLO only says "truck". | Have a VLM caption the frame, or define the make and colour in the simulated text. See D3. |
| P6 | "Midnight" needs timestamps, and real clips are usually daytime. | Telemetry is simulated anyway, so assign each frame a timestamp from the telemetry stream. State this in the report. |
| P7 | Frame index queryable "by time or by object". | Use a SQL table (`frame_id, ts, location, objects, description`). Add vector search only if D5 says so. |
| P8 | Follow-up questions ("what objects were in the video?") | An LLM over the index: tool calls to the query functions, or stuffing a small index into the prompt. See D6. |
| P9 | Must use AI to generate at least one component, and the report must say so specifically. | Keep a running `AI_LOG.md` with each prompt, what came out, and what you changed. Record the screen for the 20% process part of the video. |
| P10 | LLM API key in a public deployment | Keep the key server-side, rate-limit or cap the Q&A, and set a spend limit with the provider. |
| P11 | Licence of the drone footage | Use clips whose licence page you checked (see §3) and credit them in the report. |
| P12 | The link must stay up while they review, and free tiers may sleep or cold-start. | ⚠ Check the host's sleep policy. Make the first page load fast; precomputed data helps. |
| P13 | Tests: "truck logged correctly", "alert raised at midnight" | pytest on the rules engine and the index, using simulated frames. These need no model, so they run fast. |

---

## 2. Stack choices (with tradeoffs)

### Backend: Python 3.14 + uv (recommended)
- **uv**: already installed, fast, lockfile (`uv.lock`). Alternative: pip + venv, which has no lockfile. Recommend uv.
- **FastAPI**: serves the JSON API and the Q&A endpoint. Alternative: **Streamlit**, a single Python app with the UI included and no separate frontend, which is the fastest to build but harder to make look good. Alternative: Gradio, similar.
- **Storage: SQLite (standard library)** for the frame index and events. Covers time and object queries with plain SQL. Add LanceDB or Chroma only for semantic search ("show anything suspicious near the gate").
- **Vision (if a real video is used):** Ultralytics YOLO for detection and tracking (`model.track`), plus a VLM for captions. ⚠ Ultralytics is AGPL-3.0, which is fine for a non-commercial assignment prototype but worth one line in the report.
- **Tests: pytest.**

### Frontend (only if Streamlit is not chosen): Vite + React + TS + Tailwind, via pnpm
- **Vite + React**: a static build that deploys anywhere. Recommended over **Next.js**, which needs a Node host or SSR you don't need.
- **pnpm vs npm**: pnpm is faster and stricter, but you must install it first. npm is already there. Small difference for one app.
- **Tailwind 4**: fast styling. Alternative: shadcn/ui on top for ready-made components.
- ⚠ TypeScript 7 is new. Check that Vite 8's template works with it before locking. If not, pin TS 5.x.

### LLM / VLM provider: your decision (D4)
Claude, OpenAI or Gemini all do captions, summaries and Q&A. I have not compared current prices or free tiers, so ⚠ check them yourself.

### Hosting: your decision (D7)
I have **not verified** current free tiers. Candidates to check: Hugging Face Spaces (supports Streamlit/Gradio/Docker), Render, Railway, Fly.io, Vercel/Netlify (frontend only) + a separate backend.

---

## 3. References

**Drone footage**
- VisDrone, real drone video of people and vehicles. The HF mirror says CC BY-NC-SA 3.0, while a Roboflow mirror says CC BY 4.0, so ⚠ confirm on the official repo: https://github.com/VisDrone/VisDrone-Dataset
- Free stock clips, each with its own licence (not CC0) ⚠ check each clip: Coverr https://coverr.co/stock-video-footage/outdoor-parking-lot · Mixkit https://mixkit.co/free-stock-video/aerial/ · Pixabay videos.
- Not found or checked: Okutama-Action, Pexels drone clips.

**Chosen test footage: MEVA dataset (decided 2026-12-14)**
- What it is: real fixed security-camera video of a site with people and vehicles. The collection is "Multiview Extended Video with Activities" (MEVA) by Kitware Inc. and IARPA, filmed at the Muscatatuck Urban Training Complex (MUTC) in Butlerville, Indiana, in March 2018.
- Licence: **CC BY 4.0**. Credit "MEVA dataset, Kitware Inc. and IARPA, CC BY 4.0" in the report and the video.
  - Licence file: https://mevadata.org/resources/MEVA-data-license.txt (linked from the AWS listing; not opened directly)
  - The licence is stated in the paper: https://arxiv.org/abs/2012.00914
  - NIST hosts the licence text: https://actev.nist.gov/uassets/15
- Dataset page: https://registry.opendata.aws/mevadata/. The public bucket `s3://mevadata-public-01/` needs no AWS account.
- **Raw clips used** (5 min each, 1920x1080 at 30 fps, `.avi`):
  - Pickup clip: https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-15/15/2018-03-15.14-55-07.15-00-07.hospital.G436.r13.avi. People wait at the kerb, a grey car pulls up at about 3:20, and other cars arrive and leave. MEVA's own labelled examples cut from this recording are "vehicle picks up person" and "vehicle U-turn".
  - Parking clip: https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/12/2018-03-07.11-55-01.12-00-01.school.G328.r13.avi. Seven parked cars that never move, one cyclist and two pedestrians. Use it as a quiet "nothing happened" check.
- **Conversion:** both clips were converted to browser-playable MP4 using the ffmpeg bundled in `imageio-ffmpeg`: `-vf scale=960:-2 -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p -an -movflags +faststart`. They are stored in `dataset/videos/`, which git ignores; full provenance, checksums and a script that recomputes the camera numbers are in `dataset/README.md`. The files keep their MEVA names, because the app reads the start time and camera from the file name.
- **Do not use** MEVA's `examples/videos/*.mp4`. They have the activity labels drawn onto the video, so the model would just read the answer.
- **Site map PDF:** https://mevadata-public-01.s3.amazonaws.com/phase2-known-facility-site-map.pdf. It shows camera locations (approximate) and the areas each camera covers: G436 is "PTZ / stationary" and covers roads 1-3; G328 is "fixed" and covers parking 2 and 3 and the carport.
- **Camera calibration (real telemetry):** https://gitlab.kitware.com/meva/meva-data-repo/-/tree/master/metadata/camera-models/krtd
  - These are KRTD files (intrinsics K, rotation R, translation T, distortion D) in east-north-up metres. The origin is lat 39.04977294, lon -85.52924953, 205 m above the WGS84 ellipsoid (from the krtd README, which matches `s3://mevadata-public-01/mutc-3d-model/README.txt`).
  - The clip-to-calibration mapping comes from `metadata/meva-clip-camera-and-time-table.txt`:
    - G436 clip uses `2018-03-05.18-10-00.18-15-00.hospital.G436.krtd`
    - G328 clip uses `2018-03-05.13-25-01.13-30-01.school.G328.krtd`
  - Copies are in `backend/src/backend/cameras/`.
  - Computed by `backend/src/backend/telemetry.py`:
    - G436: 39.048601, -85.529009, 13.3 m up, facing 350°, tilt -8.9°, field of view 28.7°
    - G328: 39.050499, -85.528535, 5.9 m up, facing 152°, field of view 67.5°
  - Both match the camera arrows in the site-map PDF.
- **Time:** file-name times are MUTC local time, **UTC-4** (stated in `metadata/gps/README.md`; GPX logs are in UTC). Site clock = start time in the file name + video seconds.
- **What MEVA does not give us:** drone telemetry for these clips. The cameras are fixed, so their telemetry is real but static, and the fixed camera stands in for a docked drone hovering in place. MEVA also has drone video (`uav-drop-01`, 45 clips, 27.8 GB, two DJI Inspire-1 v2 drones), but its readme mentions no GPS or flight log. It is not downloaded.
- Not used yet: GPS logs carried by the actors (`metadata/gps/`, one fix every 10 s), which track people, not cameras.

**FlytBase UI (no official design files found; only docs and marketing pages)**
- Multi-View Dashboard, three panels (fleet status left, live video bottom, 3D map right): https://docs.flytbase.com/in-flight-modules/how-to-manage-your-flight-operations/multi-view-dashboard
- Cockpit 3.0, single drone, with Split/Video/Map modes and dock status: https://docs.flytbase.com/in-flight-modules/how-to-manage-your-flight-operations/cockpit-3-0
- Platform page with screenshots: https://www.flytbase.com/platform
- **Ask:** if you have FlytBase screenshots or a design reference, send them. Otherwise I'd use the 3-panel layout described above as the reference.

**Chosen UI reference (user, 2026-12-14):** a dark, 4-column command view: incident/flight list → map → media playback + gallery → report/alerts panel. The drone labels read "SkydioX10", so it looks like Skydio's DFR Command, but that isn't confirmed. Use it as inspiration only, **not a 1:1 copy**. Build it in the frontend phase.

**Other drone-to-interface dashboards for inspiration**
- DJI FlightHub 2: https://enterprise.dji.com/en/flighthub-2
- Skydio Remote Ops: https://www.skydio.com/software/remote-ops

---

## 4a. Answers so far (2026-12-14)
- **D1:** a two-way video feed (the user's own idea; details to come).
- **D2: Hybrid.** A precomputed demo video plus a capped live upload path (server key; BYOK optional).
- **D4: Groq `qwen/qwen3.8-27b` as primary, OpenRouter as fallback.** Checked in Groq's docs on 2026-12-14:
  - **Preview** model ("evaluation purposes only"); no deprecation date listed.
  - Free-plan row reads 10 RPM, **100 RPD**, 8K TPM, 200K TPD. ⚠ The tab label wasn't confirmed; check it in the console.
  - **Max 3 images per request**; each image = 2,048 input tokens; 20 MB limit for image URLs.
  - Strict JSON schema is supported (`strict: true`; the docs contradict themselves once, so test a call). **Structured Outputs can't be combined with tool use or streaming**, so the VLM extraction call (strict schema) and the LangGraph agent (tools) must be separate calls.
  - Effect: 100 RPD × 3 frames ≈ 300 frames/day. The live upload path needs a keyframe cap, and OpenRouter takes over on HTTP 429.
- **D6: LangGraph** (the user already knows it).
- **D5: SQLite + vector search.** Which vector store is still open (see D5b).
- **D8: FastAPI + Vite/React/Tailwind.**
- **D11: all four rules** (after hours, loitering, repeat vehicle, drone safety), **plus custom rules**. ⚠ Confirm whether "custom" means user-defined rules in the UI or just configurable thresholds.
- **D7 question: can a VLM answer "show me all events with a blue truck" with history?** Not by itself. A VLM is stateless: it sees only what is sent in one call (Groq: at most 3 images). History lives in the **index**. The LangGraph agent fetches the matching events (SQL `object='truck' AND color='blue'`, or vector search on "blue truck") and the LLM writes the answer from them. So the index is required no matter which host is used.
- **D5b: Qdrant Cloud** (cloud.qdrant.io; managed, runs on AWS). The free tier per Qdrant's docs: 1 node, 1 GB RAM, 0.5 vCPU, 4 GB disk, no card required. ⚠ **Free clusters are suspended after 1 week of inactivity and deleted after 4.** The review may take longer than a week, so you need a keep-alive ping or a paid cluster.
  - Qdrant is **only the vector DB**, not the backend host. FastAPI + LangGraph still need a host (D7b).
  - **Images as proof:** don't store image bytes in Qdrant. Keep each frame in file/object storage and put its URL in the Qdrant payload (`frame_id, ts, objects, image_url`), so every answer can show the frames it relied on.
- **D9: pnpm**, which the user says is installed. ⚠ It wasn't found on PATH in Git Bash or PowerShell on 2026-12-14; check `pnpm --version` in your own terminal.
- **D10: Python 3.14.**
- **D7b: Hugging Face Spaces (Docker)** for the backend, with Vercel serving the frontend. ⚠ **Conflict found:** HF's docs list CPU Basic (2 vCPU, 16 GB) as free, sleeping after 48 h of inactivity. But the Hub overview says compute Spaces (Gradio/Docker) **require a paid plan**, and 2026 forum threads report quota errors on free Docker Spaces. Check by creating an empty Docker Space before building anything. Fallback: Render free (sleeps after 15 min, ~1 min to wake).
- **D11: both.** The 4 rules have thresholds editable in the UI, and users can also write rules in plain English, which the LLM turns into a typed (Pydantic) rule that runs deterministically, so the tests stay reliable.
- **D12: all three:** dashboard, one-sentence video summary, follow-up questions.
- **D13: no image store.** Proof = video + timestamp. The demo video is a static file on Vercel; an uploaded video stays in the browser, frames are cut client-side and only those frames go to the backend. Uploaded results last for that session only.
- **D14: Qdrant only.** Payload filters cover time and object queries, so there's no SQLite.

---

## 5. Review (2026-12-14)

**Locked stack**
Python 3.14 + uv · FastAPI · LangGraph · Groq `qwen3.8-27b` (VLM, strict Pydantic schema), with OpenRouter as fallback · Qdrant Cloud free (vectors + payload index) · React + Vite + Tailwind via pnpm on Vercel · backend on HF Spaces (⚠) · pytest.

**Problems the choices create, and the fixes**
| # | Risk | Fix |
|---|---|---|
| R1 | HF free Docker Spaces may need PRO (see D7b). | Test-create a Space first; fall back to Render. |
| R2 | Qdrant free cluster suspends after 1 week idle; review may take longer. | A daily GitHub Actions cron that runs one Qdrant query (the backend sleeps, so it can't ping). ⚠ Not confirmed that a read counts as activity. |
| R3 | Groq model is Preview, 100 req/day, 3 images per call. | Precomputed demo; cap uploads (e.g. ≤ N keyframes); fall back to OpenRouter on 429. |
| R4 | Strict Structured Outputs can't be combined with tool use on Groq. | Two LangGraph nodes: an *extract* node (VLM + strict schema) and an *agent* node (tools, no strict schema). |
| R5 | **No YOLO means no object IDs across frames**, yet loitering and repeat-vehicle need "same person/vehicle". | Feed the previous frames' tracked-object list into each VLM call and have it return `track_id` in the schema; match on attributes (type + colour + zone) within a time window. Say in the report that this is approximate. |
| R6 | **Embeddings not chosen yet**; Qdrant needs vectors. | See D15. |
| R7 | Five services (Vercel, HF, Qdrant, Groq, OpenRouter) to set up in 2 days. | See D16: FastAPI could serve the React build itself, which removes Vercel and CORS. |
| R8 | pnpm isn't on PATH in this session. | Run `pnpm --version` in your terminal; if it fails, `npm i -g pnpm`. |
| R9 | D1 "two-way video feed" isn't explained yet. | Waiting on your explanation; it may change R5 and D2. |

**D1 idea (user, 2026-12-14): two-way flow**
Upload video in the dashboard → frames go to the VLM → it returns statements with a confidence and a timestamp → these are stored in Qdrant → suspicious activity (rules) or a semantic search match → the LangGraph agent replies with timestamps plus the image or clip from frame x to frame y.

Gaps in the idea that need handling:
- **Confidence is self-reported by the VLM**, so it isn't calibrated. Use it for ranking, not as a probability, and say so in the report.
- **x → y clips** need consecutive matching frames merged into one event (`start_ts, end_ts`). This is a small merge step after extraction.
- **Same person or vehicle across frames:** see R5. Pass the last few frames' statements into the next VLM call.
- **Sampling rate:** 100 req/day × 3 images. Pick an FPS (e.g. 1 frame every 1–2 s) and a maximum upload length.

**Bare minimum: each part of the PDF's problem statement mapped to a component**
| PDF phrase | Component |
|---|---|
| "takes in telemetry (position, altitude)" | A simulated telemetry stream: `ts, lat/lon or zone, altitude` (plus battery for the safety rule) |
| "and its video feed" | Frames sampled from the video at a fixed rate |
| "makes sense of both as they arrive" | One loop in time order: frame + nearest telemetry (by `ts`) → process → next. Streaming, not a batch at the end. |
| "recognise objects and activity" | VLM call → strict Pydantic `FrameAnalysis` (objects: type, colour, make; activity; zone; confidence) |
| "entered twice today" | An object memory: match new sightings to earlier ones by attributes and count entries per day |
| "keep them for later reference" | An index of events with timestamps, queryable by time or object (Qdrant payload) |
| "raise alerts straight away" | Rules checked **inside the loop on every frame**, not afterwards. After hours plus loitering (same object in the same zone for more than N s). |

Not in the bare minimum (extras or later): semantic search, LangGraph Q&A, plain-English rules, the dashboard, the summary, user uploads, YOLO.
Still required by the PDF regardless: tests, a short spec, an architecture diagram, a deployed link, the report and the video.

**D8 changed (user, 2026-12-14):** the frontend is **Next.js** (create-next-app 16.5.1), via pnpm.
**LangGraph:** only for the Q&A / search agent. Ingestion (frame → VLM → match → rules → store) is plain Python functions.
**Folders:** `frontend/` (Next.js), `backend/` (uv package: `src/backend/`, `tests/`), `data/` (demo video + simulated telemetry), DECISIONS.md at the root.

**Dashboard prototype (2026-12-14, scratchpad only, not in `frontend/` yet)**
- Layout follows the user's reference: alerts/events/frames list on the left · **satellite map in the centre** · video at top right with **captured clips** below it · analyst panel on the far right.
- **Map:** Leaflet 1.9.4 + Esri World Imagery tiles, no key. ⚠ Esri's terms for free use in Leaflet are unclear (one old forum answer says it needs an ArcGIS account), so check before deploying. The centre is Pune (18.5528, 73.8266) for now.
- ~~**Demo clip:** Freeport Surfside Jetty County Park drone footage, Wikimedia Commons, CC BY 3.0~~. Removed with the mock data on 2026-12-14; replaced by MEVA footage (see §3, Chosen test footage).
- The clip thumbnails are real frames captured in the browser from the video at each event's timestamp.

**D7b:** postponed by the user. The backend host will be chosen later.

**D17. YOLO** (decided 2026-12-14: A for now; YOLO later if time allows)
- [x] A. VLM only (fewest moving parts; identity is approximate)
- [ ] B. YOLO as a pre-filter + tracker, VLM for descriptions (stable IDs, fewer VLM calls; more setup, AGPL)

**D15. Embeddings for Qdrant** (decided 2026-12-14: A, fastembed 0.9.1 + BAAI/bge-small-en-v1.5, 384-d)
- [x] A. Embed the VLM's text captions with a small local model in the backend (fastembed; needs onnxruntime, so Python 3.14). No API.
- [ ] B. A hosted embedding API (provider and free tier to check).
- [ ] C. Qdrant Cloud's built-in inference (⚠ not verified that it exists on the free tier).

**D18. Q&A agent model** (decided 2026-12-14): `MODEL_NAME` (openai/gpt-oss-120b on Groq), tool calls via the plain groq SDK inside a LangGraph loop. It reads stored VLM records, not images.

**D19. Cross-frame context** (decided 2026-12-14): each /analyze call gets the previous frame's description.

**D20. Rate-limit fallback** (decided 2026-12-14): every model call (vision and agent) goes to Groq first. Only when Groq returns 429 does the same request go to OpenRouter `OPENROUTER_MODEL_NAME` (`openrouter/free`, which routes each request to some free model; the model that actually answered is returned and shown). Other Groq errors do not fall back. The agent answers from whatever frames are already in memory; when the video is not fully analysed, it is told how many frames are missing and must say its answer covers only part of the video. Tradeoff: free fallback models vary per request, and one listed placeholder "0 people" entries at confidence 0, which are now dropped.

**D16. Frontend hosting** (open)
- [ ] A. Keep Vercel (frontend) + HF (backend)
- [ ] B. Serve the React build from FastAPI on HF: one deploy, no CORS
- **D3:** a VLM returns output in a strict Pydantic schema (validate, and retry on failure).
- **D4:** open. The user has Claude **Pro**, which is a chat subscription and doesn't include API credits, so that rules out pay-per-token Claude. Look for free options and OpenRouter (findings below).

### D2 tradeoffs
| Option | Good | Bad |
|---|---|---|
| Precomputed only | Free, instant, never fails during review | A grader can't upload their own video |
| Live VLM with a server key | Uploads work for anyone | Free caps are small. OpenRouter is ~50 req/day without credits (⚠ sources disagree). One video's keyframes can use that up. |
| BYOK (the user brings their own key) | No cost to you | Graders likely won't have a key, so it can't be the **only** path |
| Hybrid: precomputed demo + capped live upload (server key; BYOK optional) | The demo always works, and uploads still work | More code: an upload path and limits (length, keyframe count) |

### D4 findings (⚠ all third-party; check the providers' own pages before locking)
- **OpenRouter:** one OpenAI-compatible API for many models, so you can switch models by changing the model ID and BYOK is easy. The free `:free` models (e.g. Gemma 4, Qwen 3.8, Nemotron VL) **rotate**. Limits: 20 req/min and 50/day, rising to 1,000/day after a one-time $10 credit purchase. Whether strict JSON schema works depends on the model.
- **Gemini API free tier:** sources conflict on free image and video input. Google publishes no fixed free-tier figures.
- **Groq:** lists vision models, but I couldn't confirm free-tier access or strict-schema support for them.

## 4. Decisions (mark one per question)

**D1. Video input**
- [ ] A. Text-only simulated frames + telemetry (exactly what the PDF asks; fastest)
- [ ] B. Real drone clip → frames → YOLO/VLM descriptions, with telemetry simulated (stronger for the 25% correctness and 30% innovation criteria; costs more time)
- [ ] C. Both: simulated text drives the tests, a real clip drives the demo (recommended)

**D2. Where vision runs**
- [ ] A. Offline on your laptop (RTX 3050); deploy precomputed results, with only Q&A live (recommended, cheap and reliable)
- [ ] B. Live in the deployed app via a VLM API on uploaded or chosen frames
- [ ] C. Live YOLO on the host (needs a CPU-heavy or GPU host ⚠)

**D3. Frame description method**
- [ ] A. YOLO labels + rule-based sentences
- [ ] B. VLM caption per frame (gets colour and make, e.g. "blue pickup")
- [ ] C. YOLO for tracking + VLM caption on keyframes only (recommended if D1 is B or C)

**D4. LLM/VLM provider**
- [ ] A. Claude (Anthropic)
- [ ] B. OpenAI
- [ ] C. Gemini (Google)
- [ ] D. A local or open model only (no API key, weaker quality)

**D5. Index / search**
- [ ] A. SQLite only: time and object queries (recommended minimum)
- [ ] B. SQLite + vector search (LanceDB or Chroma) for natural-language search

**D6. Agent / Q&A design**
- [ ] A. Plain SDK tool calling: the LLM calls `query_by_time`, `query_by_object` and `list_alerts` (recommended, small and explainable)
- [ ] B. LangChain / LangGraph (more to learn, more to explain)
- [ ] C. Whole index pasted into the prompt (simplest; breaks at scale, so say so in the report)

**D7. Hosting**
- [ ] A. Hugging Face Spaces
- [ ] B. Render / Railway / Fly.io
- [ ] C. Vercel or Netlify (frontend) + a separate backend host
- [ ] D. Other: ______

**D8. UI**
- [ ] A. Streamlit, all Python (fastest)
- [ ] B. FastAPI + Vite/React/Tailwind, based on the FlytBase 3-panel layout (best looking, two codebases)
- [ ] C. Gradio

**D9. JS package manager (only if D8 = B)**
- [ ] A. pnpm (install it first)
- [ ] B. npm (already installed)

**D10. Python version**
- [ ] A. 3.14 (recommended; every checked package has wheels)
- [ ] B. 3.15 (the one installed; no onnxruntime)

**D11. Alert rules to ship (choose 2–4)**
- [ ] Person in a zone after hours (e.g. 00:00–05:00)
- [ ] Loitering: same person in the same zone for longer than N seconds
- [ ] Repeat vehicle: the same vehicle entering more than N times a day
- [ ] Unknown vehicle at a restricted zone
- [ ] Safety: drone telemetry (low battery or altitude out of range)

**D12. Brownie points to attempt**
- [ ] Dashboard
- [ ] One-sentence video summary
- [ ] Follow-up questions
