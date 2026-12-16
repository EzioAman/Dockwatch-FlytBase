# Dockwatch: a drone security analyst agent

FlytBase Agentic AI Engineer assignment · Aman Sinha · 16 Dec 2026

**Live prototype:** http://dockwatch.centralindia.cloudapp.azure.com:3000

---

## 1. What it does

Dockwatch watches security footage so a person doesn't have to. It logs who and what came and went, raises an alert when something needs attention, and answers questions about the footage, with every answer linked to the moment in the video.

- **Log and alert.** Arrivals and departures are logged with their time. Loitering, animals, people on site after hours, and anything the vision model judges risky raise an alert with a recommended action.
- **Index every analysed frame.** Frames can be searched by time, object, meaning, or flagged-only ("show all truck events").
- **Keep context across the whole video.** The agent answers from the frame index and the event log, not from the last frame it saw.

---

## 2. Approach and design

![Dockwatch pipeline](diagrams/pipeline.png)

![How the agent answers](diagrams/agent.png)

**Two models, two jobs.** A vision model alone was not reliable for counts or timing: it counted the same parked row differently in every frame. YOLO + ByteTrack gives each object an ID (car#14) and exact times, five times a second. The vision model adds what a detector can't: colour, what someone is doing, and whether it matters.

**Look every 3 s, send only on motion.** The browser shrinks each look to a 64×36 grey thumbnail and compares it with the one from 3 s earlier. A frame is sent only when something changed, at most once every 9 s, together with the earlier frame so the model can say what moved. Sampling every 10 s was tried first and missed a car that crossed between two samples. With motion gating, a quiet clip sent 10 frames out of 100 looks and still covered every car, walker and cyclist.

**The 70/30 vote.** Each tracker event scores 0.7 × YOLO's vote + 0.3 × the vision model's vote and is shown at 0.75 or more. An earlier version used YOLO's raw confidence with a cutoff of 0.5, and it hid most real events, because far objects score low (a real car at about 0.30). Now a track YOLO kept counts as a full vote and the cutoff is 0.75, so an event is hidden only if the vision model rejects the object.

**The vision model can reject a detection, with evidence.** On the night clip YOLO took a mailbox for a person. The vision model may reject an object only when it can say what is really there; small, far or dark is not a reason. Rejected objects are kept and marked "unconfirmed".

**No fixed alert list.** The vision model judges each frame by meaning and must give a reason, instead of matching a list like "fire, climbing, weapons".

**Alerts come from two places:** rules on measured tracks (loitering, an animal in view, a person on site at night) and the vision model's judgement.

---

## 3. Assumptions

- **Dataset.** Two 5-minute clips from the MEVA dataset (fixed security cameras, Muscatatuck, Indiana, 2018): G328, a quiet parking lot, and G436, a busy kerb. A night clip of a bear on a driveway is the emergency test.
- **Drone.** MEVA has no drone flight logs, so the camera is treated as a docked drone holding station.
- **Telemetry is simulated** from MEVA's camera calibration files: for G328, 39.050499, -85.528535, 5.9 m up, facing 152°. The dashboard labels it "Simulated telemetry". With no telemetry, the map asks for coordinates.
- **Rules.** Night is 22:00–05:00 site time. Loitering is at least 60 s in view while moving less than 15% of the frame.
- **Free-tier models only**, which allows about 2 vision frames a minute per Groq account.
- **Tuning.** Motion thresholds were tuned on two clips only.

---

## 4. Tool choices

| Tool | Why |
|---|---|
| **YOLO26s + ByteTrack** (CPU, 960 px, 5 frames/s) | IDs and timing. YOLO26n was 2.7× faster but missed the cyclist. At 960 px it found 11–12 of ~16 distant people versus 5–6 at 640. |
| **Qwen `qwen3.8-27b` on Groq** (vision) | Free, a frame in 4–9 s, and the only Groq model on the account that takes images. Replies are forced into a JSON schema checked by Pydantic. |
| **GPT-OSS 120B on Groq** (agent) | Free and fast for tool calling. |
| **OpenRouter free models** (fallback) | On a Groq rate limit the same request goes to Gemma 4 31B, Nemotron 3.5 Super VL, then Muse Ember. |
| **LangGraph** | A small model → tools → model loop with two tools: `search_frames` and `list_events`. Chat history (last 20 messages) travels with each request. |
| **Qdrant + FastEmbed** | Search by meaning plus filters for time, category and flagged-only. Embeddings (bge-small, 384-d) run locally. |
| **FastAPI, Next.js, Leaflet** | A typed API and a dashboard with frames, satellite map, events, video and chat. |
| **Azure VM** (D4as_v4, 4 vCPU, 16 GB) | Fixed-performance size, because long YOLO runs would use up a burstable VM's CPU credits. |

---

## 5. Testing

- **75 unit tests, all passing** (pytest). For example: a passing car is logged and a parked one is not; a person on site at night raises an after-hours alert; "got into a car" needs the car to drive off; "show all truck events" lists only trucks; the agent never reads another video's frames.
- **Emergency input:** a night clip with an animal on a driveway.
- **Missing input:** a clip with no telemetry; the map asks for coordinates.
- **Rate limits during a run:** the OpenRouter fallback takes over and the dashboard shows a toast. If every model is limited, `query.py` answers basic questions straight from the index.
- **Bad input:** oversized or malformed requests are rejected (covered by unit tests).

---

## 6. Results

**Frame description** (parking-lot clip): "a maroon car driving from left to right along the road".

**Event log** (busy kerb clip): "person got into car". A silver car pulled up, a person went to its door, and the car drove off.

**Alert with recommendation** (night clip): "Animal on property at night", with the recommendation "Guard to check driveway and safely remove animal from property".

**Agent answer** (night clip, "What happened in the video?"): "Five cars were parked at the start, a dark animal crossed the driveway, and then a person stood near a tree at the street edge", followed by three timed bullets that link to their moments.

**Limits seen:** very distant people are missed; overlapping people split into extra IDs (three walkers became five); night footage is harder; one run detected the white van twice; free fallback models vary in quality, so every reply is schema-checked and retried once.

---

## 7. AI tool usage

I used Claude Code only. I wrote the boilerplate and the schemas; Claude Code followed them and wrote its code in a way I could debug. It wrote the tests and most of the code. The idea was mine, and my part was finding the flaws, pushing for a production-ready design, and correcting a lot of its mistakes.

## 8. New tools

YOLO was new to me, and this was my first time combining a VLM with YOLO. Leaflet was also new. I already knew OpenCV and refreshed it for this project.

---

*Data: MEVA dataset (Kitware Inc., IARPA), CC BY 4.0, https://mevadata.org. YOLO26 by Ultralytics, AGPL-3.0.*
