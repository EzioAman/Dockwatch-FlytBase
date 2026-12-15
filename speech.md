# Dockwatch: video script

## Introduction

Hi, I'm Aman Sinha, a recent B.Tech graduate from Sharda University, and this is my submission for the FlytBase Agentic AI Engineer assignment.

The brief: a drone sits in a dock and watches one property every day. For the property owner, the value is simple: they don't have to watch hours of footage. The agent watches for them, logs what happened, raises an alert when something needs attention, and answers questions later.

The key requirements I built for:
- Log every arrival and departure with its time, and alert on things like loitering, animals, or someone on site at night.
- Index every frame, so you can ask by time or by object, like "show all truck events".
- Keep context across the whole video, and answer follow-up questions.

I call my prototype Dockwatch.

## The tech stack

- Backend: Python with FastAPI. Pydantic checks every model reply, tracker result and stored frame.
- YOLO26s detects people, vehicles and animals, and ByteTrack gives each one an ID, like car#19.
- Qwen on Groq, a vision language model, describes selected frames and returns strict JSON.
- A LangGraph agent on GPT-OSS 120B, a text LLM, answers questions, with OpenRouter as the fallback (explained in detail later on).
- Qdrant stores every frame for search, running locally for now (explained in detail later on).
- Frontend: Next.js, React, TypeScript, Tailwind and Leaflet.

## The pipeline (my design)

- Every three seconds, the browser shrinks the frame to a tiny 64-by-36 grey thumbnail and compares it with the one from three seconds before.
- Nothing changed? The frame is skipped: no AI call at all.
- Something moved? A 640-pixel copy goes to the vision model, together with the earlier frame, so it can see what moved.
- Separately, the tracker scans the whole video five times a second, so nothing between looks goes unlogged.
- YOLO runs at 960 pixels: at 640 it found only 5 or 6 of about 16 distant people; at 960 it found 11 or 12. The trade-off is about 1.7 times the processing time.
- Each described frame goes into Qdrant, and the agent answers from Qdrant and the event log.

## The demo

Now let's see it working. I'm uploading a five-minute MEVA clip, a public security dataset.

MEVA has no drone flight logs, so I treat this camera as a docked drone. Its telemetry is simulated from the camera's real calibration, and the map says so. If a video has no telemetry, the map asks you for latitude and longitude and places the drone there.

### Video processing
- The top bar counts it live: for example, "watched 100 of 100 frames, 10 sent": only frames with motion reach the AI.
- Analysed frames are kept in the browser, so the same video loads instantly and costs no new AI calls.
- Trade-off: a fast object always gets its time from the tracker, but may miss its colour if no frame of it was sent.

### Frame descriptions and the index (left panel)
- Every analysed frame is listed with its time, a description and an object summary, for example "15 cars: 3 silver, 2 white".
- The tags, like car, person or truck, are built from what the model found. Click one to see only those frames.
- Real-Time mode, an experimental switch, skips the tracker and lets the vision model alone report events.

### Logs and alerts (centre)
- The map shows the drone's position, altitude and heading, with its view cone.
- The Events tab is the log: what was in view at the start, then every arrival and departure at its real time.
- Each event has a 70/30 vote: 70 from the tracker, 30 from the vision model, which can veto a mistake.
- Alerts, like loitering or an animal on the property, show in red with a notification, and each comes with a recommended action, for example "safely remove the animal from the driveway".

### Asking the agent (right panel)
- First, a one-sentence summary: I'll ask "Summarise this video in one sentence."
- Then a follow-up, like "What objects were in the video?", and "Which of them came and left?"
- Every time in the answer is a link to that moment in the video.
- Follow-ups work because the browser sends the last 20 messages with each question.

How the agent finds its answer, with RAG:
- Chunking: one chunk per analysed frame, with its time, description, objects and any alert.
- Embedding: a 384-number vector from BAAI's bge-small model, run locally, stored in Qdrant.
- Retrieval: filter by object, time or alerts, rank by cosine similarity, return at most 30 frames.
- Two tools, frame search and the event log, and it may answer only from what they return.

## Scale

- The whole video is never sent to the agent: each question pulls at most 30 frames plus the event log, so a longer video doesn't grow the context.
- Motion gating sends about one frame in ten to the vision model, which keeps a free quota usable.
- Five Groq keys take frames in turn, with OpenRouter as the fallback, and if every model is rate limited, simple questions are still answered straight from memory.
- Moving from local Qdrant to Qdrant Cloud is one environment variable, no code change.
- The limit today: tracking takes about three minutes of CPU per five-minute clip, and runs on one server. More cameras would need a GPU and a job queue.

## Testing

- 75 unit tests, all passing. For example: an arriving car is logged correctly, and a person on site at midnight raises an alert.
- Two evals against the real models: the chat agent got 10 of 11 questions right, and the vision check passed on both the school clip and a night-time bear clip.

## My process

[SHOW: VS Code, the terminal, and Claude Code]

- Before prompting: [say what you did first: reading the brief, choosing the dataset, sketching the pipeline].
- My first prompt: [read your first prompt here].
- Claude Code wrote most of the code. I set the rules, reviewed every change, and corrected it when it went wrong:
  - On the night clip, YOLO thought a mailbox was a person. I caught it, and that's why the vision model now has a veto.
  - My first voting rule hid 27 of 29 real events, so I flipped it and gave YOLO the bigger say.
  - An alert rule got hard-coded; I changed it so the model judges by meaning instead.
- Every decision, with why and what it costs, is in DECISIONS.md.

If I had more time, I'd try real drone footage with flight logs, and run a vision model locally for true real-time.

## Why FlytBase

This was genuinely the most fun part for me: software around drones, live video and telemetry, and getting an agent to actually reason over all of it. That's the kind of work I want to keep doing.

Thanks for watching!
