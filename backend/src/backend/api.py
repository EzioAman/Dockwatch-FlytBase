"""HTTP API: frames in (analysed by the VLM, stored in memory), questions in (answered by the agent)."""

import base64
import collections
import json
import tempfile
import threading
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import cv2
import numpy as np
from dotenv import find_dotenv, load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Path, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic.json_schema import SkipJsonSchema
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from langgraph.errors import GraphRecursionError

from backend.schemas import Category, TrackJob
from backend import agent, llm, memory, query, telemetry, tracking

load_dotenv(find_dotenv(usecwd=True))

MAX_IMAGE_BYTES = 4_000_000  # base64 limits beyond URL images are undocumented by Groq; stay well under 20 MB
DATA_URL_PREFIX = "data:image/jpeg;base64,"


# Groq strict mode: every field required, additionalProperties false (extra="forbid"), optional = null union.
def _require_all(schema: dict) -> None:
    schema["required"] = list(schema["properties"])  # Groq strict mode: every field required, even defaulted ones


class DetectedObject(BaseModel):
    # box defaults to null so analyses cached in browsers before it existed still validate
    model_config = ConfigDict(extra="forbid", json_schema_extra=_require_all)
    # Groq emits keys alphabetically; "category" sorts before "description", so the model picks the class
    # before describing. Named "label", it described a house first and was then forced to call it "person".
    # the detector's own format: asked for as corners (Qwen's grounding format), the model still copied this one
    box: list[float] | None = Field(None, description="Only for something not in the detector list (an animal, fire, smoke, "
                                    "an object of concern): [centre x, centre y, width, height] as fractions of the "
                                    "image, like the detector's boxes. null for detector objects")
    category: Category
    count: int = Field(ge=1, description="How many identical objects this entry covers")
    color: str | None = Field(description="Main colour if clearly visible, else null")
    description: str = Field(description="Short phrase: what it is and where it is in the frame")
    name: str = Field(max_length=40, description="Short name kept across frames, e.g. 'white SUV'. If this is an "
                      "object from an earlier frame, copy that object's name exactly; otherwise give a new one")
    confidence: float = Field(ge=0, le=1, description="Your own estimate that the category is correct")
    # set by from_detector, never by the model (not in its schema): the vision model's vote on a detector entry,
    # its confidence when it sees the entry, 0 when it rejects it
    vote: SkipJsonSchema[float | None] = Field(None, ge=0, le=1, allow_inf_nan=False)
    # defaults to true so analyses cached before it existed still validate
    seen: bool = Field(True, description="For a detector entry: false when you cannot see it in the image or it is "
                       "clearly not its category (e.g. a 'person' that is an animal); true otherwise")


class FrameEvent(BaseModel):
    """An event the vision model reports itself, when there is no tracker (Real-Time mode). Same kinds as the
    tracker's events, so the dashboard and the agent treat both alike."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["arrived", "left", "got_in", "got_out", "loitering", "animal"]
    subject: str = Field(max_length=40, description="The object's name, exactly as in objects")
    text: str = Field(max_length=120, description="One short sentence, e.g. 'the white SUV entered from the left'")


class FrameAnalysis(BaseModel):
    # events defaults to [] so analyses cached before it existed still validate; the model must still give it
    model_config = ConfigDict(extra="forbid", json_schema_extra=_require_all)
    description: str = Field(description="At most 3 sentences (4 if needed): what is new or happening now (the whole scene only for the first frame)")
    objects: list[DetectedObject]
    suspicious: bool
    reason: str | None = Field(description="Why it is suspicious, else null")
    # defaults to null so analyses cached before it existed still validate; the model must still give it
    recommendation: str | None = Field(None, max_length=160, description="When suspicious: one action for the guard "
                                       "or property owner, else null")
    events: list[FrameEvent] = Field(default_factory=list, description="Only without a detector list: what happened "
                                     "since the earlier frame or image; [] otherwise or when nothing happened")


VIDEO_ID = r"^[A-Za-z0-9-]{8,64}$"


class HistoryFrame(BaseModel):
    """An earlier frame's analysis, in the same strict schema the model answers in."""
    model_config = ConfigDict(extra="forbid")
    t: float = Field(ge=0, le=86400, allow_inf_nan=False)
    analysis: FrameAnalysis


HISTORY_FRAMES = 1  # earlier analyses sent with each frame; more overran Groq's free input tokens per minute


class FrameIn(BaseModel):
    video_id: str = Field(pattern=VIDEO_ID, description="Random id the browser gives each uploaded video")
    t: float = Field(ge=0, le=86400, allow_inf_nan=False, description="Seconds into the video")
    image: str = Field(description="JPEG as a data URL")
    history: list[HistoryFrame] = Field(default_factory=list, max_length=HISTORY_FRAMES,
                                        description="Analyses of the last sampled frames, oldest first")
    clock: datetime | None = Field(None, description="Site time of this frame, when the clip's start time is known")
    camera_id: str | None = Field(None, pattern=telemetry.CAMERA_ID)
    # sent when the browser saw motion: the sampled frame just before this one, so the model can tell what moved
    before_image: str | None = Field(None, description="JPEG data URL of the frame a few seconds earlier")
    before_gap: float | None = Field(None, gt=0, le=60, description="Seconds between before_image and image")
    realtime: bool = Field(False, description="Real-time mode (experimental): skip YOLO, the vision model alone")


class CachedFrameIn(BaseModel):
    """A frame the browser already analysed earlier (its local cache), re-saved to memory without a model call."""
    video_id: str = Field(pattern=VIDEO_ID)
    t: float = Field(ge=0, le=86400, allow_inf_nan=False)
    analysis: FrameAnalysis
    clock: datetime | None = None
    camera_id: str | None = Field(None, pattern=telemetry.CAMERA_ID)


class FrameOut(BaseModel):
    t: float
    analysis: FrameAnalysis
    stored: bool  # false when the frame was analysed but could not be saved to memory
    model: str  # provider/model that produced the analysis (OpenRouter is the rate-limit fallback)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class Coverage(BaseModel):
    """How much of the video has been analysed, so the agent can say what it has not seen yet."""
    analysed: int = Field(ge=0)
    total: int = Field(ge=0)
    missing: list[float] = Field(default_factory=list, max_length=60)  # seconds of frames not analysed (failed or pending)


class ChatIn(BaseModel):
    video_id: str = Field(pattern=VIDEO_ID)
    messages: list[ChatMessage] = Field(min_length=1, max_length=20)
    coverage: Coverage | None = None


ChatOut = agent.AgentAnswer  # the agent's answer, or the no-LLM fallback's in the same shape


# The vision model's instructions. Plain text with line breaks; the JSON schema of FrameAnalysis is sent alongside.
SYSTEM = """\
You analyse frames from a docked security drone's camera watching one property.
Describe only what is visible in this frame; do not guess what happened before or after.

THE OBJECT DETECTOR
You may get the object detector's list of people, vehicles and animals as JSON:
- name: its tracker ID (category first, e.g. car#14). IDs stay the same for the whole video.
- box: centre x, centre y, width, height as fractions of the image (0, 0 is top left).
- moving: true, false, or null when unknown (then compare with the earlier image yourself).
The detector measured these objects, so trust it: treat every entry as real and describe it.
- Give exactly one object per entry, with its name, its category and count 1.
- Add the colour and what it is or is doing in at most 6 words (e.g. "parked in front row").
- Do not add people or vehicles it does not list. Use the names in description (e.g. "car#14 is driving away").
- seen: true by default. Set seen false only when you can point to the detector's mistake: nothing is at its box,
  or the box clearly holds a different kind of thing (a sign, a post, a shadow). Then say in its description what
  it really is, and list that thing as its own object. Small, far, dark or partly hidden is not a mistake.
Without a detector list, list the people and vehicles you can see; group similar objects in the same area into one
entry with a count (e.g. 12 people on the beach is one entry, count 12).

OBJECTS
- Every object has a name. When an object is one from an earlier frame, copy its name exactly and use it in
  description (e.g. "the white SUV from before is now driving away", not "a white car").
- objects always lists everything visible now, changed or not. List only objects in the current (last) image.
- Give a colour only when it is clearly visible. Never name a vehicle make or model unless a badge or a very
  distinctive shape makes it certain.

DESCRIPTION
- At most 3 sentences (4 only if more happened than 3 can hold). Never report anything not visible now.
- Without earlier frames, describe the whole scene.
- With earlier frames (their analyses come as JSON in your answer's schema, oldest first, t in seconds), do not
  restate the unchanged background: say only what is new or happening now, e.g. "a person walks from the van
  towards the building". If nothing changed, description is "No change."
- You may also get an image from a few seconds before the current one, because motion was detected. Use it only
  to say what moved and where (e.g. "a maroon car is driving from left to right along the road"), or that
  something arrived or left.

ALERTS
Set suspicious true only when what you see, taken together, would need a security guard's attention at this
property. Judge by what it means: a hazard (fire, smoke), an intrusion, a person loitering, an animal loose on
the property that could be a danger or be in danger, or people, vehicles and animals interacting in a way that is
not routine. Routine comings and goings are not suspicious. reason says why in under 12 words, and is null when suspicious is false.
recommendation, when suspicious is true, is one concrete action for the guard or property owner, under 20 words,
following from what you see (e.g. who to send where, what to check, whether to call for help); null otherwise.
Give the thing that made it suspicious a box when the detector does not list it.

EVENTS
With a detector list, events is [] (the tracker logs events). Without one, list what happened between the earlier
frame or image and this one, one entry per object, each with kind, the object's name from objects, and one short
sentence:
- arrived: it came into view; left: it went out of view.
- got_in / got_out: a person got into or out of a vehicle (name the person; say which vehicle in text).
- loitering: a person who was standing in about the same place in the earlier frame is still there.
- animal: an animal is in view.
Report only what the images show; with no earlier frame or image, list only animal events. [] when nothing happened.
"""

@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=tracking.warm, daemon=True).start()  # first upload skips ~5 s of YOLO start-up
    yield


# public demo: no API docs, and no request body bigger than the largest allowed video
app = FastAPI(title="Drone security analyst", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
MAX_VIDEO_BYTES = 200 * 1024 * 1024


@app.middleware("http")
async def body_limit(request: Request, call_next):
    """Starlette spools a whole multipart upload to disk before the handler's own size check runs, so reject by
    Content-Length first (browsers always send it with fetch + FormData)."""
    if request.method == "POST":
        size = request.headers.get("content-length")
        if size is None or not size.isdigit():
            return JSONResponse({"detail": "Content-Length is required"}, 411)
        if int(size) > MAX_VIDEO_BYTES + (1 << 20):
            return JSONResponse({"detail": f"request is larger than {MAX_VIDEO_BYTES} bytes"}, 413)
    return await call_next(request)


_hits: dict[tuple[str, str], collections.deque] = {}


def rate(name: str, per_minute: int):
    """Per-client request limit, so one script can't use up the shared free model quota or fill the memory store.
    shortcut: in-process and keyed by client address; behind a proxy run uvicorn with --proxy-headers."""
    def check(request: Request) -> None:
        now, hits = time.monotonic(), _hits.setdefault((name, request.client.host if request.client else "?"), collections.deque())
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= per_minute:
            raise HTTPException(429, f"too many {name} requests; try again in a minute")
        hits.append(now)
    return Depends(check)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["content-type"],
)
def analyse(image_data_url: str, history: list[HistoryFrame] | None = None, before: str | None = None,
            gap: float | None = None, detected: list[dict] | None = None) -> tuple[FrameAnalysis, str]:
    # boxes left out: stored ones are converted to fractions and would teach the model the wrong format
    note = ("Earlier frames (JSON, oldest first):\n" + json.dumps([h.model_dump(exclude={"analysis": {"objects": {"__all__": {"box", "vote", "seen"}}}}) for h in history]) + "\n\n") if history else ""
    if detected is not None:
        # compact: Groq's free tier caps input tokens per minute
        brief = [{"name": d["name"], "box": [round(v, 2) for v in d["box"]], "moving": d["moving"]} for d in detected]
        note += "Object detector, current image (JSON):\n" + json.dumps(brief, separators=(",", ":")) + "\n\n"
    earlier = [{"type": "text", "text": f"Earlier image, {gap or 3:g} s before (motion detected since):"},
               {"type": "image_url", "image_url": {"url": before}},
               {"type": "text", "text": "Current image:"}] if before else []
    request = dict(
        temperature=0,
        # Groq's free tier allows 1000 output tokens a minute for the vision model and counts an unset limit as more
        max_tokens=900,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": note + "Analyse the current frame."},
                *earlier,
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]},
        ],
        response_format={"type": "json_schema", "json_schema": {
            "name": "frame_analysis", "strict": True, "schema": FrameAnalysis.model_json_schema()}},
    )
    for attempt in range(2):
        msg, model = llm.complete("vision", **request)
        # some free fallback models wrap the JSON in ```json fences despite the schema
        raw = (msg.content or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            analysis = FrameAnalysis.model_validate_json(raw)
            break
        except ValidationError as e:
            # openrouter/free picks a model per request, so one more try usually lands on one that follows the schema
            if attempt or not model.startswith("openrouter/"):
                raise llm.ProviderError(502, f"{model} returned output that does not match the frame schema") from e
    # some fallback models list placeholder entries ("0 people") at confidence 0; they are not detections
    analysis.objects = [o for o in analysis.objects if o.confidence > 0]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(image_data_url.split(",", 1)[1]), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    clean_boxes(analysis.objects, model, img.shape[1] / img.shape[0] if img is not None else None)
    for o in analysis.objects:
        o.vote = None  # a vote is ours to set, never taken from the model's output
    if detected is not None:
        analysis.objects = from_detector(analysis.objects, detected)
    return analysis, model


def unchanged(detected: list[dict], previous: FrameAnalysis) -> bool:
    """Same tracked people and vehicles as the previous frame and none of them moving (tracker IDs only: a single-frame
    YOLO list has moving = None and different names each frame)."""
    tracked = {o.name for o in previous.objects if o.category in tracking.CLASSES.values()}
    return all(d["moving"] is False for d in detected) and {d["name"] for d in detected} == tracked


def from_detector(objects: list[DetectedObject], detected: list[dict], carry: bool = False) -> list[DetectedObject]:
    """People and vehicles exactly as the detector found them (one entry each, its name, class and confidence);
    the VLM adds colour and description, and seen=false when it rejects the entry: kept, not deleted, because at
    night the VLM can miss a small far person. Other things the VLM saw (animals, boats) are kept as it gave them."""
    said = {o.name: o for o in reversed(objects)}  # the first entry under a name wins
    kept = [DetectedObject(category="animal" if d["category"] in tracking.ANIMALS else d["category"], count=1, name=d["name"], confidence=d["confidence"], box=None,
                           color=said[d["name"]].color if d["name"] in said else None,
                           description=said[d["name"]].description if d["name"] in said else "not described by the model",
                           seen=said[d["name"]].seen if d["name"] in said else True,
                           # carry (no-change frame): keep the earlier vote; its confidence is already the detector's
                           vote=None if d["name"] not in said else said[d["name"]].vote if carry
                           else said[d["name"]].confidence if said[d["name"]].seen else 0.0)
            for d in detected]
    names = {d["name"] for d in detected}
    return kept + [o for o in objects if o.name not in names and o.category not in tracking.CLASSES.values()]


def clean_boxes(objects: list[DetectedObject], model: str, aspect: float | None) -> None:
    """Fix the model's [centre x, centre y, width, height] fractions. Measured on the bear clip (16:9): Qwen's x is
    right but its y and height are measured against the image WIDTH (a silver SUV the tracker put at y 0.48, h 0.42
    came back 0.27, 0.24; the bear at y 0.85 came back 0.47); times width/height they match within 0.01. Other models
    are taken as given. A box that does not fit inside the image is dropped, not guessed at."""
    k = aspect if "qwen" in model.lower() else 1.0
    for o in objects:
        b = o.box
        o.box = None
        if b is None or k is None or len(b) != 4 or not all(0 <= v <= 1 for v in b) or b[2] <= 0 or b[3] <= 0:
            continue
        x, y, w, h = b[0], b[1] * k, b[2], b[3] * k
        if x - w / 2 >= -0.02 and x + w / 2 <= 1.02 and y - h / 2 >= -0.02 and y + h / 2 <= 1.02:
            o.box = [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]


@app.get("/health")
def health() -> dict:
    return {"ok": True, "vision": os.getenv("GROQ_VISION_MODEL"), "text": os.getenv("GROQ_MODEL_NAME"),
            "fallback": {"vision": os.getenv("OPENROUTER_VISION_MODEL"), "text": os.getenv("OPENROUTER_MODEL_NAME")}
            if os.getenv("OPENROUTER_API_KEY") else None,
            "groq_cooldown_s": llm.cooldown_s(), "memory": memory.store}


@app.post("/analyze", dependencies=[rate("analyze", 30)])
def analyze(frame: FrameIn) -> FrameOut:
    jpeg = check_jpeg(frame.image)
    for h in frame.history:
        check_size(h.analysis)
    if frame.before_image is not None:
        check_jpeg(frame.before_image)
    start = time.monotonic()
    try:
        # real-time mode: no detector wait (up to WAIT_FOR_TRACKER_S) and no YOLO; no tracker names, so no votes
        detected = None if frame.realtime else tracking.detections(frame.video_id, frame.t, jpeg)
    except Exception as e:  # without the detector the VLM still counts, less exactly
        print(f"detector failed for {frame.video_id}@{frame.t}: {e!r}")
        detected = None
    print(f"detect {frame.video_id}@{frame.t}: {time.monotonic() - start:.2f}s, {None if detected is None else len(detected)} objects")
    previous = frame.history[-1].analysis if frame.history else None
    if detected is not None and previous is not None and unchanged(detected, previous):
        # the tracker saw the same objects and none moving: the pixel change was light, shadow or wind; no VLM call
        analysis = FrameAnalysis(description="No change.", objects=from_detector(previous.objects, detected, carry=True),
                                 suspicious=previous.suspicious, reason=previous.reason)
        # no vote: the vision model did not look at this frame
        return FrameOut(t=frame.t, analysis=analysis, stored=store(frame, analysis, vote=False), model="tracker/no-change")
    try:
        start = time.monotonic()
        analysis, model = analyse(frame.image, frame.history, frame.before_image, frame.before_gap, detected)
    except llm.ProviderError as e:
        raise model_error(e)
    analysed = time.monotonic()
    stored = store(frame, analysis)
    print(f"analyze {frame.video_id}@{frame.t}: model {analysed - start:.1f}s via {model}, memory {time.monotonic() - analysed:.1f}s")
    return FrameOut(t=frame.t, analysis=analysis, stored=stored, model=model)


def check_jpeg(image: str) -> bytes:
    # trust boundary: only small base64 JPEGs get forwarded to the model
    if not image.startswith(DATA_URL_PREFIX):
        raise HTTPException(422, "image must be a base64 JPEG data URL")
    try:
        raw = base64.b64decode(image[len(DATA_URL_PREFIX):], validate=True)
    except ValueError:
        raise HTTPException(422, "image is not valid base64")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"image is larger than {MAX_IMAGE_BYTES} bytes")
    if not raw.startswith(b"\xff\xd8\xff"):
        raise HTTPException(422, "image is not a JPEG")
    return raw


MAX_ANALYSIS_CHARS = 20_000  # a real one is ~2-4 KB; bounds what a client can make us store or send to the model


def check_size(analysis: FrameAnalysis) -> None:
    if len(analysis.model_dump_json()) > MAX_ANALYSIS_CHARS:
        raise HTTPException(413, f"analysis is larger than {MAX_ANALYSIS_CHARS} characters")


def store(frame: FrameIn | CachedFrameIn, analysis: FrameAnalysis, vote: bool = True) -> bool:
    try:
        if vote:
            tracking.vote(frame.video_id, frame.t, [o.model_dump() for o in analysis.objects])
    except Exception as e:  # a lost vote only holds an event back; never lose the analysis for it
        print(f"vote failed for {frame.video_id}@{frame.t}: {e!r}")
    try:
        camera = telemetry.camera_telemetry(frame.camera_id) if frame.camera_id else None
        clock = frame.clock.isoformat() if frame.clock else None
        memory.remember(frame.video_id, frame.t, analysis.model_dump(), clock=clock, camera=camera)
        return True
    except Exception as e:  # keep the paid-for analysis even if the memory store is down
        print(f"memory store failed for {frame.video_id}@{frame.t}: {e!r}")
        return False


@app.post("/remember", dependencies=[rate("remember", 300)])  # a cached video re-saves all its frames at once
def remember(frame: CachedFrameIn) -> dict:
    check_size(frame.analysis)
    return {"stored": store(frame, frame.analysis)}


@app.post("/track", dependencies=[rate("track", 10)], response_model=TrackJob)
def track(background: BackgroundTasks, video_id: str = Form(pattern=VIDEO_ID), start: datetime | None = Form(None),
          video: UploadFile = File()) -> dict:
    """Start object tracking for an uploaded video; poll GET /track/{video_id} for progress and events."""
    job = tracking.find_job(video_id)
    if job and job["status"] in ("running", "done"):
        return job
    if not (video.content_type or "").startswith("video/"):
        raise HTTPException(415, "upload a video file")
    # trust boundary: copy in chunks with a size cap; the file is deleted when tracking ends
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as out:
        try:
            size = 0
            while chunk := video.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise HTTPException(413, f"video is larger than {MAX_VIDEO_BYTES} bytes")
                out.write(chunk)
        except BaseException:
            out.close()
            os.unlink(out.name)
            raise
    # one tracker for everyone: the newest video wins. A job left running by a reloaded page would otherwise hold it
    # for minutes, and every frame of this video would wait the full WAIT_FOR_TRACKER_S (measured: 91 s each)
    # shortcut: two people tracking at once stop each other's jobs; a job queue per user is the upgrade
    for other, job in list(tracking.JOBS.items()):
        if job["status"] == "running":
            tracking.JOBS.pop(other, None)
    tracking.JOBS[video_id] = {"status": "running", "progress": 0.0, "events": []}
    background.add_task(tracking.run, video_id, out.name, start)
    return tracking.JOBS[video_id]


@app.delete("/track/{video_id}")
def track_cancel(video_id: str = Path(pattern=VIDEO_ID)) -> dict:
    """Forget a video's tracking result; a running job stops within about 2 s of video."""
    return {"removed": tracking.forget(video_id)}


@app.get("/track/{video_id}", response_model=TrackJob)
def track_status(video_id: str = Path(pattern=VIDEO_ID)) -> dict:
    job = tracking.find_job(video_id)
    if job is None:
        raise HTTPException(404, "no tracking job for this video")
    with tracking.LOCK:  # a snapshot: votes and tracking progress change the job from other threads
        return json.loads(json.dumps(job))


@app.get("/clip")
def clip(name: str) -> dict | None:
    """Start time and camera telemetry for a MEVA clip, from its file name; null for other videos."""
    return telemetry.clip_info(name[:200])


@app.post("/chat", dependencies=[rate("chat", 10)])
def chat(req: ChatIn) -> ChatOut:
    try:
        cov = req.coverage.model_dump() if req.coverage else None
        try:
            return agent.ask(req.video_id, [m.model_dump() for m in req.messages], cov)
        except (llm.ProviderError, GraphRecursionError) as e:
            # every model provider failed, or the agent kept calling tools: answer straight from the index instead
            print(f"agent unavailable ({e!r}); answering from the index")
            return ChatOut(**query.answer(req.video_id, req.messages[-1].content), model="index (no LLM)")
    except memory.UNAVAILABLE as e:
        print(f"memory search failed: {e!r}")
        raise HTTPException(503, "Frame memory (Qdrant) is unreachable, so the agent cannot look anything up")


def model_error(e: llm.ProviderError) -> HTTPException:
    # 429 only when every provider is rate limited, so the browser can wait and retry
    return HTTPException(429 if e.status == 429 else 502, str(e))


def serve() -> None:
    """Entry point for `uv run backend`."""
    import uvicorn

    # a host sets PORT and must reach the server from outside; one worker: tracking jobs live in this process
    uvicorn.run("backend.api:app", host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
