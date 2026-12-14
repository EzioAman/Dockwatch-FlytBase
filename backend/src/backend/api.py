"""HTTP API: frames in (analysed by the VLM, stored in memory), questions in (answered by the agent)."""

import base64
import os
from datetime import datetime
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend import agent, llm, memory, telemetry

load_dotenv(find_dotenv(usecwd=True))

VISION_MODEL = os.getenv("VISION_MODEL")
MAX_IMAGE_BYTES = 4_000_000  # base64 limits beyond URL images are undocumented by Groq; stay well under 20 MB
DATA_URL_PREFIX = "data:image/jpeg;base64,"


# Groq strict mode: every field required, additionalProperties false (extra="forbid"), optional = null union.
class DetectedObject(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Groq emits keys alphabetically; "category" sorts before "description", so the model picks the class
    # before describing. Named "label", it described a house first and was then forced to call it "person".
    category: Literal["person", "car", "truck", "bus", "motorcycle", "bicycle", "boat", "animal", "other"]
    count: int = Field(ge=1, description="How many identical objects this entry covers")
    color: str | None = Field(description="Main colour if clearly visible, else null")
    description: str = Field(description="Short phrase: what it is and where it is in the frame")
    confidence: float = Field(ge=0, le=1, description="Your own estimate that the category is correct")


class FrameAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(description="One sentence describing the scene")
    objects: list[DetectedObject]
    suspicious: bool
    reason: str | None = Field(description="Why it is suspicious, else null")


VIDEO_ID = r"^[A-Za-z0-9-]{8,64}$"


class FrameIn(BaseModel):
    video_id: str = Field(pattern=VIDEO_ID, description="Random id the browser gives each uploaded video")
    t: float = Field(ge=0, description="Seconds into the video")
    image: str = Field(description="JPEG as a data URL")
    previous: str | None = Field(None, max_length=1000, description="Description of the previous sampled frame")
    clock: datetime | None = Field(None, description="Site time of this frame, when the clip's start time is known")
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


class ChatOut(BaseModel):
    answer: str
    frames: list[float]  # seconds of the frames the agent retrieved, so the UI can link them
    model: str


SYSTEM = (
    "You analyse a single frame from a security drone's camera flying over a property. "
    "Describe only what is visible in this frame; do not guess what happened before or after. "
    "List the people and vehicles you can see. Group similar objects in the same area into one entry with a "
    "count (e.g. 12 people on the beach is one entry, count 12); use at most 10 entries. Give a colour only when it is clearly visible, and "
    "never name a vehicle make or model unless a badge or very distinctive shape makes it certain. "
    "Set suspicious to true only when something visible needs a security person's attention, and say why. "
    "description is exactly one sentence. reason is null when suspicious is false. "
    "You may be told what the previous frame showed; use it only to say something is the same as before "
    "(e.g. 'the same grey car is still at the kerb') or has changed. Never report anything not visible now."
)

app = FastAPI(title="Drone security analyst")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)
def analyse(image_data_url: str, previous: str | None = None) -> tuple[FrameAnalysis, str]:
    note = f"Previous frame showed: {previous}\n\n" if previous else ""
    msg, model = llm.complete(
        "vision",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": note + "Analyse this frame."},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]},
        ],
        response_format={"type": "json_schema", "json_schema": {
            "name": "frame_analysis", "strict": True, "schema": FrameAnalysis.model_json_schema()}},
    )
    # some free fallback models wrap the JSON in ```json fences despite the schema
    raw = (msg["content"] or "").strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        analysis = FrameAnalysis.model_validate_json(raw)
    except ValidationError as e:
        raise llm.ProviderError(502, f"{model} returned output that does not match the frame schema") from e
    # some fallback models list placeholder entries ("0 people") at confidence 0; they are not detections
    analysis.objects = [o for o in analysis.objects if o.confidence > 0]
    return analysis, model


@app.get("/health")
def health() -> dict:
    return {"ok": True, "vision": VISION_MODEL, "text": os.getenv("MODEL_NAME"),
            "fallback": os.getenv("OPENROUTER_MODEL_NAME") if os.getenv("OPENROUTER_API_KEY") else None,
            "groq_cooldown_s": llm.cooldown_s(), "memory": memory.store}


@app.post("/analyze")
def analyze(frame: FrameIn) -> FrameOut:
    # trust boundary: only small base64 JPEGs get forwarded to the model
    if not frame.image.startswith(DATA_URL_PREFIX):
        raise HTTPException(422, "image must be a base64 JPEG data URL")
    try:
        raw = base64.b64decode(frame.image[len(DATA_URL_PREFIX):], validate=True)
    except ValueError:
        raise HTTPException(422, "image is not valid base64")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"image is larger than {MAX_IMAGE_BYTES} bytes")
    try:
        analysis, model = analyse(frame.image, frame.previous)
    except llm.ProviderError as e:
        raise model_error(e)
    try:
        camera = telemetry.camera_telemetry(frame.camera_id) if frame.camera_id else None
        clock = frame.clock.isoformat() if frame.clock else None
        memory.remember(frame.video_id, frame.t, analysis.model_dump(), clock=clock, camera=camera)
        stored = True
    except Exception as e:  # keep the paid-for analysis even if the memory store is down
        print(f"memory store failed for {frame.video_id}@{frame.t}: {e!r}")
        stored = False
    return FrameOut(t=frame.t, analysis=analysis, stored=stored, model=model)


@app.get("/clip")
def clip(name: str) -> dict | None:
    """Start time and camera telemetry for a MEVA clip, from its file name; null for other videos."""
    return telemetry.clip_info(name[:200])


@app.post("/chat")
def chat(req: ChatIn) -> ChatOut:
    try:
        cov = req.coverage.model_dump() if req.coverage else None
        return ChatOut(**agent.ask(req.video_id, [m.model_dump() for m in req.messages], cov))
    except llm.ProviderError as e:
        raise model_error(e)
    except memory.UNAVAILABLE as e:
        print(f"memory search failed: {e!r}")
        raise HTTPException(503, "Frame memory (Qdrant) is unreachable, so the agent cannot look anything up")


def model_error(e: llm.ProviderError) -> HTTPException:
    # 429 only when every provider is rate limited, so the browser can wait and retry
    return HTTPException(429 if e.status == 429 else 502, str(e))
