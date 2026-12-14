"""HTTP API: one frame in, one strict, schema-validated frame analysis out."""

import base64
import os
from typing import Literal

from dotenv import find_dotenv, load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import APIStatusError, Groq
from pydantic import BaseModel, ConfigDict, Field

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


class FrameIn(BaseModel):
    t: float = Field(ge=0, description="Seconds into the video")
    image: str = Field(description="JPEG as a data URL")


class FrameOut(BaseModel):
    t: float
    analysis: FrameAnalysis


SYSTEM = (
    "You analyse a single frame from a security drone's camera flying over a property. "
    "Describe only what is visible in this frame; do not guess what happened before or after. "
    "List the people and vehicles you can see. Group similar objects in the same area into one entry with a "
    "count (e.g. 12 people on the beach is one entry, count 12); use at most 10 entries. Give a colour only when it is clearly visible, and "
    "never name a vehicle make or model unless a badge or very distinctive shape makes it certain. "
    "Set suspicious to true only when something visible needs a security person's attention, and say why. "
    "description is exactly one sentence. reason is null when suspicious is false."
)

app = FastAPI(title="Drone security analyst")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)
_client: Groq | None = None


def client() -> Groq:
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise HTTPException(500, "GROQ_API_KEY is not set on the server")
        _client = Groq(api_key=key)
    return _client


def analyse(image_data_url: str) -> FrameAnalysis:
    res = client().chat.completions.create(
        model=VISION_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": "Analyse this frame."},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ]},
        ],
        response_format={"type": "json_schema", "json_schema": {
            "name": "frame_analysis", "strict": True, "schema": FrameAnalysis.model_json_schema()}},
    )
    return FrameAnalysis.model_validate_json(res.choices[0].message.content or "")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": VISION_MODEL}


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
        return FrameOut(t=frame.t, analysis=analyse(frame.image))
    except APIStatusError as e:
        # pass rate limits through so the browser can wait and retry
        # Groq messages can embed the whole failed generation; keep the reply short
        raise HTTPException(429 if e.status_code == 429 else 502, f"Model error {e.status_code}: {str(e.message)[:200]}")
