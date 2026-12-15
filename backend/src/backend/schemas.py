"""Data shapes shared across the backend. Everything that comes from a model provider, from disk or from the frame
store is parsed into one of these before the rest of the code touches it, so a malformed reply or an old file fails
in one known place instead of as a KeyError deep inside a request."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

# What a frame object can be. The detector's own animal classes (dog, bear, ...) are reported as "animal".
Category = Literal["person", "car", "truck", "bus", "motorcycle", "bicycle", "boat", "animal", "fire", "smoke", "other"]
CATEGORIES: tuple[str, ...] = get_args(Category)


# --- Model provider replies (Groq, OpenRouter) ---------------------------------------------------------------------

class ToolFunction(BaseModel):
    name: str
    arguments: str = Field("{}", description="JSON text; each tool parses it with its own arguments model")


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    type: Literal["function"] = "function"
    function: ToolFunction


class LLMMessage(BaseModel):
    """One assistant message, whichever provider wrote it."""
    model_config = ConfigDict(extra="ignore")
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @field_validator("tool_calls", mode="before")
    @classmethod
    def none_is_no_calls(cls, v):  # Groq sends null when the model called no tool
        return v or []


# --- Object tracker jobs (in memory, and saved to .tracks/<video id>.json) -----------------------------------------

EventKind = Literal["in_view", "arrived", "left", "got_in", "got_out", "loitering", "animal", "after_hours"]


class TrackEvent(BaseModel):
    t: float = Field(description="Seconds into the video")
    kind: EventKind
    subject: str | None = Field(description="Tracker name, e.g. car#2; null for 'in view at the start'")
    text: str
    clock: str | None = Field(None, description="Site time (ISO 8601) when the clip's start time is known")
    confidence: float | None = Field(None, description="The tracker's mean confidence for the subject")
    subjects: dict[str, float] | None = Field(None, description="in_view only: each object in view at the start")
    score: float | None = Field(None, description="The 70/30 vote, set when the event is shown")


class TrackBox(BaseModel):
    name: str
    cls: str
    conf: float
    pts: list[list[float]] = Field(description="[t, centre x, centre y, width, height] per sampled moment")


class TrackJob(BaseModel):
    status: Literal["running", "done", "error"]
    progress: float = 0.0
    events: list[TrackEvent] = Field(default_factory=list)
    boxes: list[TrackBox] = Field(default_factory=list)
    seen: float = Field(0.0, description="Seconds of video tracked so far")
    duration: float | None = None
    votes: dict[str, dict[str, float]] = Field(default_factory=dict,
                                               description="Tracker name -> frame time -> the vision model's vote")
    error: str | None = None


# --- Frames read back from the frame store (Qdrant payloads) -------------------------------------------------------

class StoredObject(BaseModel):
    model_config = ConfigDict(extra="ignore")
    category: str
    count: int = 1
    color: str | None = None
    description: str = ""
    name: str | None = None
    seen: bool = True


class StoredEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    kind: str
    subject: str = ""
    text: str


class StoredFrame(BaseModel):
    """A frame as stored by memory.remember: its analysis plus where and when it was taken."""
    model_config = ConfigDict(extra="ignore")
    video_id: str
    t: float
    clock: str | None = None
    camera: dict | None = None
    categories: list[str] = Field(default_factory=list)
    description: str = ""
    objects: list[StoredObject] = Field(default_factory=list)
    suspicious: bool = False
    reason: str | None = None
    recommendation: str | None = None
    events: list[StoredEvent] = Field(default_factory=list, description="Real-Time mode: the vision model's events")
