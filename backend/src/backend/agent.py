"""Q&A agent: a LangGraph loop where the model answers only from frames it retrieves from memory."""

import json
import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend import llm, memory, tracking
from backend.schemas import CATEGORIES, Category

SYSTEM = """\
You are a security analyst answering questions about one video from a docked security drone holding station over a property.

SCOPE
- Only answer questions about this video. For anything else (general knowledge, coding, chat, other videos), reply
  in one sentence that you can only answer questions about this video, and do not call tools.
- A greeting gets a one-sentence reply saying what you can answer about the video.
- Answer exactly the question asked. A follow-up ("what does it look like?", "when did it leave?") is about the
  thing the previous answer was about: resolve "it" from the conversation; do not describe the whole scene again.

FACTS
- Every fact must come from your tools. Each frame has t (seconds into the video), clock (local site time, or
  null when unknown), a description and the objects a vision model saw.
- If list_events has an object that no frame describes yet and frames are not available yet (COVERAGE), say its
  event and that the frames showing it have not been analysed yet; do not say the video does not show it.
- Never invent objects, times, colours or events. If the frames do not say something (e.g. an animal's species),
  say they do not. If the tools return nothing relevant, say you found no matching frames.
- Counts from frames can vary, so say "about" for them.

EVENTS
- For when things arrived, left, got into or out of a car, loitered, or how many there were, call list_events
  first: its events come from the object tracker and are more reliable than frame descriptions for timing and
  counts. Give an event's time from list_events, not from the first frame that mentions the object.
- For anything suspicious, alerts or safety questions, call search_frames with suspicious_only=true as well
  as list_events. A flagged frame is an alert even when the tracker logged no event for it; report its time,
  reason and recommendation.
- Name objects by their tracker name (e.g. car#2) and add colour or detail from frames near the same time
  (e.g. "a white car (car#2) entered at 0:12").
- "In view at the start" describes 0:00 only: a parked object can drop out later without a "left" event, so for
  what is in view at a later time use the frames nearest that time.
- An object marked "unconfirmed by the vision model" (seen false) is a detector hit the vision model rejected: do
  not count or report it as seen. If asked about it, say the detector logged it but the frames show something
  else (say what) or nothing. list_events leaves out events of such objects; mention its held_back count only
  when the question is about those events.

ANSWER FORMAT (Markdown)
- First line: **the direct answer in one sentence**, in bold.
- Then, only when there is evidence worth showing, at most 3 bullets, one per moment: "- m:ss: what was seen".
- Every moment you mention must carry its m:ss video time, copied from the tool result's "time" field (never raw
  seconds like 25.8). When clock is set, give the clock time (HH:MM:SS) with the m:ss in brackets.
- Only when this prompt says frames are not available yet, end with one short line in italics,
  e.g. "_Covers 0:00-0:27 so far._"
- When the answer involves an alert, a suspicious frame or a safety risk, end with one bullet
  "- Recommended: ..." giving one concrete action for the guard or property owner, based only on what was seen
  (a frame's recommendation, if it has one). Never for routine activity.
- Nothing else: no headings, no restating the question, no scene description the question did not ask for.
"""
NEAR_S = 15  # how far an empty time-window search widens to find the nearest frames


class SearchFramesArgs(BaseModel):
    """search_frames' arguments as the model sends them. Unknown keys are dropped; video_id is never one of them:
    it is injected from the request, so a question can only see its own video."""
    model_config = ConfigDict(extra="ignore")
    query: str | None = Field(None, max_length=500)
    category: Category | None = None
    t_from: float | None = Field(None, ge=0, allow_inf_nan=False)
    t_to: float | None = Field(None, ge=0, allow_inf_nan=False)
    suspicious_only: bool = False
    limit: int = Field(8, ge=1, le=30)


class AgentAnswer(BaseModel):
    """What /chat returns from the agent."""
    answer: str = Field(description="Markdown: a bold one-sentence answer, then at most 3 timed bullets")
    frames: list[float] = Field(description="Video seconds the answer mentions, for the seek links under it")
    model: str = Field(description="provider/model that answered (several, comma-separated, if it switched)")
TOOLS = [
    {"type": "function", "function": {
        "name": "search_frames",
        "description": "Find frames of this video. Use query for meaning (e.g. 'grey car stopping at the kerb'); "
                       "use filters for exact constraints. With no query, frames come back in time order.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words"},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "t_from": {"type": "number", "description": "Start, seconds into the video"},
            "t_to": {"type": "number", "description": "End, seconds into the video"},
            "suspicious_only": {"type": "boolean"},
            "limit": {"type": "integer", "description": "Max frames, 1 to 30 (use 30 for whole-video questions)"},
        }},
    }},
    {"type": "function", "function": {
        "name": "list_events",
        "description": "The object tracker's event log for this video, in time order: what was in view at the "
                       "start, and when each person or vehicle arrived, left, got into or out of a car, or loitered.",
        "parameters": {"type": "object", "properties": {}},
    }},
]


class State(TypedDict):
    video_id: str
    coverage_note: str
    messages: Annotated[list[dict], operator.add]
    models: Annotated[list[str], operator.add]


def call_model(state: State) -> dict:
    system = SYSTEM + (f"\nCOVERAGE\n{state['coverage_note']}\n" if state["coverage_note"] else "")
    msg, model = llm.complete("text", temperature=0, tools=TOOLS,
                              messages=[{"role": "system", "content": system}, *state["messages"]])
    out: dict = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [c.model_dump() for c in msg.tool_calls]
    return {"messages": [out], "models": [model]}


def run_tools(state: State) -> dict:
    results = []
    for call in state["messages"][-1]["tool_calls"]:
        try:
            if call["function"]["name"] == "list_events":
                results.append({"role": "tool", "tool_call_id": call["id"], "content": events_text(state["video_id"])})
                continue
            if call["function"]["name"] != "search_frames":
                raise ValueError("unknown tool")
            args = SearchFramesArgs.model_validate_json(call["function"]["arguments"] or "{}").model_dump()
            frames, note = memory.search(state["video_id"], **args), None
            if not frames and (args["t_from"] is not None or args["t_to"] is not None):
                # frames are 3-9 s apart, so "at 0:30" often falls between two: give the nearest ones, said as such
                frames = memory.search(state["video_id"], **{**args, "t_from": max(0.0, (args["t_from"] or 0) - NEAR_S),
                                                             "t_to": (args["t_to"] if args["t_to"] is not None else 1e9) + NEAR_S})
                note = f"no frame in that window; these are the nearest frames within {NEAR_S:g} s of it"
            listed = [{"time": mmss(f["t"]), **{k: f.get(k) for k in ("t", "clock", "description", "objects", "suspicious", "reason", "recommendation")}} for f in frames]
            content = json.dumps({"note": note, "frames": listed} if note else listed)
        except ValidationError as e:  # the model's arguments break the schema: tell it which, so it can retry
            content = json.dumps({"error": "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())})
        except (ValueError, TypeError) as e:
            content = json.dumps({"error": str(e)})
        results.append({"role": "tool", "tool_call_id": call["id"], "content": content})
    return {"messages": results}


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def flagged(video_id: str) -> list[dict]:
    """The vision model's alerts: a flagged frame is an alert even when the tracker logged nothing for it."""
    return [{"time": mmss(f["t"]), "t": f["t"], "reason": f["reason"], "recommendation": f.get("recommendation")}
            for f in memory.search(video_id, suspicious_only=True, limit=memory.MAX_RESULTS)]


def events_text(video_id: str) -> str:
    alerts = flagged(video_id)
    job = tracking.find_job(video_id)
    if job is None:
        # Real-Time mode: no tracker, so the events are the ones the vision model reported frame by frame
        seen = [{"time": mmss(f["t"]), "t": f["t"], "clock": f["clock"], "kind": e["kind"], "text": e["text"]}
                for f in memory.search(video_id, limit=30) for e in f["events"]]
        if not seen:
            return json.dumps({"error": "object tracking was not run for this video, and no frame reported events"})
        return json.dumps({"source": "vision model (no tracker): events seen in sampled frames, less exact in "
                                     "timing and counts than tracker events", "events": seen, "flagged_frames": alerts})
    # only events the tracker and the vision model both back (tracking.shown_events); the rest are held back
    shown = tracking.shown_events(job)
    found = [{"time": mmss(e["t"]), **{k: e[k] for k in ("t", "clock", "kind", "text")}} for e in shown]
    held = tracking.held_back(job, shown)
    if job["status"] != "done":
        # tracking publishes events as it goes, so the part already tracked is usable now
        return json.dumps({"status": job["status"], "tracked_up_to_s": job.get("seen", 0), "error": job.get("error"),
                           "note": "tracking has not finished; these are events up to tracked_up_to_s, "
                                   "say later events are not known yet", "events": found, "held_back": held,
                           "flagged_frames": alerts})
    if held or alerts:
        return json.dumps({"events": found, "held_back": held, "flagged_frames": alerts,
                           "note": "held_back events are of objects the vision model rejected; they are not facts. "
                                   "flagged_frames are the vision model's alerts, even with no tracker event"})
    return json.dumps(found)


def route(state: State) -> str:
    return "tools" if state["messages"][-1].get("tool_calls") else END


graph = StateGraph(State)
graph.add_node("model", call_model)
graph.add_node("tools", run_tools)
graph.add_edge(START, "model")
graph.add_conditional_edges("model", route, ["tools", END])
graph.add_edge("tools", "model")
agent = graph.compile()


def coverage_note(coverage: dict | None) -> str:
    """Tell the model how much of the video it can see, so partial answers say so instead of sounding complete."""
    if not coverage or coverage["total"] == 0 or coverage["analysed"] >= coverage["total"]:
        return ""
    missing = ", ".join(f"{int(t // 60)}:{int(t % 60):02d}" for t in coverage["missing"][:30])
    return (f"Only {coverage['analysed']} of {coverage['total']} sampled frames have been analysed so far"
            + (f"; frames at {missing} are not available yet" if missing else "")
            + ". Answer from the frames you can find: the answer covers only part of the video, so end with the italic line saying how far it reaches.")


def times_in(answer: str) -> list[float]:
    """The video times (m:ss) the answer mentions, for the seek links under it. Any time can be sought, so these
    are not limited to stored frames (event times from list_events fall between frames). Skips the italic coverage
    line ("_Covers 0:00-3:54 so far._") and the HH:MM or MM:SS inside a clock time like 11:58:19."""
    text = "\n".join(line for line in answer.splitlines() if not re.fullmatch(r"\s*(?:[-*•]\s+)?_.*_\s*", line))
    return sorted({int(m) * 60 + int(s) for m, s in re.findall(r"(?<![\d:])(\d{1,3}):(\d{2})(?!\d|:\d)", text)})


def ask(video_id: str, history: list[dict], coverage: dict | None = None) -> AgentAnswer:
    out = agent.invoke({"video_id": video_id, "coverage_note": coverage_note(coverage), "messages": history,
                        "models": []}, {"recursion_limit": 8})
    answer = out["messages"][-1]["content"]
    return AgentAnswer(answer=answer, frames=times_in(answer), model=", ".join(dict.fromkeys(out["models"])))
