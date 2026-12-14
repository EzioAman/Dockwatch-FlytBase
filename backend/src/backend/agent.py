"""Q&A agent: a LangGraph loop where the model answers only from frames it retrieves from memory."""

import json
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from backend import llm, memory

CATEGORIES = ["person", "car", "truck", "bus", "motorcycle", "bicycle", "boat", "animal", "other"]
SYSTEM = (
    "You are a security analyst answering questions about one video from a fixed property camera. "
    "Only answer questions about this video. For anything else (general knowledge, coding, chat, other videos), "
    "reply in one sentence that you can only answer questions about this video, and do not call tools. "
    "A greeting gets a one-sentence reply saying what you can answer about the video. "
    "Every fact must come from frames returned by your tools; each frame has t (seconds into the video), clock "
    "(local site time, or null when unknown), a description and the objects a vision model saw. When clock is set, "
    "give times as clock time (HH:MM:SS) with m:ss in brackets; otherwise use m:ss. Never invent objects, times or events. If the tools return "
    "nothing relevant, say you found no matching frames. Object counts come from a vision model "
    "and can vary between frames, so say 'about' for counts. Keep answers short."
)
TOOLS = [
    {"type": "function", "function": {
        "name": "search_frames",
        "description": "Find frames of this video. Use query for meaning (e.g. 'grey car stopping at the kerb'); "
                       "use filters for exact constraints. With no query, frames come back in time order.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words"},
            "category": {"type": "string", "enum": CATEGORIES},
            "t_from": {"type": "number", "description": "Start, seconds into the video"},
            "t_to": {"type": "number", "description": "End, seconds into the video"},
            "suspicious_only": {"type": "boolean"},
            "limit": {"type": "integer", "description": "Max frames, 1 to 30 (use 30 for whole-video questions)"},
        }},
    }},
]


class State(TypedDict):
    video_id: str
    coverage_note: str
    messages: Annotated[list[dict], operator.add]
    cited: Annotated[list[float], operator.add]
    models: Annotated[list[str], operator.add]


def call_model(state: State) -> dict:
    system = SYSTEM + (" " + state["coverage_note"] if state["coverage_note"] else "")
    msg, model = llm.complete("text", temperature=0, tools=TOOLS,
                              messages=[{"role": "system", "content": system}, *state["messages"]])
    out: dict = {"role": "assistant", "content": msg["content"] or ""}
    if msg["tool_calls"]:
        out["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                             for c in msg["tool_calls"]]
    return {"messages": [out], "models": [model]}


def run_tools(state: State) -> dict:
    results, cited = [], []
    for call in state["messages"][-1]["tool_calls"]:
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
            if call["function"]["name"] != "search_frames" or not isinstance(args, dict):
                raise ValueError("unknown tool")
            allowed = {"query", "category", "t_from", "t_to", "suspicious_only", "limit"}
            if args.get("category") not in (None, *CATEGORIES):
                raise ValueError(f"category must be one of {CATEGORIES}")
            # video_id is injected here, never taken from the model, so a question can only see its own video
            frames = memory.search(state["video_id"], **{k: v for k, v in args.items() if k in allowed})
            cited += [f["t"] for f in frames]
            content = json.dumps([{k: f.get(k) for k in ("t", "clock", "description", "objects", "suspicious", "reason")} for f in frames])
        except (ValueError, TypeError) as e:
            content = json.dumps({"error": str(e)})
        results.append({"role": "tool", "tool_call_id": call["id"], "content": content})
    return {"messages": results, "cited": cited}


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
            + ". Answer from the frames you can find, and say plainly that the answer covers only part of the video.")


def ask(video_id: str, history: list[dict], coverage: dict | None = None) -> dict:
    out = agent.invoke({"video_id": video_id, "coverage_note": coverage_note(coverage), "messages": history,
                        "cited": [], "models": []}, {"recursion_limit": 8})
    return {"answer": out["messages"][-1]["content"], "frames": sorted(set(out["cited"])),
            "model": ", ".join(dict.fromkeys(out["models"]))}
