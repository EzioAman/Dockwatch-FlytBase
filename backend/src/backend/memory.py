"""Frame memory: every analysed frame goes into Qdrant with a text embedding and a filterable payload."""

import os
import uuid
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models
from pydantic import ValidationError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from backend.schemas import StoredFrame

COLLECTION = "frames"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384-d, runs locally via ONNX
DIM = 384
MAX_RESULTS = 30  # frames per search; whole-video questions page through time with t_from/t_to

# raised when the store is missing or unreachable, so callers can answer 503 instead of crashing
UNAVAILABLE = (RuntimeError, ResponseHandlingException, UnexpectedResponse)

_db: QdrantClient | None = None
store = "none"  # "cloud" or "local", for /health
# on-disk fallback when Qdrant Cloud is unreachable; same API, one process at a time
LOCAL_PATH = Path(__file__).resolve().parents[2] / ".qdrant-local"
_embedder: TextEmbedding | None = None


def db() -> QdrantClient:
    global _db, store
    if _db is None:
        url = os.getenv("QDRANT_URL")
        try:
            if not url:
                raise RuntimeError("QDRANT_URL is not set on the server")
            client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=10)
            ensure_collection(client)
            store = "cloud"
        except UNAVAILABLE as e:
            # shortcut: local store for this machine only; frames saved here are not in the cloud cluster. Remove once the cloud is reachable.
            print(f"Qdrant Cloud unavailable ({e!r}); using local store at {LOCAL_PATH}")
            client = QdrantClient(path=str(LOCAL_PATH))
            ensure_collection(client)
            store = "local"
        _db = client
    return _db


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(COLLECTION, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    # filters and order_by on these fields need payload indexes
    for field, kind in (("video_id", models.PayloadSchemaType.KEYWORD), ("categories", models.PayloadSchemaType.KEYWORD),
                        ("t", models.PayloadSchemaType.FLOAT), ("suspicious", models.PayloadSchemaType.BOOL)):
        client.create_payload_index(COLLECTION, field, field_schema=kind)


def embed(text: str) -> list[float]:
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(EMBED_MODEL)
    return next(iter(_embedder.embed(text))).tolist()


def frame_text(analysis: dict, clock: str | None = None) -> str:
    objects = "; ".join(
        f"{o['count']} {o['color'] or ''} {o['category']}: {o['description']}".replace("  ", " ")
        + ("" if o.get("seen", True) else " (detector only, unconfirmed by the vision model)") for o in analysis["objects"])
    when = f"At {clock[11:19]}. " if clock else ""
    return f"{when}{analysis['description']} Objects: {objects or 'none'}." + (f" Suspicious: {analysis['reason']}" if analysis["suspicious"] else "") + (f" Recommended: {analysis['recommendation']}" if analysis.get("recommendation") else "")


def remember(video_id: str, t: float, analysis: dict, clock: str | None = None, camera: dict | None = None) -> None:
    payload = {"video_id": video_id, "t": t, "clock": clock, "camera": camera,
               "categories": sorted({o["category"] for o in analysis["objects"] if o.get("seen", True)}), **analysis}
    point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_id}/{t}"))  # re-analysing a frame overwrites, never duplicates
    db().upsert(COLLECTION, points=[models.PointStruct(id=point_id, vector=embed(frame_text(analysis, clock)), payload=payload)])


def search(video_id: str, query: str | None = None, category: str | None = None, t_from: float | None = None,
           t_to: float | None = None, suspicious_only: bool = False, limit: int = 8) -> list[dict]:
    must = [models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id))]
    if category:
        must.append(models.FieldCondition(key="categories", match=models.MatchValue(value=category)))
    if t_from is not None or t_to is not None:
        must.append(models.FieldCondition(key="t", range=models.Range(gte=t_from, lte=t_to)))
    if suspicious_only:
        must.append(models.FieldCondition(key="suspicious", match=models.MatchValue(value=True)))
    flt, limit = models.Filter(must=must), max(1, min(limit, MAX_RESULTS))
    if query:
        hits = db().query_points(COLLECTION, query=embed(query), query_filter=flt, limit=limit, with_payload=True).points
    else:  # no text: return matching frames in time order
        hits, _ = db().scroll(COLLECTION, scroll_filter=flt, limit=limit, order_by="t", with_payload=True)
    frames = []
    for h in hits:
        try:
            frames.append(StoredFrame.model_validate(h.payload).model_dump())
        except ValidationError:  # a point stored by older code: skip it rather than fail the whole question
            print(f"skipping frame point {h.id}: payload does not match StoredFrame")
    return sorted(frames, key=lambda p: p["t"])
