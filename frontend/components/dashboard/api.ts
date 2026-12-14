// Mirrors backend/src/backend/api.py (FrameAnalysis). Keep the two in step.
export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"

export type Label = "person" | "car" | "truck" | "bus" | "motorcycle" | "bicycle" | "boat" | "animal" | "other"

export interface DetectedObject {
  category: Label
  count: number
  color: string | null
  description: string
  confidence: number
}

export interface FrameAnalysis {
  description: string
  objects: DetectedObject[]
  suspicious: boolean
  reason: string | null
}

export class RateLimited extends Error {}

async function post<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(`${API_URL}${path}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal })
  if (r.status === 429) throw new RateLimited("Rate limited by the model provider. Wait a minute and try again.")
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `Backend error ${r.status}`)
  return r.json()
}

// Real camera telemetry from the MEVA calibration files (backend/src/backend/telemetry.py)
export interface Camera {
  id: string
  kind: string
  lat: number
  lon: number
  // null when the user entered the position by hand and left these out
  height_m: number | null
  heading_deg: number | null
  tilt_deg: number | null
  fov_deg: number | null
  source: string
}

// start: ISO time with the site's UTC offset; null for videos that are not named like a MEVA clip
export interface ClipInfo { start: string; site: string; camera: Camera | null }

// seconds the backend will keep skipping Groq after a rate limit (0 = Groq in use)
export async function groqCooldown(): Promise<number> {
  try { return (await (await fetch(`${API_URL}/health`)).json()).groq_cooldown_s ?? 0 } catch { return 0 }
}

export async function getClip(name: string): Promise<ClipInfo | null> {
  const r = await fetch(`${API_URL}/clip?name=${encodeURIComponent(name)}`)
  return r.ok ? r.json() : null
}

// Site time t seconds into the clip, in the site's own offset (not the viewer's time zone).
export function siteClock(start: string, t: number) {
  const tz = start.slice(-6), sign = tz[0] === "-" ? -1 : 1
  const offsetMs = sign * (Number(tz.slice(1, 3)) * 60 + Number(tz.slice(4, 6))) * 60000
  const local = new Date(Date.parse(start) + Math.floor(t) * 1000 + offsetMs).toISOString()
  return { hms: local.slice(11, 19), iso: local.slice(0, 19) + tz }
}

// previous: the last frame's description, so the model can say what stayed the same
// before: on motion, the frame a few seconds earlier, so the model can say what moved
export const analyzeFrame = (videoId: string, t: number, image: string, previous: string | null, clip: ClipInfo | null, signal: AbortSignal,
  before: { image: string; gap: number } | null = null) =>
  post<{ analysis: FrameAnalysis; stored: boolean; model: string }>("/analyze", {
    video_id: videoId, t, image, previous,
    clock: clip ? siteClock(clip.start, t).iso : null,
    camera_id: clip?.camera?.id ?? null,
    before_image: before?.image ?? null, before_gap: before?.gap ?? null,
  }, signal)

// re-save a frame analysed earlier (browser cache) to the agent's memory, without a model call
export const rememberFrame = (videoId: string, t: number, analysis: FrameAnalysis, clip: ClipInfo | null) =>
  post<{ stored: boolean }>("/remember", {
    video_id: videoId, t, analysis,
    clock: clip ? siteClock(clip.start, t).iso : null,
    camera_id: clip?.camera?.id ?? null,
  })

export interface ChatMessage { role: "user" | "assistant"; content: string }

// frames: seconds of the frames the agent looked up, to link back into the video
// coverage: how much of the video is in memory, so a partial answer says so
export interface Coverage { analysed: number; total: number; missing: number[] }
export const askAgent = (videoId: string, messages: ChatMessage[], coverage: Coverage) =>
  post<{ answer: string; frames: number[]; model: string }>("/chat", { video_id: videoId, messages, coverage })

export const mmss = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`
