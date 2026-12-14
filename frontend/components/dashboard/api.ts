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

export async function analyzeFrame(t: number, image: string, signal: AbortSignal): Promise<FrameAnalysis> {
  const r = await fetch(`${API_URL}/analyze`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ t, image }),
    signal,
  })
  if (r.status === 429) throw new RateLimited("Rate limited by the model provider")
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `Backend error ${r.status}`)
  return (await r.json()).analysis
}

export const mmss = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`
