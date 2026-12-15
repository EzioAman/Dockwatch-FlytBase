import type { FrameAnalysis } from "./api"

// ── Experimental: watch every 3 s in the browser, send a frame to the model only when something moved ──
// Measured in the browser on both MEVA clips (smoothed 64x36 grey, each frame against the one 3 s before, pixels that
// changed by more than 40 levels). G328: still background 0-1 pixels; three people walking at 3:03-3:18 and a
// cyclist at 4:03-4:15 only 2-3 pixels; the white car at 0:12 and the maroon car at 0:27-0:33 7-14 pixels.
// G436 (busy kerb) is above 2 pixels almost all the time, so MIN_SEND_GAP_S is what bounds it there.
// Without the 256 px smoothing step the browser's downscale is far noisier.
// Trade-off: anything that changes fewer than MIN_PIXELS pixels between two looks is never sent.
const W = 64, H = 36, LEVEL = 40, MIN_PIXELS = 2
export const MOTION_STEP_S = 3 // look at a frame this often (cheap, in the browser)
export const MIN_SEND_GAP_S = 9 // send at most one frame per this many seconds, to bound model calls (~33 per 5 min)

export function pixels(v: HTMLVideoElement): Uint8ClampedArray {
  // two-step downscale averages pixels; a direct 64 px draw samples them and is much noisier
  const mid = document.createElement("canvas")
  mid.width = W * 4; mid.height = H * 4
  mid.getContext("2d")!.drawImage(v, 0, 0, mid.width, mid.height)
  const c = document.createElement("canvas")
  c.width = W; c.height = H
  const ctx = c.getContext("2d", { willReadFrequently: true })!
  ctx.filter = "grayscale(1)"
  ctx.drawImage(mid, 0, 0, W, H)
  return ctx.getImageData(0, 0, W, H).data
}

export function changed(a: Uint8ClampedArray, b: Uint8ClampedArray): boolean {
  let n = 0
  for (let i = 0; i < a.length; i += 4) if (Math.abs(a[i] - b[i]) > LEVEL) n++
  return n >= MIN_PIXELS
}

// ── Browser cache of analysed frames, so reloading or re-uploading the same file costs no model calls ──
export type CachedFrame = { analysis: FrameAnalysis; model: string } | { skipped: number }
export interface VideoCache { videoId: string; frames: Record<string, CachedFrame> }

// shortcut: identifies a file by name, size and modified time, not its content; hash the file if two different videos could share all three
// bump PIPELINE when what an analysis contains changes (detector, prompts, schema): older cached analyses are then
// not replayed, so a frame never shows counts from code that is no longer running
const PIPELINE = 3
export const cacheKey = (f: File) => `dockwatch:v${PIPELINE}:${f.name}:${f.size}:${f.lastModified}`

export function readCache(key: string): VideoCache | null {
  try { return JSON.parse(localStorage.getItem(key) ?? "null") } catch { return null }
}

export function writeCache(key: string, cache: VideoCache) {
  try { localStorage.setItem(key, JSON.stringify(cache)) } catch { /* storage full or disabled: run without the cache */ }
}
