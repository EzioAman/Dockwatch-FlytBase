"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import dynamic from "next/dynamic"
import { Maximize, Send, Upload } from "lucide-react"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { cn } from "@/lib/utils"
import { ToastStack, type Toast } from "./ToastStack"
import "./ToastStack.css"
import { MIN_SEND_GAP_S, MOTION_STEP_S, cacheKey, changed, pixels, readCache, writeCache, type VideoCache } from "./frameCache"
import { RateLimited, analyzeFrame, askAgent, cancelTracking, getClip, groqCooldown, rememberFrame, mmss, siteClock, startTracking, trackStatus, type Camera, type ChatMessage, type ClipInfo, type Coverage, type FrameAnalysis, type Label, type TrackBoxes, type TrackEvent, type TrackJob } from "./api"

// Leaflet reads window on import, so the map renders only in the browser.
const MapView = dynamic(() => import("./MapView").then((m) => m.MapView), { ssr: false, loading: () => <div className="h-full w-full bg-card" /> })

const fill = "[&>[data-radix-scroll-area-viewport]>div]:!block" // stop Radix ScrollArea growing to content width
const MAX_FRAMES = 30
const NO_BOXES: TrackBoxes[] = []
const ANIMAL_CLASSES = new Set(["cat", "dog", "horse", "sheep", "cow", "bear"]) // backend tracking.ANIMALS
const ALERT_KINDS = new Set(["loitering", "animal", "after_hours"]) // tracker events that are alerts (rules in backend tracking.py)
// the 70/30 vote, mirrors backend tracking.py: YOLO's vote is 1 for every kept track, the vision model's is the mean
// of its votes (presumed 1 until it looks); an event shows unless the vision model rejects its object
const YOLO_WEIGHT = 0.7, VLM_WEIGHT = 0.3, EVENT_CUTOFF = 0.75
const MAX_IN_FLIGHT = 1 // one at a time: each frame is sent with the previous analysis as history, which must be finished first
const MIN_GAP_MS = 6500 // Groq free tier lists 10 requests/min for this model; stay under it
// crypto.randomUUID exists only on HTTPS or localhost; the VM serves plain http, so fall back to 32 random hex chars
const newVideoId = () => typeof crypto.randomUUID === "function" ? crypto.randomUUID()
  : Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("")
const sleep = (ms: number, signal: AbortSignal) => new Promise<void>((ok, fail) => {
  const id = setTimeout(ok, ms)
  signal.addEventListener("abort", () => { clearTimeout(id); fail(signal.reason) }, { once: true })
})

interface Frame {
  t: number
  thumb: string
  status: "analysing" | "done" | "error"
  motion?: boolean // sent because it differed from the frame a few seconds before
  analysis?: FrameAnalysis
  stored?: boolean // saved to the agent's memory
  model?: string // provider/model that analysed it
  error?: string
}

// Sample frames from the uploaded video in the browser and send each one to the backend, in order.
function useFrameIndex(src: string | null, key: string | null, clip: ClipInfo | null, motionOnly: boolean, notify: (t: Omit<Toast, "id">) => void, realtime = false) {
  const notifyRef = useRef(notify)
  useEffect(() => { notifyRef.current = notify })
  // checked: sampled frames looked at so far (in motion mode most are never sent); total: frames that will be sampled
  const [run, setRun] = useState<{ src: string | null; videoId: string; frames: Frame[]; total: number; checked: number }>({ src: null, videoId: "", frames: [], total: 0, checked: 0 })
  useEffect(() => {
    if (!src || !key) return
    // a file seen before keeps its video id and earlier results, so it costs no model calls again; each mode has its own sample times
    const store = `${key}:${motionOnly ? "motion" : "all"}`
    const cache: VideoCache = readCache(store) ?? { videoId: newVideoId(), frames: {} }
    const ctl = new AbortController(), signal = ctl.signal, videoId = cache.videoId
    const save = (t: number, entry: VideoCache["frames"][string]) => { cache.frames[t] = entry; writeCache(store, cache) }
    const v = document.createElement("video")
    v.muted = true; v.preload = "auto"; v.src = src
    const seek = (s: number) => new Promise<void>((ok, fail) => { v.onseeked = () => ok(); v.onerror = () => fail(new Error("Video could not be decoded")); v.currentTime = s })
    const grab = (w: number, q: number) => {
      const c = document.createElement("canvas")
      c.width = w; c.height = Math.round((w * v.videoHeight) / v.videoWidth)
      c.getContext("2d")!.drawImage(v, 0, 0, c.width, c.height)
      return c.toDataURL("image/jpeg", q)
    }
    const update = (t: number, patch: Partial<Frame>) => setRun((r) => r.src !== src ? r : { ...r, frames: r.frames.map((f) => (f.t === t ? { ...f, ...patch } : f)) })

    v.onloadedmetadata = async () => {
      const step = motionOnly ? MOTION_STEP_S : Math.max(5, v.duration / MAX_FRAMES)
      const times = Array.from({ length: Math.floor(v.duration / step) + 1 }, (_, i) => +(i * step).toFixed(1)).filter((t) => t < v.duration)
      setRun({ src, videoId, frames: [], total: times.length, checked: 0 })
      let last = 0, onFallback = false
      let history: { t: number; analysis: FrameAnalysis }[] = []
      // backend HISTORY_FRAMES (1); analyses cached before objects had names would fail the backend's strict schema
      const remember = (t: number, analysis: FrameAnalysis) => {
        if (analysis.objects.every((o) => o.name)) history = [...history, { t, analysis }].slice(-1)
      }
      let prevPx: Uint8ClampedArray | null = null, prevImage: string | null = null, prevT = 0, sentT = -Infinity
      const say = (t: Omit<Toast, "id">) => notifyRef.current(t)
      const inflight = new Set<Promise<void>>()
      for (const t of times) {
        try {
          await seek(t)
          const image = grab(640, 0.8), px = pixels(v)
          // motion mode: send a frame only when it differs from the one 3 s before, at most once per MIN_SEND_GAP_S
          const moved = prevPx !== null && changed(prevPx, px)
          const before = moved ? { image: prevImage!, gap: +(t - prevT).toFixed(1) } : null
          prevPx = px; prevImage = image; prevT = t
          setRun((r) => r.src !== src ? r : { ...r, checked: r.checked + 1 })
          const hit = cache.frames[t]
          const send = hit ? !("skipped" in hit) : !motionOnly || t === times[0] || (moved && t - sentT >= MIN_SEND_GAP_S)
          if (!send) { if (!hit) save(t, { skipped: sentT }); continue }
          sentT = t
          const thumb = grab(320, 0.7)
          setRun((r) => r.src !== src ? r : { ...r, frames: [...r.frames, { t, thumb, status: "analysing", motion: moved && motionOnly }] })
          if (hit && !("skipped" in hit)) {
            const { stored } = await rememberFrame(videoId, t, hit.analysis, clip)
            update(t, { status: "done", analysis: hit.analysis, stored, model: `${hit.model} (cached)` })
            remember(t, hit.analysis); continue
          }
          // at most MAX_IN_FLIGHT frames at the model at once; still one start per MIN_GAP_MS
          const job: Promise<void> = (async () => {
            try {
              for (let attempt = 0; ; attempt++) {
                await sleep(Math.max(0, last + MIN_GAP_MS - Date.now()), signal)
                last = Date.now()
                // warn as soon as the backend starts skipping Groq, not when the slower fallback reply arrives
                const check = async () => {
                  const cooldown = await groqCooldown()
                  if (cooldown > 0 && !onFallback) {
                    onFallback = true
                    say({ kind: "warning", title: "Groq is rate limited", body: `OpenRouter for ~${Math.ceil(cooldown / 60)} min (slower)` })
                  }
                }
                await check()
                const poll = setInterval(check, 2000)
                try {
                  let res: Awaited<ReturnType<typeof analyzeFrame>>
                  try { res = await analyzeFrame(videoId, t, image, history, clip, signal, motionOnly ? before : null, realtime) } finally { clearInterval(poll) }
                  const { analysis, stored, model } = res
                  if (!model.startsWith("tracker/")) { // no model was called, so it says nothing about Groq
                    const fallback = !model.startsWith("groq/")
                    if (fallback && !onFallback) say({ kind: "warning", title: "Groq is rate limited", body: `Switched to ${model}` })
                    if (!fallback && onFallback) say({ kind: "success", title: "Back on Groq", body: "The rate limit has cleared." })
                    onFallback = fallback
                  }
                  update(t, { status: "done", analysis, stored, model }); remember(t, analysis)
                  if (analysis.suspicious) say({ kind: "error", title: "Alert", body: `${analysis.reason ?? "Suspicious frame"}, ${clip ? `${siteClock(clip.start, t).hms} (${mmss(t)})` : mmss(t)}${analysis.recommendation ? `. Recommended: ${analysis.recommendation}` : ""}` })
                  save(t, { analysis, model }); break
                }
                catch (e) {
                  if (!(e instanceof RateLimited) || attempt >= 2) throw e
                  say({ kind: "error", title: "Both providers are rate limited", body: "Retrying this frame in 15 s." })
                  await sleep(15000, signal)
                }
              }
            } catch (e) {
              if (!signal.aborted) update(t, { status: "error", error: e instanceof Error ? e.message : "Analysis failed" })
            }
          })().finally(() => inflight.delete(job))
          inflight.add(job)
          if (inflight.size >= MAX_IN_FLIGHT) await Promise.race(inflight)
        } catch (e) {
          if (signal.aborted) return
          update(t, { status: "error", error: e instanceof Error ? e.message : "Analysis failed" })
        }
      }
    }
    return () => { ctl.abort(); v.removeAttribute("src"); v.load() }
  }, [src, key, clip, motionOnly, realtime])
  return run.src === src ? run : { src, videoId: "", frames: [] as Frame[], total: 0, checked: 0 }
}

// The model lists objects per area ("4 cars in the front row", "2 cars by the van"), so one frame can repeat
// "car" several times. Shown as one total per colour + type; confidence is the lowest of the merged entries.
// "16 cars: 3 silver, 2 white, 5 colour unclear". One group per kind (unconfirmed ones apart); the lowest detector
// confidence and every description go in the tooltip, not the text
const PLURAL: Record<string, string> = { person: "people", bus: "buses", other: "other objects", smoke: "smoke", fire: "fires" }
function totals(objects: FrameAnalysis["objects"]) {
  const by = new Map<string, { label: string; count: number; colours: Map<string, number>; confidence: number; descriptions: string }>()
  for (const o of objects) {
    const kind = o.category + (o.seen === false ? " (unconfirmed)" : "")
    const colour = o.color?.trim().toLowerCase() || "colour unclear" // " White" and "white" are one colour
    const t = by.get(kind) ?? { label: kind, count: 0, colours: new Map(), confidence: 1, descriptions: "" }
    t.count += o.count
    t.colours.set(colour, (t.colours.get(colour) ?? 0) + o.count)
    t.confidence = Math.min(t.confidence, o.confidence)
    t.descriptions += `${t.descriptions ? "\n" : ""}${o.description}`
    by.set(kind, t)
  }
  return [...by.values()].sort((a, b) => b.count - a.count).map((t) => {
    const [cat, ...rest] = t.label.split(" ")
    const noun = (t.count === 1 ? cat : PLURAL[cat] ?? `${cat}s`) + (rest.length ? ` ${rest.join(" ")}` : "")
    const colours = [...t.colours].sort((a, b) => b[1] - a[1]).map(([c, n]) => (t.count === 1 ? c : `${n} ${c}`))
    return { key: t.label, text: `${t.count} ${noun}: ${colours.join(", ")}`,
      title: `${t.descriptions}\nLowest detector confidence: ${Math.round(t.confidence * 100)}%` }
  })
}

// Draws the tracker's boxes over the playing video. The canvas sits on the video's letterboxed picture and
// ignores the pointer, so the video controls still work.
const SAMPLE_GAP_S = 0.25 // the tracker samples every 0.2 s; a box is shown when a sample is this close in time
// alerts: object name -> video time its alert rule fired; its box is red from then on. flags: frames the vision model
// called suspicious; the whole picture is outlined red around them, as what it saw may have no box (YOLO never saw the bear)
const FLAG_SHOW_S = 2
function TrackOverlay({ video, objects, alerts, flags }: { video: React.RefObject<HTMLVideoElement | null>; objects: TrackBoxes[]; alerts: Map<string, { t: number; kind: string }>; flags: { t: number; reason: string; boxes: number[][] }[] }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    let raf = 0
    const draw = () => {
      raf = requestAnimationFrame(draw)
      const v = video.current, c = canvas.current
      if (!v || !c || !v.videoWidth) return
      const W = v.clientWidth, H = v.clientHeight, s = Math.min(W / v.videoWidth, H / v.videoHeight)
      const pw = v.videoWidth * s, ph = v.videoHeight * s, ox = (W - pw) / 2, oy = (H - ph) / 2
      if (c.width !== W || c.height !== H) { c.width = W; c.height = H }
      const g = c.getContext("2d")!
      g.clearRect(0, 0, W, H)
      g.font = "11px sans-serif"; g.lineWidth = 2
      const t = v.currentTime, placed: [number, number, number, number][] = []
      const flag = flags.find((f) => Math.abs(t - f.t) <= FLAG_SHOW_S)
      if (flag) {
        g.lineWidth = 4; g.strokeStyle = "#e5484d"; g.strokeRect(ox + 2, oy + 2, pw - 4, ph - 4)
        g.fillStyle = "#e5484d"; g.fillRect(ox + 2, oy + 2, g.measureText(flag.reason).width + 8, 16)
        g.fillStyle = "#0b1016"; g.fillText(flag.reason, ox + 6, oy + 14)
        placed.push([ox + 2, oy + 2, g.measureText(flag.reason).width + 8, 16])
        g.lineWidth = 3 // what the model saw that the detector does not track (the bear): its box as at that frame
        for (const [x, y, w, h] of flag.boxes) g.strokeRect(ox + (x - w / 2) * pw, oy + (y - h / 2) * ph, w * pw, h * ph)
      }
      for (const o of objects) {
        if (t < o.pts[0][0] - SAMPLE_GAP_S || t > o.pts[o.pts.length - 1][0] + SAMPLE_GAP_S) continue
        let lo = 0, hi = o.pts.length - 1 // binary search for the sample nearest t
        while (lo < hi) { const m = (lo + hi) >> 1; if (o.pts[m][0] < t) lo = m + 1; else hi = m }
        const p = lo > 0 && t - o.pts[lo - 1][0] < o.pts[lo][0] - t ? o.pts[lo - 1] : o.pts[lo]
        if (Math.abs(p[0] - t) > SAMPLE_GAP_S) continue
        const [, x, y, w, h] = p, alert = alerts.get(o.name), red = alert !== undefined && t >= alert.t
        const color = red ? "#e5484d" : o.cls === "person" ? "#f0b44c" : "#4aa3e0", text = red ? `${o.name} ${alert.kind}` : o.name
        const bx = ox + (x - w / 2) * pw, by = oy + (y - h / 2) * ph, bh = h * ph
        g.lineWidth = red ? 3 : 2; g.strokeStyle = color; g.strokeRect(bx, by, w * pw, bh)
        // label above the box; if that hits a label already drawn, inside its top, then below it
        const lw = g.measureText(text).width + 6
        const hits = (ly: number) => placed.some(([px, py, pw2, ph2]) => bx - 1 < px + pw2 && px < bx - 1 + lw && ly < py + ph2 && py < ly + 14)
        const ly = [by - 14, by + 1, by + bh + 1].find((y) => !hits(y)) ?? by - 14
        placed.push([bx - 1, ly, lw, 14])
        g.fillStyle = color; g.fillRect(bx - 1, ly, lw, 14)
        g.fillStyle = "#0b1016"; g.fillText(text, bx + 2, ly + 11)
      }
    }
    draw()
    return () => cancelAnimationFrame(raf)
  }, [video, objects, alerts, flags])
  return <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true" />
}

// Uploads the video once for object tracking, then polls until the event log is ready.
function useTracking(file: File | null, videoId: string, start: string | null) {
  const [job, setJob] = useState<{ videoId: string; job: TrackJob | null; error: string | null }>({ videoId: "", job: null, error: null })
  useEffect(() => {
    if (!file || !videoId) return
    const ctl = new AbortController()
    let j: TrackJob | null = null
    ;(async () => {
      try {
        j = await startTracking(videoId, file, start, ctl.signal)
        setJob({ videoId, job: j, error: null })
        while (j.status === "running") {
          await sleep(2000, ctl.signal)
          // backend down (restarting): keep polling; job gone after the restart: upload again
          const next = await trackStatus(videoId, ctl.signal).catch((e) => { if (e instanceof TypeError) return j; throw e })
          j = next ?? await startTracking(videoId, file, start, ctl.signal)
          setJob({ videoId, job: j, error: null })
        }
      } catch (e) {
        if (!ctl.signal.aborted) setJob({ videoId, job: null, error: e instanceof Error ? e.message : "Tracking failed" })
      }
    })()
    // a new upload or a switch of sampling mode changes the id: stop the old job, or the new one waits behind it
    return () => { ctl.abort(); if (j?.status === "running") void cancelTracking(videoId) }
  }, [file, videoId, start])
  return job.videoId === videoId ? job : { videoId, job: null, error: null }
}

type Turn = ChatMessage & { frames?: number[]; model?: string }

// Groq is the primary provider. Shown only where the provider changed from the previous frame or answer.
const provider = (m?: string) => m?.split("/")[0]
function ModelTag({ model, previous }: { model?: string; previous?: string }) {
  if (!model || provider(model) === provider(previous ?? "groq/")) return null
  const p = provider(model)
  if (p === "tracker") return <span className="block text-[11px] text-muted-foreground">No AI call: the tracker saw nothing move</span>
  const [text, warn] = p === "openrouter" ? [`Groq rate limited, switched to ${model}`, true]
    : p === "groq" ? [`Back on ${model}`, false]
    : [`Answered from the frame index without an AI model`, true]
  return <span className={cn("block text-[11px]", warn ? "text-warn" : "text-muted-foreground")}>{text}</span>
}

// For videos with no camera data: the user may enter what they know. Lat and long are needed to place it; the rest is optional.
const CAMERA_FIELDS = [
  ["lat", "Latitude", -90, 90], ["lon", "Longitude", -180, 180], ["height_m", "Altitude (m)", -500, 10000],
  ["heading_deg", "Heading (° from north)", 0, 360], ["tilt_deg", "Tilt (°, negative is down)", -90, 90], ["fov_deg", "Field of view (°)", 1, 180],
] as const

function CameraForm({ onSave }: { onSave: (c: Camera) => void }) {
  const save = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const d = new FormData(e.currentTarget)
    const num = (k: string) => (d.get(k) === "" ? null : Number(d.get(k)))
    onSave({
      id: "", kind: "drone", lat: num("lat")!, lon: num("lon")!, height_m: num("height_m"), heading_deg: num("heading_deg"),
      tilt_deg: num("tilt_deg"), fov_deg: num("fov_deg"), source: "Entered by you",
    })
  }
  return (
    <form onSubmit={save} className="pointer-events-auto mt-1 space-y-2">
      <p className="text-xs text-muted-foreground">This video has no position data. Optionally enter the drone&apos;s position.</p>
      <div className="grid grid-cols-2 gap-2">
        {CAMERA_FIELDS.map(([k, label, min, max]) => (
          <label key={k} className="text-xs text-muted-foreground">{label}{(k === "lat" || k === "lon") && " *"}
            <Input name={k} type="number" step="any" min={min} max={max} required={k === "lat" || k === "lon"} className="mt-0.5 h-7 text-foreground" />
          </label>
        ))}
      </div>
      <Button type="submit" size="sm" className="h-7">Show on map</Button>
    </form>
  )
}

// Questions go to the agent, which answers only from frames stored for this video.
// shortcut: only the markdown the agent actually writes (bold, code, bullets, numbered lists, headings); switch to react-markdown if it starts sending tables or links
const inline = (s: string) => s.split(/(\*\*[^*]+\*\*|`[^`]+`)/).map((p, i) =>
  p.startsWith("**") && p.endsWith("**") && p.length > 4 ? <strong key={i}>{p.slice(2, -2)}</strong>
    : p.startsWith("`") && p.endsWith("`") && p.length > 2 ? <code key={i} className="rounded bg-muted px-1">{p.slice(1, -1)}</code> : p)
function Markdown({ text }: { text: string }) {
  const blocks: React.ReactNode[] = []
  let list: { ordered: boolean; items: string[] } | null = null
  const flush = () => {
    if (!list) return
    const L = list.ordered ? "ol" : "ul"
    blocks.push(<L key={blocks.length} className={cn("space-y-0.5 pl-5", list.ordered ? "list-decimal" : "list-disc")}>{list.items.map((it, i) => <li key={i}>{inline(it)}</li>)}</L>)
    list = null
  }
  for (const line of text.split("\n")) {
    const cover = line.match(/^\s*[-*•]\s+_(.+)_\s*$/) // the coverage line, even when the model bullets it
    if (cover) { flush(); blocks.push(<p key={blocks.length} className="text-xs italic text-muted-foreground">{inline(cover[1])}</p>); continue }
    const m = line.match(/^\s*(?:([-*•])|(\d+)[.)])\s+(.*)$/)
    if (m) {
      const ordered = !m[1]
      if (list && list.ordered !== ordered) flush()
      list ??= { ordered, items: [] }
      list.items.push(m[3])
      continue
    }
    flush()
    const h = line.match(/^#{1,6}\s+(.*)$/)
    const note = line.match(/^\s*_(.+)_\s*$/) // the agent's italic coverage line
    if (h) blocks.push(<p key={blocks.length} className="font-semibold">{inline(h[1])}</p>)
    else if (note) blocks.push(<p key={blocks.length} className="text-xs italic text-muted-foreground">{inline(note[1])}</p>)
    else if (line.trim()) blocks.push(<p key={blocks.length}>{inline(line)}</p>)
  }
  flush()
  return <div className="space-y-1.5">{blocks}</div>
}

// Drag (or arrow keys) to resize the panel beside it. Values are % of the window (vw for x, vh for y), so the layout
// keeps its proportions on any screen. sign: +1 when dragging right/down grows it, -1 when it shrinks it.
function Splitter({ label, value, onChange, min, max, sign, axis = "x" }: { label: string; value: number; onChange: (v: number) => void; min: number; max: number; sign: 1 | -1; axis?: "x" | "y" }) {
  const clamp = (v: number) => Math.min(max, Math.max(min, v))
  const [less, more] = axis === "x" ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"]
  return (
    <div role="separator" aria-orientation={axis === "x" ? "vertical" : "horizontal"} aria-label={label} aria-valuenow={value} aria-valuemin={min} aria-valuemax={max} tabIndex={0}
      className={cn("relative hidden touch-none bg-border lg:block transition-colors hover:bg-primary focus-visible:bg-primary focus-visible:outline-none", axis === "x" ? "cursor-col-resize" : "cursor-row-resize")}
      onKeyDown={(e) => { const d = e.key === more ? 1 : e.key === less ? -1 : 0; if (d) { e.preventDefault(); onChange(clamp(value + sign * d)) } }}
      onPointerDown={(e) => {
        const el = e.currentTarget, p0 = axis === "x" ? e.clientX : e.clientY, v0 = value
        el.setPointerCapture(e.pointerId)
        const per = (axis === "x" ? innerWidth : innerHeight) / 100 // px in 1 vw / vh
        const move = (m: PointerEvent) => onChange(clamp(v0 + sign * ((axis === "x" ? m.clientX : m.clientY) - p0) / per))
        el.addEventListener("pointermove", move)
        el.addEventListener("pointerup", () => el.removeEventListener("pointermove", move), { once: true })
      }} />
  )
}

function Chat({ videoId, coverage, onSeek }: { videoId: string; coverage: Coverage; onSeek: (t: number) => void }) {
  const ready = coverage.analysed > 0
  const complete = coverage.total > 0 && coverage.analysed >= coverage.total
  const [turns, setTurns] = useState<Turn[]>([])
  const [text, setText] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const log = useRef<HTMLDivElement>(null)
  // keep the newest message in view
  useEffect(() => { log.current?.scrollTo({ top: log.current.scrollHeight, behavior: "smooth" }) }, [turns, busy, error])
  const send = async () => {
    const q = text.trim()
    if (!q || busy) return
    const history: Turn[] = [...turns, { role: "user", content: q }]
    setTurns(history); setText(""); setBusy(true); setError(null)
    try {
      const { answer, frames, model } = await askAgent(videoId, history.slice(-20).map(({ role, content }) => ({ role, content })), coverage)
      setTurns([...history, { role: "assistant", content: answer, frames, model }])
    } catch (e) {
      setError(e instanceof Error ? e.message : "The agent could not answer")
    } finally { setBusy(false) }
  }
  return (
    <div className="mx-4 mb-4 flex h-[min(60vh,560px)] flex-col rounded-md border bg-card lg:h-auto lg:min-h-64 lg:flex-1">
      <h2 className="border-b px-4 py-2.5 font-semibold">Ask the agent</h2>
      <div ref={log} className="min-h-0 flex-1 space-y-4 overflow-y-auto overscroll-contain px-4 py-3" aria-live="polite">
        {turns.length === 0 && <p className="text-muted-foreground">{ready ? "Ask about this video, for example: Which cars stopped, and when?" : "Questions open once the first frame is saved to memory."}</p>}
        {turns.map((m, i) => (
          <div key={i} className={cn("leading-relaxed", m.role === "user" && "border-l-2 border-primary/60 pl-3 text-muted-foreground")}>
            <span className="sr-only">{m.role === "user" ? "You:" : "Agent:"}</span>
            {m.role === "user" ? <p className="whitespace-pre-wrap">{m.content}</p> : <Markdown text={m.content} />}
            <ModelTag model={m.model} previous={turns.slice(0, i).findLast((x) => x.model)?.model} />
            {m.frames && m.frames.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {m.frames.map((t) => <Button key={t} size="sm" variant="outline" className="h-6 px-2 text-xs" onClick={() => onSeek(t)}>{mmss(t)}</Button>)}
              </div>
            )}
          </div>
        ))}
        {busy && <p className="text-muted-foreground">Searching frames</p>}
        {error && <p className="text-warn">{error}</p>}
      </div>
      <form className="flex gap-2 border-t px-4 py-3" onSubmit={(e) => { e.preventDefault(); send() }}>
        <Input value={text} onChange={(e) => setText(e.target.value)} disabled={!ready} placeholder="Ask about this video" aria-label="Question for the agent" className="h-8" />
        <Button type="submit" size="sm" disabled={!ready || busy || !text.trim()} aria-label="Send question"><Send className="size-4" /></Button>
      </form>
      {!complete && (
        <p role="status" className="flex items-start gap-2 border-t border-warn/40 bg-warn/10 px-4 py-2.5 text-sm font-medium text-warn">
          <span className="mt-1.5 size-2 shrink-0 animate-pulse rounded-full bg-warn motion-reduce:animate-none" aria-hidden />
          <span>
            Still processing the video: answers may miss what has not been analysed yet.
            {ready && <> <strong>{coverage.analysed} of {coverage.total}</strong> frames in memory so far.</>}
          </span>
        </p>
      )}
    </div>
  )
}

export function Dashboard() {
  // clip: start time and camera, known only for MEVA-named files; undefined while it is being looked up
  const [upload, setUpload] = useState<{ url: string; file: File; name: string; key: string; clip?: ClipInfo | null } | null>(null)
  const [dockTab, setDockTab] = useState<"events" | "frames">("frames")
  const [t, setT] = useState(0)
  const [filter, setFilter] = useState<Set<Label>>(new Set())
  const [flaggedOnly, setFlaggedOnly] = useState(false)
  const [skipUnchanged, setSkipUnchanged] = useState(true)
  const [realtime, setRealtime] = useState(false)
  const [from, setFrom] = useState("")
  const [to, setTo] = useState("")
  const videoRef = useRef<HTMLVideoElement>(null)
  const clip = upload?.clip ?? null
  const [toasts, setToasts] = useState<Toast[]>([])
  const toastId = useRef(0)
  const notify = (t: Omit<Toast, "id">) => setToasts((ts) => [{ ...t, id: toastId.current++ }, ...ts].slice(0, 3))
  const [manual, setManual] = useState<Camera | null>(null)
  const [widths, setWidths] = useState<[number, number]>([24.5, 29]) // vw: frame index, video + chat
  const [dock, setDock] = useState(26) // vh: captured-frames panel under the map
  const camera = clip?.camera ?? manual
  const shown = (v: number | null, unit: string) => (v === null ? "not given" : `${v}${unit}`)
  const { frames, total, checked, videoId } = useFrameIndex(upload && upload.clip !== undefined ? upload.url : null, upload?.key ?? null, clip, skipUnchanged, notify, realtime)
  const tracking = useTracking(upload && upload.clip !== undefined && !realtime ? upload.file : null, videoId, clip?.start ?? null)
  const at = (s: number) => (clip ? `${siteClock(clip.start, s).hms} (${mmss(s)})` : mmss(s))
  const events = tracking.job?.events
  // events whose tracker confidence and vision-model votes agree enough; one with no votes yet is held back
  const shownEvents = useMemo(() => {
    const votes = new Map<string, number[]>()
    for (const f of frames) for (const o of f.analysis?.objects ?? []) if (o.name && typeof o.vote === "number") votes.set(o.name, [...(votes.get(o.name) ?? []), o.vote])
    const score = (name: string) => {
      const v = votes.get(name)
      return YOLO_WEIGHT + VLM_WEIGHT * (v ? v.reduce((a, b) => a + b, 0) / v.length : 1)
    }
    return (events ?? []).flatMap((e): (TrackEvent & { score: number | null })[] => {
      if (e.kind === "in_view") {
        const names = Object.keys(e.subjects ?? {}).filter((n) => score(n) >= EVENT_CUTOFF)
        return names.length ? [{ ...e, text: `In view at the start: ${names.join(", ")}`, score: null }] : []
      }
      const s = e.subject ? score(e.subject) : null
      return s !== null && s >= EVENT_CUTOFF ? [{ ...e, score: s }] : []
    })
  }, [events, frames])
  // Real-Time mode has no tracker, so its events are the vision model's own: what each analysed frame says is
  // happening (its first sentence), and its alerts in red
  const listed = useMemo(() => realtime
    ? frames.filter((f) => f.status === "done" && f.analysis).flatMap((f) => [
        ...(f.analysis!.events ?? []).map((e) => ({ t: f.t, alert: ALERT_KINDS.has(e.kind), score: null as number | null, text: e.text })),
        ...(f.analysis!.suspicious ? [{ t: f.t, alert: true, score: null as number | null, text: `Alert: ${f.analysis!.reason ?? "suspicious frame"}${f.analysis!.recommendation ? `. Recommended: ${f.analysis!.recommendation}` : ""}` }] : [])])
    : shownEvents.map((e) => ({ t: e.t, alert: ALERT_KINDS.has(e.kind), score: e.score, text: e.text })), [realtime, frames, shownEvents])
  const heldBack = (events ?? []).filter((e) => e.kind !== "in_view").length - shownEvents.filter((e) => e.kind !== "in_view").length
  const alerts = useMemo(() => new Map(shownEvents.filter((e) => ALERT_KINDS.has(e.kind) && e.subject)
    .map((e) => [e.subject!, { t: e.t, kind: e.kind }])), [shownEvents])
  const flags = useMemo(() => frames.filter((f) => f.analysis?.suspicious)
    .map((f) => ({ t: f.t, reason: f.analysis!.reason ?? "Suspicious frame",
      boxes: f.analysis!.objects.flatMap((o) => (o.box?.length === 4 ? [o.box] : [])) })), [frames])
  const alerted = useRef(new Set<string>())
  useEffect(() => { alerted.current = new Set() }, [videoId])
  useEffect(() => {
    for (const e of shownEvents) {
      const key = `${e.kind}:${e.subject}:${e.t}`
      if (!ALERT_KINDS.has(e.kind) || alerted.current.has(key)) continue
      alerted.current.add(key)
      notify({ kind: "error", title: "Alert", body: `${e.text}, ${at(e.t)}` })
    }
  }, [shownEvents]) // eslint-disable-line react-hooks/exhaustive-deps -- notify and at change every render; only new events matter

  const done = frames.filter((f) => f.status === "done")
  // once tracking is done, each frame lists the final tracker's objects at its time (as backend detections() does),
  // with the vision model's colour and description by name: a frame analysed mid-tracking froze an early count
  const objectsAt = (f: Frame): FrameAnalysis["objects"] => {
    const objs = f.analysis?.objects ?? []
    const boxes = tracking.job?.status === "done" ? tracking.job.boxes ?? [] : null
    if (!boxes || realtime) return objs
    const said = new Map(objs.filter((o) => o.name).map((o) => [o.name!, o]))
    const tracked = boxes.filter((b) => b.pts.length && b.pts[0][0] - 1 <= f.t && f.t <= b.pts[b.pts.length - 1][0] + 1)
      .map((b) => said.get(b.name) ?? { category: (ANIMAL_CLASSES.has(b.cls) ? "animal" : b.cls) as Label, count: 1, color: null,
        description: "not described by the model", confidence: b.conf, name: b.name })
    const names = new Set(tracked.map((o) => o.name))
    return [...tracked, ...objs.filter((o) => !o.name?.includes("#") && !names.has(o.name))]
  }
  const flagged = done.filter((f) => f.analysis!.suspicious)
  const labels = useMemo(() => [...new Set(done.flatMap((f) => f.analysis!.objects.map((o) => o.category)))].sort(), [done])
  const toSec = (s: string) => { const [m, sec] = s.split(":").map(Number); return s ? (sec === undefined ? m : m * 60 + sec) : NaN }
  const rows = frames.filter((f) => {
    const a = toSec(from), b = toSec(to)
    if (!isNaN(a) && f.t < a) return false
    if (!isNaN(b) && f.t > b) return false
    if (flaggedOnly && !f.analysis?.suspicious) return false
    return [...filter].every((l) => f.analysis?.objects.some((o) => o.category === l))
  })
  const seek = (s: number) => { setT(s); if (videoRef.current) videoRef.current.currentTime = s }
  const busy = frames.some((f) => f.status === "analysing") || (total > 0 && checked < total)

  // A fresh start: a new video id (so new tracking, events and agent memory; the old tracking job is stopped)
  // and no saved frame analyses in either sampling mode; a fresh blob URL restarts sampling.
  const clearCache = () => {
    if (!upload) return
    for (const mode of ["motion", "all"]) {
      const store = `${upload.key}:${mode}`, cache = readCache(store)
      if (cache) void cancelTracking(cache.videoId)
      writeCache(store, { videoId: newVideoId(), frames: {} })
    }
    URL.revokeObjectURL(upload.url)
    setUpload({ ...upload, url: URL.createObjectURL(upload.file) })
    setT(0)
  }

  const uploadButton = (
    <Button size="sm" asChild>
      <label className="cursor-pointer">
        <Upload className="size-4" /> Upload video
        <input type="file" accept="video/*" className="sr-only" onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) {
            if (upload) URL.revokeObjectURL(upload.url)
            const next = { url: URL.createObjectURL(f), file: f, name: f.name, key: cacheKey(f) }
            setUpload(next); setT(0); setManual(null)
            getClip(f.name).catch(() => null).then((c) => setUpload((u) => (u?.url === next.url ? { ...u, clip: c } : u)))
          }
          e.target.value = ""
        }} />
      </label>
    </Button>
  )

  return (
    <div className="flex h-dvh flex-col overflow-y-auto text-sm lg:grid lg:grid-rows-[48px_minmax(0,1fr)] lg:overflow-hidden"
      style={{ gridTemplateColumns: `max(240px, ${widths[0]}vw) 5px minmax(0,1fr) 5px max(320px, ${widths[1]}vw)` }}>
      <header className="col-span-5 flex h-12 shrink-0 items-center gap-4 border-b bg-card px-4 lg:h-auto lg:gap-6">
        <span className="font-semibold">Dockwatch</span>
        <span className="min-w-0 truncate text-muted-foreground" aria-live="polite">
          {!upload ? "No video loaded" : total === 0 ? "Reading video" : skipUnchanged
            ? `${busy ? "Watching" : "Watched"} ${checked} of ${total} frames (every ${MOTION_STEP_S} s), ${frames.length} sent to the model on motion`
            : busy ? `Analysing frame ${Math.min(frames.length, total)} of ${total}` : `Indexed ${done.length} of ${total} frames`}
        </span>
        <div className="ml-auto">{uploadButton}</div>
      </header>

      {/* left: frame index */}
      <ScrollArea className={cn("order-2 shrink-0 lg:order-none", fill)}>
        <div className="px-4 pb-2 pt-4">
          <h1 className="text-base font-semibold">Frame index</h1>
          <p className="text-muted-foreground">{done.length} analysed, {flagged.length} flagged by the model</p>
        </div>
        {frames.length > 0 && (
          <div className="space-y-2 px-4 pb-3">
            {labels.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {labels.map((l) => (
                  <Button key={l} size="sm" variant={filter.has(l) ? "default" : "outline"} aria-pressed={filter.has(l)} className="h-7 rounded-full"
                    onClick={() => setFilter((s) => { const n = new Set(s); if (n.has(l)) n.delete(l); else n.add(l); return n })}>{l}</Button>
                ))}
              </div>
            )}
            <div className="flex items-center gap-2 text-muted-foreground">
              <Input value={from} onChange={(e) => setFrom(e.target.value)} placeholder="From 0:00" aria-label="From time (m:ss)" className="h-7" />
              to
              <Input value={to} onChange={(e) => setTo(e.target.value)} placeholder="To m:ss" aria-label="To time (m:ss)" className="h-7" />
            </div>
            <label className="flex items-center gap-2 text-muted-foreground"><Switch checked={flaggedOnly} onCheckedChange={setFlaggedOnly} /> Flagged Events Only</label>
            <label className="flex items-center gap-2 text-muted-foreground" title="Watches a frame every 3 s in the browser and sends one to the model only when something moved. Far fewer calls; a small or slow change can be missed.">
              <Switch checked={skipUnchanged} onCheckedChange={setSkipUnchanged} /> Send only frames with motion (experimental)
            </label>
            <label className="flex items-center gap-2 text-muted-foreground" title="Skips YOLO tracking: each frame goes straight to the vision model. Faster first answers, but no tracker IDs, no events (arrived, left, loitering) and less exact counts.">
              <Switch checked={realtime} onCheckedChange={setRealtime} /> Real-Time mode (experimental)
            </label>
            <div className="flex items-center justify-between gap-2">
              <p className="text-xs text-muted-foreground">{rows.length} of {frames.length} frames</p>
              {upload && (
                <Button size="sm" variant="outline" className="h-7 text-xs" onClick={clearCache}
                  title="Start this video over: forget its frame descriptions, events and tracking, then analyse and track it again.">
                  Clear cache
                </Button>
              )}
            </div>
          </div>
        )}
        <ul className="border-t">
          {rows.map((f) => (
            <li key={f.t}>
              <button onClick={() => seek(f.t)} className={cn("flex w-full gap-3 border-b border-l-2 py-3 pl-[14px] pr-4 text-left hover:bg-accent", Math.abs(f.t - t) < 1 ? "border-l-primary bg-accent" : f.analysis?.suspicious ? "border-l-destructive" : f.status === "error" ? "border-l-warn" : "border-l-transparent")}>
                {/* eslint-disable-next-line @next/next/no-img-element -- data-URL frame captured in the browser; nothing for next/image to optimise */}
                <img src={f.thumb} alt="" className="mt-0.5 aspect-video w-20 shrink-0 self-start rounded-sm object-cover" />
                <span className="min-w-0 flex-1 space-y-1">
                  <span className="flex justify-between text-xs text-muted-foreground"><span>{at(f.t)}</span><span>{f.status === "analysing" ? "Analysing" : f.status === "error" ? "Failed" : f.motion ? "Motion" : ""}</span></span>
                  {f.analysis && <span className="block leading-snug">{f.analysis.description}</span>}
                  {f.analysis?.suspicious && f.analysis.reason && <span className="block text-xs text-destructive">{f.analysis.reason}</span>}
                    {f.analysis?.suspicious && f.analysis.recommendation && <span className="block text-xs">Recommended: {f.analysis.recommendation}</span>}
                  {f.error && <span className="block text-xs text-warn">{f.error}</span>}
                  <ModelTag model={f.model} previous={frames.slice(0, frames.indexOf(f)).findLast((x) => x.model && provider(x.model) !== "tracker")?.model} />
                  {f.stored === false && <span className="block text-xs text-warn">Not saved to memory, so the agent cannot use this frame</span>}
                  {f.analysis && objectsAt(f).length > 0 && (
                    <span className="block text-xs text-muted-foreground">
                      {totals(objectsAt(f)).map((o, i) => (
                        <span key={o.key} title={o.title}>{i > 0 && " · "}{o.text}</span>
                      ))}
                    </span>
                  )}
                </span>
              </button>
            </li>
          ))}
          {upload && frames.length > 0 && rows.length === 0 && <li className="px-4 py-3 text-muted-foreground">No frames match. Clear a filter or widen the time range.</li>}
          {!upload && <li className="px-4 py-3 text-muted-foreground">Upload a drone video. Frames are sampled in your browser and each one is described by the vision model.</li>}
        </ul>
      </ScrollArea>

      {/* centre: map */}
      <Splitter label="Resize frame index" value={widths[0]} onChange={(v) => setWidths(([, r]) => [v, r])} min={15} max={40} sign={1} />

      <div className="order-3 flex shrink-0 flex-col lg:order-none lg:grid lg:min-h-0" style={{ gridTemplateRows: `minmax(0,1fr) 5px max(120px, ${dock}vh)` }}>
      <section className="relative h-[55vh] min-h-0 lg:h-auto" aria-label="Map">
        <MapView camera={camera} />
        <div className="pointer-events-none absolute left-3 top-3 z-[500] max-w-md rounded-md bg-background/85 px-3 py-2">
          {camera ? (
            <>
              <p><span className="font-semibold">Drone {camera.id}</span> <span className="text-muted-foreground">{camera.kind}{clip && `, ${clip.site} site`}</span></p>
              <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-3 text-xs">
                <dt className="text-muted-foreground">Lat, long</dt><dd>{camera.lat.toFixed(6)}, {camera.lon.toFixed(6)}</dd>
                <dt className="text-muted-foreground">Altitude</dt><dd>{shown(camera.height_m, " m above ground")}</dd>
                <dt className="text-muted-foreground">Facing</dt><dd>{shown(camera.heading_deg, "° from north")}, tilt {shown(camera.tilt_deg, "°")}, view {shown(camera.fov_deg, "°")}</dd>
              </dl>
              <p className="mt-1 text-[11px] text-muted-foreground">{camera.source}</p>
              {manual && <Button size="sm" variant="outline" className="pointer-events-auto mt-1 h-6 text-xs" onClick={() => setManual(null)}>Edit position</Button>}
            </>
          ) : (
            <>
              <p><span className="font-semibold">Map</span> <span className="text-muted-foreground">{!upload ? "Upload a video to see where its camera is" : upload.clip === undefined ? "Looking up camera position" : ""}</span></p>
              {upload && upload.clip !== undefined && <CameraForm onSave={setManual} />}
            </>
          )}
        </div>
      </section>

      <Splitter label="Resize captured frames panel" value={dock} onChange={setDock} min={12} max={60} sign={-1} axis="y" />

      {/* bottom of the centre column: captured frames, docked like a terminal */}
      <section className="flex max-h-[60vh] min-h-0 flex-col bg-card lg:max-h-none" aria-label="Captured frames">
        <div className="flex items-center gap-1 border-b px-2" role="tablist" aria-label="Bottom panel">
          {([["frames", "Captured frames"], ["events", "Events"]] as const).map(([id, label]) => (
            <button key={id} role="tab" aria-selected={dockTab === id} onClick={() => setDockTab(id)}
              className={cn("flex items-center gap-1.5 border-b-2 px-2 py-2 font-semibold", dockTab === id ? "border-primary text-foreground" : "border-transparent text-muted-foreground hover:text-foreground")}>
              {label}
              {id === "events" && listed.length > 0 && (
                <span className="rounded-full bg-primary px-1.5 text-[11px] leading-4 text-primary-foreground" aria-label={`${listed.length} events`}>
                  {listed.length}
                </span>
              )}
            </button>
          ))}
          <span className="ml-auto px-2 text-xs text-muted-foreground">
            {dockTab === "frames"
              ? total > 0 && (skipUnchanged ? `${frames.length} sent` : `${frames.length} of ${total} captured`)
              : realtime ? `${listed.length} from the vision model` : tracking.error ? "" : tracking.job?.status === "running" ? `Tracking ${Math.round(tracking.job.progress * 100)}%`
              : tracking.job?.status === "done" ? `${shownEvents.length} events` : ""}
          </span>
        </div>
        {dockTab === "events" && (
          <ol className="min-h-0 flex-1 overflow-y-auto overscroll-contain py-1" aria-label="Events">
            {listed.map((e, i) => (
              <li key={i}>
                <button onClick={() => seek(e.t)} className="flex w-full gap-4 px-4 py-1.5 text-left hover:bg-accent">
                  <span className="w-28 shrink-0 text-muted-foreground">{at(e.t)}</span>
                  <span className={cn(e.alert && "text-destructive")}>{e.text}</span>
                  {e.score !== null && <span className="text-xs text-muted-foreground">{Math.round(e.score * 100)}%</span>}
                </button>
              </li>
            ))}
            {!upload && <li className="px-4 py-2 text-muted-foreground">Upload a video. An object detector tracks every person and vehicle and lists when each arrives, leaves or loiters.</li>}
            {upload && realtime && <li className="px-4 py-2 text-muted-foreground">Real-Time mode: no object tracker, so these are what the vision model saw in each analysed frame. Turn it off for tracked arrivals, departures and loitering.</li>}
            {upload && !realtime && !tracking.job && !tracking.error && <li className="px-4 py-2 text-muted-foreground">Uploading the video for tracking</li>}
            {!realtime && tracking.job?.status === "running" && <li className="px-4 py-2 text-muted-foreground">Tracking people and vehicles. Events appear as they are found; the tracker reads about 1.5 s of video per second, so it soon runs ahead of playback.</li>}
            {heldBack > 0 && <li className="px-4 py-2 text-muted-foreground">{heldBack} {heldBack === 1 ? "event" : "events"} hidden: the vision model rejected the object</li>}
            {tracking.job?.status === "done" && shownEvents.length === 0 && heldBack === 0 && <li className="px-4 py-2 text-muted-foreground">No people or vehicles arrived, left or loitered.</li>}
            {(tracking.error || tracking.job?.status === "error") && <li className="px-4 py-2 text-warn">Tracking failed: {tracking.error ?? tracking.job?.error}</li>}
          </ol>
        )}
        <div hidden={dockTab !== "frames"} className="grid min-h-0 flex-1 auto-rows-min grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-3 overflow-y-auto overscroll-contain p-3">
          {frames.map((f) => (
            <button key={f.t} onClick={() => seek(f.t)} className="text-left">
              <span className={cn("relative block overflow-hidden rounded-md border-2", Math.abs(f.t - t) < 1 ? "border-primary" : f.analysis?.suspicious ? "border-destructive" : "border-transparent")}>
                {/* eslint-disable-next-line @next/next/no-img-element -- data-URL frame captured in the browser; nothing for next/image to optimise */}
                <img src={f.thumb} alt={f.analysis?.description ?? `Frame at ${mmss(f.t)}`} className="w-full" />
                {f.status === "analysing" && <span className="absolute inset-x-0 bottom-0 bg-black/60 px-2 py-0.5 text-[11px]">Analysing</span>}
              </span>
              <span className="mt-1 block text-xs text-muted-foreground">{at(f.t)}</span>
            </button>
          ))}
          {upload && checked < total && <div className="grid aspect-video place-items-center rounded-md border border-dashed text-xs text-muted-foreground">Capturing</div>}
          {!upload && <p className="col-span-full text-muted-foreground">Frames appear here as the video is sampled.</p>}
        </div>
      </section>
      </div>

      <Splitter label="Resize video and agent panel" value={widths[1]} onChange={(v) => setWidths(([l]) => [l, v])} min={20} max={45} sign={-1} />

      {/* right: video on top, agent chat fills the rest; only the chat log scrolls (the column scrolls only if the window is too short) */}
      <div className="order-1 flex shrink-0 flex-col border-b lg:order-none lg:min-h-0 lg:overflow-y-auto lg:border-b-0" aria-label="Video and agent">
        <div className="flex items-baseline gap-3 px-4 pb-2 pt-4">
          <h2 className="font-semibold">Media playback</h2>
          {upload && <span className="truncate text-xs text-muted-foreground">{upload.name}</span>}
        </div>
        <div className="mx-4 grid aspect-video place-items-center overflow-hidden rounded-md bg-black">
          {upload
            ? <div className="relative h-full w-full bg-black">
                {/* nofullscreen: the player's own fullscreen shows the video alone, without the box canvas; ours takes both */}
                <video key={upload.url} ref={videoRef} src={upload.url} controls controlsList="nofullscreen" muted playsInline className="h-full w-full object-contain" onTimeUpdate={(e) => setT(e.currentTarget.currentTime)} />
                <TrackOverlay video={videoRef} objects={realtime ? NO_BOXES : tracking.job?.boxes ?? NO_BOXES} alerts={alerts} flags={flags} />
                <Button size="icon" variant="secondary" className="absolute right-2 top-2 size-8 opacity-80 hover:opacity-100" aria-label="Full screen (Esc to exit)" title="Full screen (Esc to exit)"
                  onClick={(e) => document.fullscreenElement ? void document.exitFullscreen() : void e.currentTarget.parentElement!.requestFullscreen()}>
                  <Maximize className="size-4" />
                </Button>
              </div>
            : <div className="space-y-3 p-6 text-center"><p className="text-muted-foreground">No video loaded</p>{uploadButton}</div>}
        </div>
        {upload && (
          <p className="mx-4 mb-4 mt-2 flex justify-between text-xs text-muted-foreground" aria-live="off">
            {clip ? <span>Site time <span className="text-foreground">{siteClock(clip.start, t).hms}</span> {clip.start.slice(0, 10)}, UTC{clip.start.slice(-6)}</span> : <span>Site time unknown for this video</span>}
            <span>Video {mmss(t)}</span>
          </p>
        )}

        {upload && (
          <Chat key={videoId} videoId={videoId} onSeek={seek} coverage={{
            // a frame not sent (no motion) counts as covered: it looked the same as one the agent has
            analysed: checked - frames.filter((f) => !f.stored).length, total,
            missing: frames.filter((f) => !f.stored).map((f) => f.t).slice(0, 60),
          }} />
        )}

      </div>
      <ToastStack toasts={toasts} onDismiss={(id) => setToasts((ts) => ts.filter((t) => t.id !== id))} />
    </div>
  )
}
