"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import dynamic from "next/dynamic"
import { Send, Upload } from "lucide-react"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { cn } from "@/lib/utils"
import { ToastStack, type Toast } from "./ToastStack"
import "./ToastStack.css"
import { MIN_SEND_GAP_S, MOTION_STEP_S, cacheKey, changed, pixels, readCache, writeCache, type VideoCache } from "./frameCache"
import { RateLimited, analyzeFrame, askAgent, getClip, groqCooldown, rememberFrame, mmss, siteClock, type Camera, type ChatMessage, type ClipInfo, type Coverage, type FrameAnalysis, type Label } from "./api"

// Leaflet reads window on import, so the map renders only in the browser.
const MapView = dynamic(() => import("./MapView").then((m) => m.MapView), { ssr: false, loading: () => <div className="h-full w-full bg-card" /> })

const fill = "[&>[data-radix-scroll-area-viewport]>div]:!block" // stop Radix ScrollArea growing to content width
const MAX_FRAMES = 30
const MIN_GAP_MS = 6500 // Groq free tier lists 10 requests/min for this model; stay under it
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
function useFrameIndex(src: string | null, key: string | null, clip: ClipInfo | null, motionOnly: boolean, notify: (t: Omit<Toast, "id">) => void) {
  const notifyRef = useRef(notify)
  useEffect(() => { notifyRef.current = notify })
  // checked: sampled frames looked at so far (in motion mode most are never sent); total: frames that will be sampled
  const [run, setRun] = useState<{ src: string | null; videoId: string; frames: Frame[]; total: number; checked: number }>({ src: null, videoId: "", frames: [], total: 0, checked: 0 })
  useEffect(() => {
    if (!src || !key) return
    // a file seen before keeps its video id and earlier results, so it costs no model calls again; each mode has its own sample times
    const store = `${key}:${motionOnly ? "motion" : "all"}`
    const cache: VideoCache = readCache(store) ?? { videoId: crypto.randomUUID(), frames: {} }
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
      let last = 0, previous: string | null = null, onFallback = false
      let prevPx: Uint8ClampedArray | null = null, prevImage: string | null = null, prevT = 0, sentT = -Infinity
      const say = (t: Omit<Toast, "id">) => notifyRef.current(t)
      for (const t of times) {
        try {
          await seek(t)
          const image = grab(960, 0.8), px = pixels(v)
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
            previous = hit.analysis.description; continue
          }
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
              try { res = await analyzeFrame(videoId, t, image, previous, clip, signal, motionOnly ? before : null) } finally { clearInterval(poll) }
              const { analysis, stored, model } = res
              const fallback = model.startsWith("openrouter/")
              if (fallback && !onFallback) say({ kind: "warning", title: "Groq is rate limited", body: `Switched to ${model.slice(11)}` })
              if (!fallback && onFallback) say({ kind: "success", title: "Back on Groq", body: "The rate limit has cleared." })
              onFallback = fallback
              update(t, { status: "done", analysis, stored, model }); previous = analysis.description
              save(t, { analysis, model }); break
            }
            catch (e) {
              if (!(e instanceof RateLimited) || attempt >= 2) throw e
              say({ kind: "error", title: "Both providers are rate limited", body: "Retrying this frame in 15 s." })
              await sleep(15000, signal)
            }
          }
        } catch (e) {
          if (signal.aborted) return
          update(t, { status: "error", error: e instanceof Error ? e.message : "Analysis failed" })
        }
      }
    }
    return () => { ctl.abort(); v.removeAttribute("src"); v.load() }
  }, [src, key, clip, motionOnly])
  return run.src === src ? run : { src, videoId: "", frames: [] as Frame[], total: 0, checked: 0 }
}

type Turn = ChatMessage & { frames?: number[]; model?: string }

// Groq is the primary provider. Shown only where the provider changed from the previous frame or answer.
const provider = (m?: string) => m?.split("/")[0]
function ModelTag({ model, previous }: { model?: string; previous?: string }) {
  if (!model || provider(model) === provider(previous ?? "groq/")) return null
  const p = provider(model)
  const [text, warn] = p === "openrouter" ? [`Groq rate limited, switched to ${model}`, true]
    : p === "groq" ? [`Back on ${model}`, false]
    : [`Answered from the frame index without an AI model`, true]
  return <span className={cn("block text-[11px]", warn ? "text-[hsl(var(--warn))]" : "text-muted-foreground")}>{text}</span>
}

// For videos with no camera data: the user may enter what they know. Lat and long are needed to place it; the rest is optional.
const CAMERA_FIELDS = [
  ["lat", "Latitude", -90, 90], ["lon", "Longitude", -180, 180], ["height_m", "Height (m)", -500, 10000],
  ["heading_deg", "Heading (° from north)", 0, 360], ["tilt_deg", "Tilt (°, negative is down)", -90, 90], ["fov_deg", "Field of view (°)", 1, 180],
] as const

function CameraForm({ onSave }: { onSave: (c: Camera) => void }) {
  const save = (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    const d = new FormData(e.currentTarget)
    const num = (k: string) => (d.get(k) === "" ? null : Number(d.get(k)))
    onSave({
      id: "", kind: "camera", lat: num("lat")!, lon: num("lon")!, height_m: num("height_m"), heading_deg: num("heading_deg"),
      tilt_deg: num("tilt_deg"), fov_deg: num("fov_deg"), source: "Entered by you",
    })
  }
  return (
    <form onSubmit={save} className="pointer-events-auto mt-1 space-y-2">
      <p className="text-xs text-muted-foreground">This video has no position data. Optionally enter what you know about the camera.</p>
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
function Chat({ videoId, coverage, onSeek }: { videoId: string; coverage: Coverage; onSeek: (t: number) => void }) {
  const ready = coverage.analysed > 0
  const complete = coverage.total > 0 && coverage.analysed >= coverage.total
  const [turns, setTurns] = useState<Turn[]>([])
  const [text, setText] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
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
    <div className="mx-4 rounded-md border">
      <div className="max-h-72 space-y-3 overflow-y-auto p-3" aria-live="polite">
        {turns.length === 0 && <p className="text-muted-foreground">{ready ? "Ask about this video, for example: Which cars stopped, and when?" : "Questions open once the first frame is saved to memory."}</p>}
        {turns.map((m, i) => (
          <div key={i} className={cn("leading-snug", m.role === "user" ? "text-muted-foreground" : "")}>
            <span className="sr-only">{m.role === "user" ? "You:" : "Agent:"}</span>
            <p className="whitespace-pre-wrap">{m.content}</p>
            <ModelTag model={m.model} previous={turns.slice(0, i).findLast((x) => x.model)?.model} />
            {m.frames && m.frames.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {m.frames.map((t) => <Button key={t} size="sm" variant="outline" className="h-6 px-2 text-xs" onClick={() => onSeek(t)}>{mmss(t)}</Button>)}
              </div>
            )}
          </div>
        ))}
        {busy && <p className="text-muted-foreground">Searching frames</p>}
        {error && <p className="text-[hsl(var(--warn))]">{error}</p>}
      </div>
      <form className="flex gap-2 border-t p-2" onSubmit={(e) => { e.preventDefault(); send() }}>
        <Input value={text} onChange={(e) => setText(e.target.value)} disabled={!ready} placeholder="Ask about this video" aria-label="Question for the agent" className="h-8" />
        <Button type="submit" size="sm" disabled={!ready || busy || !text.trim()} aria-label="Send question"><Send className="size-4" /></Button>
      </form>
      {!complete && (
        <p className="border-t px-3 py-2 text-xs text-muted-foreground">
          Please wait for whole video to be processed so the Agent can answer with confidence on correct information.
          {ready && ` ${coverage.analysed} of ${coverage.total} frames in memory so far.`}
        </p>
      )}
    </div>
  )
}

export function Dashboard() {
  // clip: start time and camera, known only for MEVA-named files; undefined while it is being looked up
  const [upload, setUpload] = useState<{ url: string; name: string; key: string; clip?: ClipInfo | null } | null>(null)
  const [t, setT] = useState(0)
  const [filter, setFilter] = useState<Set<Label>>(new Set())
  const [flaggedOnly, setFlaggedOnly] = useState(false)
  const [skipUnchanged, setSkipUnchanged] = useState(true)
  const [from, setFrom] = useState("")
  const [to, setTo] = useState("")
  const videoRef = useRef<HTMLVideoElement>(null)
  const clip = upload?.clip ?? null
  const [toasts, setToasts] = useState<Toast[]>([])
  const toastId = useRef(0)
  const notify = (t: Omit<Toast, "id">) => setToasts((ts) => [{ ...t, id: toastId.current++ }, ...ts].slice(0, 3))
  const [manual, setManual] = useState<Camera | null>(null)
  const camera = clip?.camera ?? manual
  const shown = (v: number | null, unit: string) => (v === null ? "not given" : `${v}${unit}`)
  const { frames, total, checked, videoId } = useFrameIndex(upload && upload.clip !== undefined ? upload.url : null, upload?.key ?? null, clip, skipUnchanged, notify)
  const at = (s: number) => (clip ? `${siteClock(clip.start, s).hms} (${mmss(s)})` : mmss(s))

  const done = frames.filter((f) => f.status === "done")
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

  const uploadButton = (
    <Button size="sm" asChild>
      <label className="cursor-pointer">
        <Upload className="size-4" /> Upload video
        <input type="file" accept="video/*" className="sr-only" onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) {
            if (upload) URL.revokeObjectURL(upload.url)
            const next = { url: URL.createObjectURL(f), name: f.name, key: cacheKey(f) }
            setUpload(next); setT(0); setManual(null)
            getClip(f.name).catch(() => null).then((c) => setUpload((u) => (u?.url === next.url ? { ...u, clip: c } : u)))
          }
          e.target.value = ""
        }} />
      </label>
    </Button>
  )

  return (
    <div className="grid h-screen grid-cols-[340px_minmax(0,1fr)_440px] grid-rows-[48px_minmax(0,1fr)] text-sm">
      <header className="col-span-3 flex items-center gap-6 border-b bg-card px-4">
        <span className="font-semibold">Dockwatch</span>
        <span className="text-muted-foreground" aria-live="polite">
          {!upload ? "No video loaded" : total === 0 ? "Reading video" : skipUnchanged
            ? `${busy ? "Watching" : "Watched"} ${checked} of ${total} frames (every ${MOTION_STEP_S} s), ${frames.length} sent to the model on motion`
            : busy ? `Analysing frame ${Math.min(frames.length, total)} of ${total}` : `Indexed ${done.length} of ${total} frames`}
        </span>
        <div className="ml-auto">{uploadButton}</div>
      </header>

      {/* left: frame index */}
      <ScrollArea className={cn("border-r", fill)}>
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
            <label className="flex items-center gap-2 text-muted-foreground"><Switch checked={flaggedOnly} onCheckedChange={setFlaggedOnly} /> Flagged only</label>
            <label className="flex items-center gap-2 text-muted-foreground" title="Watches a frame every 3 s in the browser and sends one to the model only when something moved. Far fewer calls; a small or slow change can be missed.">
              <Switch checked={skipUnchanged} onCheckedChange={setSkipUnchanged} /> Send only frames with motion (experimental)
            </label>
            <p className="text-xs text-muted-foreground">{rows.length} of {frames.length} frames</p>
          </div>
        )}
        <ul className="space-y-2 px-3 pb-4">
          {rows.map((f) => (
            <li key={f.t}>
              <button onClick={() => seek(f.t)} className={cn("flex w-full overflow-hidden rounded-md border bg-card text-left hover:bg-secondary", Math.abs(f.t - t) < 1 && "border-primary")}>
                <span className={cn("w-1 shrink-0", f.analysis?.suspicious ? "bg-destructive" : f.status === "error" ? "bg-[hsl(var(--warn))]" : "bg-transparent")} />
                <span className="flex-1 space-y-1 px-3 py-2.5">
                  <span className="flex justify-between text-xs text-muted-foreground"><span>{at(f.t)}</span><span>{f.status === "analysing" ? "Analysing" : f.status === "error" ? "Failed" : f.motion ? "Motion" : ""}</span></span>
                  {f.analysis && <span className="block leading-snug">{f.analysis.description}</span>}
                  {f.analysis?.suspicious && f.analysis.reason && <span className="block text-xs text-destructive">{f.analysis.reason}</span>}
                  {f.error && <span className="block text-xs text-[hsl(var(--warn))]">{f.error}</span>}
                  <ModelTag model={f.model} previous={frames.slice(0, frames.indexOf(f)).findLast((x) => x.model)?.model} />
                  {f.stored === false && <span className="block text-xs text-[hsl(var(--warn))]">Not saved to memory, so the agent cannot use this frame</span>}
                  {f.analysis && f.analysis.objects.length > 0 && (
                    <span className="flex flex-wrap gap-1">
                      {f.analysis.objects.map((o, i) => (
                        <span key={i} title={o.description} className="rounded-sm bg-secondary px-1.5 text-xs">
                          {o.count > 1 && `${o.count} `}{[o.color, o.category].filter(Boolean).join(" ")} {Math.round(o.confidence * 100)}%
                        </span>
                      ))}
                    </span>
                  )}
                </span>
              </button>
            </li>
          ))}
          {upload && frames.length > 0 && rows.length === 0 && <li className="px-1 text-muted-foreground">No frames match. Clear a filter or widen the time range.</li>}
          {!upload && <li className="px-1 text-muted-foreground">Upload a drone video. Frames are sampled in your browser and each one is described by the vision model.</li>}
        </ul>
      </ScrollArea>

      {/* centre: map */}
      <section className="relative min-h-0 border-r" aria-label="Map">
        <MapView camera={camera} />
        <div className="pointer-events-none absolute left-3 top-3 z-[500] max-w-md rounded-md bg-background/85 px-3 py-2">
          {camera ? (
            <>
              <p><span className="font-semibold">Camera {camera.id}</span> <span className="text-muted-foreground">{camera.kind}{clip && `, ${clip.site} site`}</span></p>
              <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-3 text-xs">
                <dt className="text-muted-foreground">Lat, long</dt><dd>{camera.lat.toFixed(6)}, {camera.lon.toFixed(6)}</dd>
                <dt className="text-muted-foreground">Height</dt><dd>{shown(camera.height_m, " m above ground")}</dd>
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

      {/* right: video + captured frames */}
      <ScrollArea className={fill}>
        <div className="flex items-baseline gap-3 px-4 pb-2 pt-4">
          <h2 className="font-semibold">Media playback</h2>
          {upload && <span className="truncate text-xs text-muted-foreground">{upload.name}</span>}
        </div>
        <div className="mx-4 grid aspect-video place-items-center overflow-hidden rounded-md bg-black">
          {upload
            ? <video key={upload.url} ref={videoRef} src={upload.url} controls muted playsInline className="h-full w-full object-contain" onTimeUpdate={(e) => setT(e.currentTarget.currentTime)} />
            : <div className="space-y-3 p-6 text-center"><p className="text-muted-foreground">No video loaded</p>{uploadButton}</div>}
        </div>
        {upload && (
          <p className="mx-4 mt-2 flex justify-between text-xs text-muted-foreground" aria-live="off">
            {clip ? <span>Site time <span className="text-foreground">{siteClock(clip.start, t).hms}</span> {clip.start.slice(0, 10)}, UTC{clip.start.slice(-6)}</span> : <span>Site time unknown for this video</span>}
            <span>Video {mmss(t)}</span>
          </p>
        )}

        {upload && (
          <>
            <h2 className="px-4 pb-2 pt-5 font-semibold">Ask the agent</h2>
            <Chat key={videoId} videoId={videoId} onSeek={seek} coverage={{
              // a frame not sent (no motion) counts as covered: it looked the same as one the agent has
              analysed: checked - frames.filter((f) => !f.stored).length, total,
              missing: frames.filter((f) => !f.stored).map((f) => f.t).slice(0, 60),
            }} />
          </>
        )}

        <div className="flex items-baseline justify-between px-4 pb-2 pt-5">
          <h2 className="font-semibold">Captured frames</h2>
          {total > 0 && <span className="text-xs text-muted-foreground">{skipUnchanged ? `${frames.length} sent` : `${frames.length} of ${total} captured`}</span>}
        </div>
        <div className="grid grid-cols-2 gap-3 px-4 pb-5">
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
        </div>
      </ScrollArea>
      <ToastStack toasts={toasts} onDismiss={(id) => setToasts((ts) => ts.filter((t) => t.id !== id))} />
    </div>
  )
}
