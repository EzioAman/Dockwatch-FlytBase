"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import dynamic from "next/dynamic"
import { Upload } from "lucide-react"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Switch } from "@/components/ui/switch"
import { cn } from "@/lib/utils"
import { RateLimited, analyzeFrame, mmss, type FrameAnalysis, type Label } from "./api"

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
  analysis?: FrameAnalysis
  error?: string
}

// Sample frames from the uploaded video in the browser and send each one to the backend, in order.
function useFrameIndex(src: string | null) {
  const [run, setRun] = useState<{ src: string | null; frames: Frame[]; total: number }>({ src: null, frames: [], total: 0 })
  useEffect(() => {
    if (!src) return
    const ctl = new AbortController(), signal = ctl.signal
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
      const step = Math.max(5, v.duration / MAX_FRAMES)
      const times = Array.from({ length: Math.floor(v.duration / step) + 1 }, (_, i) => +(i * step).toFixed(1)).filter((t) => t < v.duration)
      setRun({ src, frames: [], total: times.length })
      let last = 0
      for (const t of times) {
        try {
          await seek(t)
          const thumb = grab(320, 0.7), image = grab(960, 0.8)
          setRun((r) => r.src !== src ? r : { ...r, frames: [...r.frames, { t, thumb, status: "analysing" }] })
          for (let attempt = 0; ; attempt++) {
            await sleep(Math.max(0, last + MIN_GAP_MS - Date.now()), signal)
            last = Date.now()
            try { update(t, { status: "done", analysis: await analyzeFrame(t, image, signal) }); break }
            catch (e) { if (!(e instanceof RateLimited) || attempt >= 2) throw e; await sleep(15000, signal) }
          }
        } catch (e) {
          if (signal.aborted) return
          update(t, { status: "error", error: e instanceof Error ? e.message : "Analysis failed" })
        }
      }
    }
    return () => { ctl.abort(); v.removeAttribute("src"); v.load() }
  }, [src])
  return run.src === src ? run : { src, frames: [] as Frame[], total: 0 }
}

export function Dashboard() {
  const [upload, setUpload] = useState<{ url: string; name: string } | null>(null)
  const [t, setT] = useState(0)
  const [filter, setFilter] = useState<Set<Label>>(new Set())
  const [flaggedOnly, setFlaggedOnly] = useState(false)
  const [from, setFrom] = useState("")
  const [to, setTo] = useState("")
  const videoRef = useRef<HTMLVideoElement>(null)
  const { frames, total } = useFrameIndex(upload?.url ?? null)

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
  const busy = frames.some((f) => f.status === "analysing") || (total > 0 && frames.length < total)

  const uploadButton = (
    <Button size="sm" asChild>
      <label className="cursor-pointer">
        <Upload className="size-4" /> Upload video
        <input type="file" accept="video/*" className="sr-only" onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) { if (upload) URL.revokeObjectURL(upload.url); setUpload({ url: URL.createObjectURL(f), name: f.name }); setT(0) }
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
          {!upload ? "No video loaded" : total === 0 ? "Reading video" : busy ? `Analysing frame ${Math.min(frames.length, total)} of ${total}` : `Indexed ${done.length} of ${total} frames`}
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
            <p className="text-xs text-muted-foreground">{rows.length} of {frames.length} frames</p>
          </div>
        )}
        <ul className="space-y-2 px-3 pb-4">
          {rows.map((f) => (
            <li key={f.t}>
              <button onClick={() => seek(f.t)} className={cn("flex w-full overflow-hidden rounded-md border bg-card text-left hover:bg-secondary", Math.abs(f.t - t) < 1 && "border-primary")}>
                <span className={cn("w-1 shrink-0", f.analysis?.suspicious ? "bg-destructive" : f.status === "error" ? "bg-[hsl(var(--warn))]" : "bg-transparent")} />
                <span className="flex-1 space-y-1 px-3 py-2.5">
                  <span className="flex justify-between text-xs text-muted-foreground"><span>{mmss(f.t)}</span><span>{f.status === "analysing" ? "Analysing" : f.status === "error" ? "Failed" : ""}</span></span>
                  {f.analysis && <span className="block leading-snug">{f.analysis.description}</span>}
                  {f.analysis?.suspicious && f.analysis.reason && <span className="block text-xs text-destructive">{f.analysis.reason}</span>}
                  {f.error && <span className="block text-xs text-[hsl(var(--warn))]">{f.error}</span>}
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
        <MapView />
        <div className="pointer-events-none absolute left-3 top-3 z-[500] rounded-md bg-background/80 px-3 py-1.5">
          <span className="font-semibold">Map</span> <span className="text-muted-foreground">No drone position yet</span>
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

        <div className="flex items-baseline justify-between px-4 pb-2 pt-5">
          <h2 className="font-semibold">Captured frames</h2>
          {total > 0 && <span className="text-xs text-muted-foreground">{frames.length} of {total} captured</span>}
        </div>
        <div className="grid grid-cols-2 gap-3 px-4 pb-5">
          {frames.map((f) => (
            <button key={f.t} onClick={() => seek(f.t)} className="text-left">
              <span className={cn("relative block overflow-hidden rounded-md border-2", Math.abs(f.t - t) < 1 ? "border-primary" : f.analysis?.suspicious ? "border-destructive" : "border-transparent")}>
                {/* eslint-disable-next-line @next/next/no-img-element -- data-URL frame captured in the browser; nothing for next/image to optimise */}
                <img src={f.thumb} alt={f.analysis?.description ?? `Frame at ${mmss(f.t)}`} className="w-full" />
                {f.status === "analysing" && <span className="absolute inset-x-0 bottom-0 bg-black/60 px-2 py-0.5 text-[11px]">Analysing</span>}
              </span>
              <span className="mt-1 block text-xs text-muted-foreground">{mmss(f.t)}</span>
            </button>
          ))}
          {upload && total > frames.length && <div className="grid aspect-video place-items-center rounded-md border border-dashed text-xs text-muted-foreground">Capturing</div>}
        </div>
      </ScrollArea>
    </div>
  )
}
