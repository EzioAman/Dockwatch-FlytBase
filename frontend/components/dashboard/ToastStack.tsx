"use client"

import { type CSSProperties, useRef, useState } from "react"
import { motion } from "framer-motion"
import { CircleCheck, CircleX, Info, TriangleAlert, X, type LucideIcon } from "lucide-react"

// Adapted from the user-supplied ToastStack: same stack/fan-out spring, but it shows the toasts it is given
// (newest first) instead of a demo pool, and dismissing removes one instead of pulling in a new one.

export type Kind = "success" | "info" | "error" | "warning"
export type Toast = { id: number; kind: Kind; title: string; body: string }

const ICON: Record<Kind, LucideIcon> = { success: CircleCheck, info: Info, error: CircleX, warning: TriangleAlert }

const W = 300
const H = 64
const SHOWN = 3
const SPRING = { type: "spring", stiffness: 380, damping: 34, mass: 1 } as const

export function ToastStack({ toasts, onDismiss, peek = 14, gap = 10, corner = 20 }: {
  toasts: Toast[]; onDismiss: (id: number) => void; peek?: number; gap?: number; corner?: number
}) {
  const [leaving, setLeaving] = useState<number | null>(null)
  const [open, setOpen] = useState(false)
  const root = useRef<HTMLDivElement | null>(null)
  const stack = toasts.slice(0, SHOWN)
  const n = Math.max(stack.length, 1)

  const listH = n * H + (n - 1) * gap
  const stackH = H + (n - 1) * peek
  const FH = listH

  const place = (k: number) => {
    if (open) return { y: (FH - listH) / 2 + (n - 1 - k) * (H + gap), scale: 1 }
    const d = Math.min(k, n - 1)
    return { y: (FH - stackH) / 2 + (n - 1 - d) * peek, scale: 1 - d * 0.05 }
  }

  const dismiss = (id: number) => {
    if (leaving !== null) return
    setLeaving(id)
    window.setTimeout(() => { onDismiss(id); setLeaving(null) }, 220)
  }

  if (stack.length === 0) return null
  return (
    <div
      ref={root}
      className="tst"
      role="region"
      aria-label="Notifications"
      aria-live="polite"
      data-open={open || undefined}
      style={{ width: W, height: FH, ["--tst-r" as string]: `${corner}px` } as CSSProperties}
      onPointerOver={() => setOpen(true)}
      onPointerOut={(e) => { const to = e.relatedTarget as Node | null; if (!to || !root.current?.contains(to)) setOpen(false) }}
      onFocus={() => setOpen(true)}
      onBlur={(e) => { if (!root.current?.contains(e.relatedTarget as Node | null)) setOpen(false) }}
    >
      {stack.map((t, k) => {
        const Icon = ICON[t.kind]
        const out = leaving === t.id
        const p = place(k)
        const front = k === 0
        return (
          <motion.div
            key={t.id}
            className="tst-toast"
            data-kind={t.kind}
            data-front={front || undefined}
            style={{ height: H, zIndex: SHOWN - k }}
            initial={{ y: place(0).y + 24, scale: 1, opacity: 0, x: 0 }}
            animate={out ? { y: p.y, scale: p.scale, opacity: 0, x: 60 } : { y: p.y, scale: p.scale, opacity: 1, x: 0 }}
            transition={out ? { duration: 0.22, ease: [0.4, 0, 1, 1] } : SPRING}
            aria-hidden={!open && !front ? true : undefined}
          >
            <span className="tst-icon"><Icon size={18} strokeWidth={2} aria-hidden="true" /></span>
            <span className="tst-text"><b>{t.title}</b><span>{t.body}</span></span>
            <button type="button" className="tst-x" aria-label={`Dismiss ${t.title}`} tabIndex={open || front ? 0 : -1} onClick={() => dismiss(t.id)}>
              <X size={16} strokeWidth={2} aria-hidden="true" />
            </button>
          </motion.div>
        )
      })}
    </div>
  )
}
