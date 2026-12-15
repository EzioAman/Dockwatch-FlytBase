"use client"

import { useEffect, useRef } from "react"
import L from "leaflet"
import "leaflet/dist/leaflet.css"
import type { Camera } from "./api"

const VIEW_RANGE_M = 120 // drawn length of the camera's view cone; display only

// a point `m` metres from (lat, lon) along compass bearing `deg`
function offset(lat: number, lon: number, deg: number, m: number): [number, number] {
  const b = (deg * Math.PI) / 180
  return [lat + (m * Math.cos(b)) / 111320, lon + (m * Math.sin(b)) / (111320 * Math.cos((lat * Math.PI) / 180))]
}

// Leaflet is driven imperatively: React owns the div, Leaflet owns everything inside it.
export function MapView({ camera }: { camera: Camera | null }) {
  const el = useRef<HTMLDivElement>(null)
  const map = useRef<L.Map | null>(null)

  useEffect(() => {
    if (!el.current) return
    const m = L.map(el.current, { zoomControl: false }).fitWorld() // no position until a video gives or the user enters one
    L.control.zoom({ position: "topright" }).addTo(m)
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 19,
      attribution: "Imagery Esri, Maxar, Earthstar Geographics",
    }).addTo(m)
    map.current = m
    // Leaflet only watches window resizes; the column can also be resized by dragging
    const ro = new ResizeObserver(() => m.invalidateSize())
    ro.observe(el.current)
    return () => { ro.disconnect(); m.remove(); map.current = null }
  }, [])

  useEffect(() => {
    const m = map.current
    if (!m || !camera) return
    const { lat, lon, heading_deg: h, fov_deg: fov } = camera
    // the view cone needs both heading and field of view
    const cone = h !== null && fov !== null ? L.polygon(
      [[lat, lon], ...Array.from({ length: 9 }, (_, i) => offset(lat, lon, h - fov / 2 + (fov * i) / 8, VIEW_RANGE_M))],
      { color: "hsl(205 70% 56%)", weight: 1, fillOpacity: 0.2 },
    ).addTo(m) : null
    const pin = L.circleMarker([lat, lon], { radius: 7, color: "#fff", weight: 2, fillColor: "hsl(205 70% 56%)", fillOpacity: 1 })
      .bindTooltip(`Drone ${camera.id}`, { permanent: true, direction: "right", className: "zone-label" })
      .addTo(m)
    m.setView(h !== null ? offset(lat, lon, h, VIEW_RANGE_M / 2) : [lat, lon], 18)
    return () => { cone?.remove(); pin.remove() }
  }, [camera])

  return <div ref={el} className="h-full w-full" role="application" aria-label="Satellite map" />
}
