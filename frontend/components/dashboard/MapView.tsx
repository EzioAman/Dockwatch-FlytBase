"use client"

import { useEffect, useRef } from "react"
import L from "leaflet"
import "leaflet/dist/leaflet.css"

// shortcut: fixed temporary centre (Pune); no drone telemetry yet, so nothing is drawn on the map.
const CENTER: [number, number] = [18.5528, 73.8266]

// Leaflet is driven imperatively: React owns the div, Leaflet owns everything inside it.
export function MapView() {
  const el = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!el.current) return
    const m = L.map(el.current, { zoomControl: false }).setView(CENTER, 17)
    L.control.zoom({ position: "topright" }).addTo(m)
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 19,
      attribution: "Imagery Esri, Maxar, Earthstar Geographics",
    }).addTo(m)
    return () => { m.remove() }
  }, [])

  return <div ref={el} className="h-full w-full" role="application" aria-label="Satellite map" />
}
