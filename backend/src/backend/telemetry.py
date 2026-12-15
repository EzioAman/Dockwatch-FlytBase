"""Camera telemetry and site clock time for MEVA clips, computed from the dataset's own files (see cameras/README.md)."""

import math
import re
from datetime import datetime, timedelta, timezone
from functools import cache
from pathlib import Path

import numpy as np

CAMERA_DIR = Path(__file__).parent / "cameras"
SITE_ORIGIN = (39.04977294, -85.52924953, 205.0)  # lat, lon, metres above WGS84 ellipsoid (MEVA KRTD README)
SITE_TZ = timezone(timedelta(hours=-4), "EDT")  # MEVA file-name times are MUTC local time, UTC-4
# e.g. 2018-03-15.14-55-07.15-00-07.hospital.G436  ->  start date+time, site, camera id
MEVA_NAME = re.compile(r"(\d{4}-\d{2}-\d{2})\.(\d{2})-(\d{2})-(\d{2})\.\d{2}-\d{2}-\d{2}\.([a-z]+)\.(G\d{3})")
CAMERA_ID = r"^G\d{3}$"


def clip_info(filename: str) -> dict | None:
    """Start time and camera for a file named like a MEVA clip; None for any other video."""
    m = MEVA_NAME.search(filename)
    if not m:
        return None
    day, hh, mm, ss, site, cam = m.groups()
    start = datetime.fromisoformat(f"{day}T{hh}:{mm}:{ss}").replace(tzinfo=SITE_TZ)
    return {"start": start.isoformat(), "site": site, "camera": camera_telemetry(cam)}


@cache
def camera_telemetry(camera_id: str) -> dict | None:
    """Telemetry of the docked drone holding station over the site: position, altitude and camera pointing. Simulated:
    the numbers are a real MEVA camera's calibration (KRTD), held constant. None if we have no model for it."""
    path = CAMERA_DIR / f"{camera_id}.krtd"
    if not re.match(CAMERA_ID, camera_id) or not path.exists():
        return None
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines() if line.strip()]
    k, r, t = np.array(rows[0:3]), np.array(rows[3:6]), np.array(rows[6])
    east, north, up = -r.T @ t  # camera centre in site east-north-up metres
    axis = r[2]  # optical axis in world coordinates
    lat, lon = enu_to_latlon(east, north, up)
    return {
        "id": camera_id,
        "kind": "docked drone, on station",
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "height_m": round(float(up), 1),  # altitude above the site origin, roughly ground level
        "heading_deg": round((math.degrees(math.atan2(axis[0], axis[1])) + 360) % 360),
        "tilt_deg": round(math.degrees(math.asin(axis[2])), 1),
        "fov_deg": round(2 * math.degrees(math.atan(k[0, 2] / k[0, 0])), 1),
        "source": "Simulated telemetry: held at MEVA camera calibration (KRTD), CC BY 4.0",
    }


def enu_to_latlon(e: float, n: float, u: float) -> tuple[float, float]:
    """Site east-north-up metres to WGS84 latitude/longitude (via ECEF)."""
    lat0, lon0, h0 = math.radians(SITE_ORIGIN[0]), math.radians(SITE_ORIGIN[1]), SITE_ORIGIN[2]
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    sl, cl, so, co = math.sin(lat0), math.cos(lat0), math.sin(lon0), math.cos(lon0)
    n0 = a / math.sqrt(1 - e2 * sl**2)
    x = (n0 + h0) * cl * co - so * e - sl * co * n + cl * co * u
    y = (n0 + h0) * cl * so + co * e - sl * so * n + cl * so * u
    z = (n0 * (1 - e2) + h0) * sl + cl * n + sl * u
    p, lat = math.hypot(x, y), math.atan2(z, math.hypot(x, y) * (1 - e2))
    for _ in range(5):
        nn = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        lat = math.atan2(z, p * (1 - e2 * nn / (nn + p / math.cos(lat) - nn)))
    return math.degrees(lat), math.degrees(math.atan2(y, x))
