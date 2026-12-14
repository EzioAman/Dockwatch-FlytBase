"""Recompute each clip's camera position, angles and start time from MEVA's own files, showing every step.

Standard library only. Run from the dataset folder:
    python scripts/derive_camera_telemetry.py
Inputs (all copied unchanged from MEVA, see ../README.md):
    sources/kitware-meva-data-repo/meva-clip-camera-and-time-table.txt   clip -> calibration file
    calibration/*.krtd                                                     camera models
Output:
    derived/camera-telemetry.json
"""

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ["2018-03-15.14-55-07.15-00-07.hospital.G436", "2018-03-07.11-55-01.12-00-01.school.G328"]

# From sources/kitware-meva-data-repo/krtd-README.md (same values in sources/s3/mutc-3d-model-README.txt)
LAT0, LON0, H0 = 39.04977294, -85.52924953, 205.0
# From sources/kitware-meva-data-repo/gps-README.md: "all other MEVA timestamps (for example, in filenames) are in MUTC local time (UTC-4)"
SITE_TZ = timezone(timedelta(hours=-4))


def read_krtd(path: Path):
    rows = [[float(x) for x in line.split()] for line in path.read_text().splitlines() if line.strip()]
    return rows[0:3], rows[3:6], rows[6], rows[7] if len(rows) > 7 else []  # K, R, T, D


def enu_to_geodetic(e, n, u):
    """East-north-up metres around (LAT0, LON0, H0) to WGS84 lat, lon, ellipsoid height, via ECEF."""
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    lat0, lon0 = math.radians(LAT0), math.radians(LON0)
    sl, cl, so, co = math.sin(lat0), math.cos(lat0), math.sin(lon0), math.cos(lon0)
    n0 = a / math.sqrt(1 - e2 * sl**2)
    x = (n0 + H0) * cl * co - so * e - sl * co * n + cl * co * u
    y = (n0 + H0) * cl * so + co * e - sl * so * n + cl * so * u
    z = (n0 * (1 - e2) + H0) * sl + cl * n + sl * u
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - e2))
    for _ in range(10):  # standard fixed-point iteration for latitude and height
        nn = a / math.sqrt(1 - e2 * math.sin(lat) ** 2)
        h = p / math.cos(lat) - nn
        lat = math.atan2(z, p * (1 - e2 * nn / (nn + h)))
    return math.degrees(lat), math.degrees(math.atan2(y, x)), h


def main():
    table = {}
    for line in (ROOT / "sources/kitware-meva-data-repo/meva-clip-camera-and-time-table.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            table[parts[0]] = parts
    results = []
    for clip in CLIPS:
        row = table[clip]
        krtd = row[2]
        print(f"\n=== {clip}\nclip table row: {' '.join(row)}\n-> calibration file: {krtd}")
        k, r, t, d = read_krtd(ROOT / "calibration" / krtd)
        print(f"K = {k}\nR = {r}\nT = {t}")

        # A KRTD model maps a world point X to camera coordinates as R @ X + T, so the camera centre is C = -R^T @ T.
        c = [-(r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2]) for i in range(3)]
        print(f"camera centre C = -R^T T = E {c[0]:.2f} m, N {c[1]:.2f} m, U {c[2]:.2f} m (from the site origin)")

        # The camera looks along its +z axis; in world coordinates that direction is the third row of R.
        ax = r[2]
        heading = (math.degrees(math.atan2(ax[0], ax[1])) + 360) % 360  # compass bearing: 0 = north, 90 = east
        tilt = math.degrees(math.asin(ax[2]))  # negative = looking down
        fov = 2 * math.degrees(math.atan(k[0][2] / k[0][0]))  # horizontal field of view = 2 atan(cx / fx)
        print(f"viewing direction (world) = {[round(v, 4) for v in ax]} -> heading {heading:.1f} deg, tilt {tilt:.1f} deg")
        print(f"horizontal field of view = 2 atan({k[0][2]} / {k[0][0]:.1f}) = {fov:.1f} deg")

        lat, lon, h = enu_to_geodetic(*c)
        print(f"WGS84: lat {lat:.6f}, lon {lon:.6f}, {h:.1f} m above ellipsoid ({c[2]:.1f} m above the site origin)")

        day, hms = clip.split(".")[0], clip.split(".")[1]
        start = datetime.fromisoformat(f"{day}T{hms.replace('-', ':')}").replace(tzinfo=SITE_TZ)
        print(f"start time from file name: {start.isoformat()} (UTC {start.astimezone(timezone.utc).isoformat()})")
        results.append({
            "clip": clip, "calibration_file": krtd, "start_local": start.isoformat(),
            "camera_id": clip.split(".")[-1], "east_m": round(c[0], 2), "north_m": round(c[1], 2), "up_m": round(c[2], 2),
            "lat": round(lat, 6), "lon": round(lon, 6), "ellipsoid_height_m": round(h, 1),
            "heading_deg": round(heading, 1), "tilt_deg": round(tilt, 1), "hfov_deg": round(fov, 1),
        })
    # self-check: the origin maps back to itself
    assert all(abs(a - b) < 1e-9 for a, b in zip(enu_to_geodetic(0, 0, 0), (LAT0, LON0, H0)))
    out = ROOT / "derived" / "camera-telemetry.json"
    out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
