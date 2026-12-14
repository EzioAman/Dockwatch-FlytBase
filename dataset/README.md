# Dataset and provenance

This folder documents where the test videos, the camera coordinates, the camera angles and the clip times come from. Every number can be recomputed from the original MEVA files kept here.

## Licence and credit

The data comes from the **"Multiview Extended Video with Activities" (MEVA) dataset by Kitware Inc. and the Intelligence Advanced Research Projects Activity (IARPA)**. It is licensed under **Creative Commons Attribution 4.0** (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

- The full licence text, downloaded from https://mevadata.org/resources/MEVA-data-license.txt, is in [`sources/MEVA-data-license.txt`](sources/MEVA-data-license.txt). It is byte-identical to `LICENSE` in the Kitware repository.
- Changes we made: we converted the raw `.avi` files to H.264 `.mp4` and scaled them down to 960 px wide with no audio (the exact command is below). The calibration files and the documentation are unchanged copies.
- The dataset paper says the data was collected under IRB oversight: https://arxiv.org/abs/2012.00914

## Where everything came from

Everything was downloaded on 2026-12-14. The Kitware repository was at commit `421841a75577b697c314e952e585aecbb1b99e17` (2021-12-13).

| File in this folder | Original source |
|---|---|
| `videos/2018-03-15.14-55-07.15-00-07.hospital.G436.mp4` | https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-15/15/2018-03-15.14-55-07.15-00-07.hospital.G436.r13.avi |
| `videos/2018-03-07.11-55-01.12-00-01.school.G328.mp4` | https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-07/12/2018-03-07.11-55-01.12-00-01.school.G328.r13.avi |
| `calibration/2018-03-05.18-10-00.18-15-00.hospital.G436.krtd` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/camera-models/krtd/2018-03-05.18-10-00.18-15-00.hospital.G436.krtd |
| `calibration/2018-03-05.13-25-01.13-30-01.school.G328.krtd` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/camera-models/krtd/2018-03-05.13-25-01.13-30-01.school.G328.krtd |
| `sources/kitware-meva-data-repo/meva-clip-camera-and-time-table.txt` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/meva-clip-camera-and-time-table.txt |
| `sources/kitware-meva-data-repo/clip-table-readme.md` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/clip-table-readme.md |
| `sources/kitware-meva-data-repo/krtd-README.md` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/camera-models/krtd/README.md |
| `sources/kitware-meva-data-repo/camera-models-README.md` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/camera-models/README.md |
| `sources/kitware-meva-data-repo/gps-README.md` | https://gitlab.kitware.com/meva/meva-data-repo/-/blob/master/metadata/gps/README.md |
| `sources/s3/phase2-known-facility-site-map.pdf` | https://mevadata-public-01.s3.amazonaws.com/phase2-known-facility-site-map.pdf |
| `sources/s3/mutc-3d-model-README.txt` | https://mevadata-public-01.s3.amazonaws.com/mutc-3d-model/README.txt |
| `sources/s3/meva-uav-drop-01-readme.pdf` | https://mevadata-public-01.s3.amazonaws.com/uav-drop-01/meva-uav-drop-01-readme.pdf |

Dataset listing: https://registry.opendata.aws/mevadata/. The S3 bucket is public and needs no account.

Checksums are in [`derived/checksums.json`](derived/checksums.json):
- The raw `.avi` files are identified by their S3 size and ETag. They were 231,514,846 and 143,266,914 bytes, matching our downloads, and were deleted after conversion.
- Our `.mp4` and `.krtd` files are identified by SHA-256.

## How each piece of metadata was obtained

### 1. Which camera, site and start time

MEVA names each clip `<date>.<start>.<end>.<site>.<camera>`. For example, `2018-03-15.14-55-07.15-00-07.hospital.G436` means camera **G436**, at the **hospital** site, recording from **14:55:07 to 15:00:07** on 15 March 2018.

- **Time zone:** these times are local site time, **UTC-4**. `sources/kitware-meva-data-repo/gps-README.md` says: "all other MEVA timestamps (for example, in filenames) are in MUTC local time (UTC-4)."
- **Site time of a frame** = start time + seconds into the video. For example, frame 3:20 of the G436 clip is 14:58:27.
- The clip table also lists a frame offset for syncing G436 with camera G336 (-210 frames, precision 30). That aligns cameras with each other and does not change the file-name time, so we don't use it.

### 2. Which calibration belongs to each clip

Look in `meva-clip-camera-and-time-table.txt`; the columns are explained in `clip-table-readme.md`. The third column is the camera model file:

```
2018-03-15.14-55-07.15-00-07.hospital.G436 2018-03-15.14-55-00 2018-03-05.18-10-00.18-15-00.hospital.G436.krtd 3-336 ...
2018-03-07.11-55-01.12-00-01.school.G328   2018-03-07.11-55-00 2018-03-05.13-25-01.13-30-01.school.G328.krtd   3-328 ...
```

So the 15 March clip uses a calibration made on 5 March, because that is the file MEVA itself assigns to it.

### 3. Camera position (lat/long and height)

A KRTD file holds four things:
- **K**, the intrinsics;
- **R**, a 3x3 rotation;
- **T**, a translation;
- **D**, the lens distortion.

These place the camera in an east-north-up (ENU) frame measured in metres. Per `krtd-README.md` and `s3/mutc-3d-model-README.txt`, that frame's origin is:

> latitude 39.04977294, longitude -85.52924953, height 205 m above the WGS84 ellipsoid

The camera centre is `C = -Rᵀ T`. We convert that ENU point to latitude and longitude using the standard WGS84 conversion (ENU to ECEF to geodetic).

### 4. Camera angles

- **Viewing direction:** the camera looks along its own z axis. In world coordinates, that direction is the **third row of R**.
- **Heading:** `atan2(east, north)` of that direction, measured clockwise from north (0° = north, 90° = east).
- **Tilt:** `asin(up)` of that direction. A negative value means the camera looks down.
- **Horizontal field of view:** `2 · atan(cx / fx)`, where cx and fx come from K.

### 5. Results

Run `python scripts/derive_camera_telemetry.py`. It uses only the Python standard library. The full step-by-step output is in [`derived/derivation-log.txt`](derived/derivation-log.txt), and the numbers are in [`derived/camera-telemetry.json`](derived/camera-telemetry.json).

| Camera | Lat, long | Height above site origin | Heading | Tilt | Horizontal FOV |
|---|---|---|---|---|---|
| G436 (hospital) | 39.048601, -85.529009 | 13.3 m | 350.3° (north) | -8.9° | 28.7° |
| G328 (school) | 39.050499, -85.528535 | 5.9 m | 152.0° (south-east) | 1.1° | 67.5° |

### 6. Independent checks

- **Site-map PDF** (`sources/s3/phase2-known-facility-site-map.pdf`, page 4, "Exterior camera locations (approx)"; north points right on that map):
  - G436 is on the south side (left on the map), with its arrow pointing north (right). We computed 130 m south and 21 m east of the origin, heading 350°.
  - G328 is on the north-east side by the school, with its arrow pointing south-east. We computed 81 m north and 62 m east of the origin, heading 152°.
  - The map calls these positions approximate, so it confirms direction and rough placement, not exact metres.
- **Area coverage** (site-map page 5): G436 is listed as covering roads 1-3, and its video shows a curving road. G328 covers parking 2 and 3 and the carport, and its video shows a parking row.
- **Dashboard check** ([`derived/dashboard-camera-check.jpg`](derived/dashboard-camera-check.jpg)): the computed G436 position and view cone, drawn on Esri satellite imagery, run along the curving road that is visible in the video.
- **Round trip:** the script asserts that the ENU origin converts back to exactly 39.04977294, -85.52924953.
- **Same data in the app:** the backend's copies in `backend/src/backend/cameras/` are byte-identical to `calibration/`, and `backend/src/backend/telemetry.py` uses the same method.

## How the videos were converted

Both clips were downloaded with `curl` from the URLs above, then converted using the ffmpeg binary that ships with the `imageio-ffmpeg` Python package:

```
ffmpeg -i <clip>.r13.avi -vf scale=960:-2 -c:v libx264 -preset veryfast -crf 26 -pix_fmt yuv420p -an -movflags +faststart <clip>.mp4
```

The output keeps the MEVA name without `.r13`, because the app reads the start time and camera ID from the file name.

`videos/` is ignored by git, which keeps 30 MB of video out of the repo. Re-create it with the commands above; the checksums in `derived/checksums.json` confirm the result.

## What MEVA does not provide

- **Drone telemetry for these clips:** the cameras are fixed, so the telemetry is real but static. In this project the fixed camera stands in for a docked drone hovering in place.
- **MEVA's drone (UAV) video:** it exists (45 clips, 26 GB, two DJI Inspire-1 v2 drones; see `sources/s3/meva-uav-drop-01-readme.pdf`), but its readme mentions no GPS or flight log. It was not downloaded.
- **Actor GPS logs** (`metadata/gps/`): these track people, not cameras, and are not used.
