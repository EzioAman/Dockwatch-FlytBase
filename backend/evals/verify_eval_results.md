# Vision-verifies-detector eval
**ALL PASS**, 2026-12-15 20:38, http://localhost:8010

## Bear clip

| t | model | s | animals with a box | flagged | description |
|---|---|---|---|---|---|
| 0 | groq/qwen/qwen3.8-27b | 5.1 |  |  | No change. |
| 9 | groq/qwen/qwen3.8-27b | 6.6 | animal#1 | Animal on property at night. | A dark animal is walking across the driveway between the parked cars. Car#4 is moving in the background. |
| 18 | openrouter/meta/muse-ember-1.1:free | 41.9 |  | Person standing at property edge at night. | animal#1 is no longer visible in the driveway. person#2 is now standing near the tree at the street edge, while all listed cars remain parked and stationary. |
| 20 | tracker/no-change | 0.2 |  | Person standing at property edge at night. | No change. |

Events shown (70/30 vote >= 0.5): none

Held back: none

Chat: *What happened in the video?* -> **Five cars were parked at the start, a dark animal crossed the driveway, and then a person stood near a tree at the street edge.**

- 0:00: car#1, car#2, car#3, car#4, and car#5 were parked in view.
- 0:09: animal#1, a dark animal, was walking across the driveway between the parked cars, while the white car#4 was moving in the background.
- 0:18: animal#1 was no longer visible, and person#2 was standing near the tree at the street edge while the cars remained parked.

## School clip G328 (real people and cars)

0 of 81 detector entries rejected (limit 1 in 10). Result: PASS


Events: 2 shown, 27 held back: car#20 entered (0.47); car#21 appeared (0.40); car#21 went out of view (0.40); car#14 went out of view (0.31); person#1 appeared (no vote); person#2 appeared (no vote); person#3 appeared (no vote); person#2 went out of view (no vote); person#4 appeared (no vote); person#4 went out of view (no vote); person#5 appeared (no vote); person#6 appeared (no vote); person#5 got into car#20 (no vote); person#6 got into car#20 (no vote); person#3 got into car#20 (no vote); person#1 got into car#20 (no vote); car#20 went out of view (0.47); person#7 appeared (no vote); person#7 went out of view (no vote); bicycle#1 appeared (no vote); car#30 appeared (no vote); person#8 appeared (no vote); person#8 went out of view (no vote); bicycle#1 went out of view (no vote); person#9 appeared (no vote); person#10 appeared (no vote); person#9 went out of view (no vote)

## Real-Time mode (no YOLO)

0:09 answered in 12.9 s via openrouter/meta/muse-ember-1.1:free; objects: black car in driveway, silver minivan in driveway, dark animal in foreground, cars on background street; flagged: Wild animal wandering driveway at night near parked cars. Result: PASS

