
### browser -> POST /track (multipart form)
```json
{
 "video_id": "flow-demo-0001",
 "start": "2018-03-07T11:55:01-04:00",
 "video": "<file, 6.4 MB>"
}
```

### POST /track reply
```json
{
 "status": "running",
 "progress": 0.0,
 "events": []
}
```

### browser -> POST /analyze (frame 0s)
```json
{
 "video_id": "flow-demo-0001",
 "t": 0,
 "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABA... (38 KB JPEG)",
 "history": [],
 "clock": null,
 "camera_id": "G328",
 "before_image": null,
 "before_gap": null
}
```

### backend -> groq/qwen/qwen3.8-27b request (vision prompt)
```json
{
 "temperature": 0,
 "max_tokens": 900,
 "messages": [
  {
   "role": "system",
   "content": "You analyse a single frame from a docked security drone's fixed camera watching one property; the camera does not move. Describe the view as it is (only call it aerial or overhead if the camera clearly looks straight down). Describe only what is visible in this frame; do not guess what happened before or after. You may get the object detector's list of people and vehicles as JSON: name (its category first), box (centre x, y and width, height as fractions of the image; 0, 0 is top left), moving (true, false, or null when unknown: then compare with the earlier image yourself). It is the source for people and vehicles: give exactly one object per entry, with its name, its category and count 1, and add the colour and what it is or is doing in at most 6 words (e.g. 'parked in front row'); do not add people or vehicles it does not list, and use the names in description (e.g. 'car#14 is driving away'). Names with # are tracker IDs that stay the same all video. Without a detector list, list the people and vehicles you can see; group similar objects in the same area into one entry with a count (e.g. 12 people on the beach is one entry, count 12), at most 10 entries. Give a colour only when it is clearly visible, and never name a vehicle make or model unless a badge or very distinctive shape makes it certain. Set suspicious to true only when something visible needs a security person's attention, and say why. description is exactly one sentence. reason is null when suspicious is false. You may get earlier frames' analyses as JSON in the same schema as your answer (oldest first, t in seconds). In description, do not restate the unchanged background: say only what is new or happening now (who or what arrived, left or moved, or what someone is doing), e.g. 'a person walks from the van towards the building'. If nothing changed, description is 'No change.' Every object has a name. When an object is one from an earlier frame, copy its name exactly, and use that name in description (e.g. 'the white SUV from before is now driving away', not 'a white car'). objects always lists everything visible now, changed or not. Without earlier frames, describe the whole scene in one sentence. Never report anything not visible now. You may also get an earlier image from the same camera a few seconds before the current one, because motion was detected. Use it only to say what moved: say in the description and the object's description which vehicle or person is moving and where (e.g. 'a maroon car is driving from left to right along the road'), or that something arrived or left. List only objects visible in the current (last) image."
  },
  {
   "role": "user",
   "content": [
    {
     "type": "text",
     "text": "Object detector, current image (JSON):\n[{\"name\":\"car#1\",\"box\":[0.68,0.81,0.06,0.08],\"moving\":false},{\"name\":\"car#2\",\"box\":[0.31,0.82,0.06,0.09],\"moving\":false},{\"name\":\"car#3\",\"box\":[0.46,0.8,0.06,0.1],\"moving\":false},{\"name\":\"car#4\",\"box\":[0.54,0.81,0.06,0.1],\"moving\":false},{\"name\":\"car#5\",\"box\":[0.1,0.82,0.05,0.11],\"moving\":false},{\"name\":\"car#6\",\"box\":[0.37,0.81,0.06,0.09],\"moving\":false},{\"name\":\"car#7\",\"box\":[0.61,0.81,0.08,0.1],\"moving\":false},{\"name\":\"car#8\",\"box\":[0.1,0.56,0.02,0.02],\"moving\":false},{\"name\":\"car#9\",\"box\":[0.15,0.56,0.02,0.02],\"moving\":false},{\"name\":\"car#10\",\"box\":[0.73,0.7,0.09,0.08],\"moving\":false},{\"name\":\"car#11\",\"box\":[0.82,0.62,0.01,0.02],\"moving\":false},{\"name\":\"car#12\",\"box\":[0.19,0.56,0.02,0.02],\"moving\":false},{\"name\":\"car#13\",\"box\":[0.62,0.62,0.03,0.04],\"moving\":false},{\"name\":\"truck#1\",\"box\":[0.73,0.7,0.09,0.07],\"moving\":false},{\"name\":\"car#14\",\"box\":[0.71,0.65,0.05,0.05],\"moving\":false}]\n\nAnalyse the current frame."
    },
    {
     "type": "image_url",
     "image_url": {
      "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABA... (38 KB JPEG)"
     }
    }
   ]
  }
 ]
}
```

### groq/qwen/qwen3.8-27b raw reply after 2.5s
```json
{
 "content": "{\"description\": \"A high-angle view of a parking lot with multiple parked vehicles, including a white van and several cars, under a cloudy sky.\", \"objects\": [{\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#1 is parked in the lot\", \"name\": \"car#1\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#2 is parked in the lot\", \"name\": \"car#2\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#3 is parked in the lot\", \"name\": \"car#3\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#4 is parked in the lot\", \"name\": \"car#4\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#5 is parked in the lot\", \"name\": \"car#5\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#6 is parked in the lot\", \"name\": \"car#6\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#7 is parked in the lot\", \"name\": \"car#7\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#8 is parked in the lot\", \"name\": \"car#8\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#9 is parked in the lot\", \"name\": \"car#9\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#10 is parked in the lot\", \"name\": \"car#10\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#11 is parked in the lot\", \"name\": \"car#11\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#12 is parked in the lot\", \"name\": \"car#12\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#13 is parked in the lot\", \"name\": \"car#13\"}, {\"category\": \"truck\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"truck#1 is parked in the lot\", \"name\": \"truck#1\"}, {\"category\": \"car\", \"color\": \"unknown\", \"confidence\": 0.9, \"count\": 1, \"description\": \"car#14 is parked in the lot\", \"name\": \"car#14\"}], \"reason\": null, \"suspicious\": false}",
 "tool_calls": []
}
```

### POST /analyze reply (200, 19.8s total)
```json
{
 "t": 0.0,
 "analysis": {
  "description": "A high-angle view of a parking lot with multiple parked vehicles, including a white van and several cars, under a cloudy sky.",
  "objects": [
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#1 is parked in the lot",
    "name": "car#1",
    "confidence": 0.92
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#2 is parked in the lot",
    "name": "car#2",
    "confidence": 0.89
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#3 is parked in the lot",
    "name": "car#3",
    "confidence": 0.88
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#4 is parked in the lot",
    "name": "car#4",
    "confidence": 0.88
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#5 is parked in the lot",
    "name": "car#5",
    "confidence": 0.85
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#6 is parked in the lot",
    "name": "car#6",
    "confidence": 0.83
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#7 is parked in the lot",
    "name": "car#7",
    "confidence": 0.78
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#8 is parked in the lot",
    "name": "car#8",
    "confidence": 0.69
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#9 is parked in the lot",
    "name": "car#9",
    "confidence": 0.65
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#10 is parked in the lot",
    "name": "car#10",
    "confidence": 0.54
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#11 is parked in the lot",
    "name": "car#11",
    "confidence": 0.54
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#12 is parked in the lot",
    "name": "car#12",
    "confidence": 0.42
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#13 is parked in the lot",
    "name": "car#13",
    "confidence": 0.38
   },
   {
    "category": "truck",
    "count": 1,
    "color": "unknown",
    "description": "truck#1 is parked in the lot",
    "name": "truck#1",
    "confidence": 0.38
   },
   {
    "category": "car",
    "count": 1,
    "color": "unknown",
    "description": "car#14 is parked in the lot",
    "name": "car#14",
    "confidence": 0.37
   }
  ],
  "suspicious": false,
  "reason": null
 },
 "stored": false,
 "model": "groq/qwen/qwen3.8-27b"
}
```

### detector list the backend built for 0s
```json
[
 {
  "name": "car#1",
  "category": "car",
  "box": [
   0.678,
   0.813,
   0.062,
   0.081
  ],
  "moving": false,
  "confidence": 0.92
 },
 {
  "name": "car#2",
  "category": "car",
  "box": [
   0.307,
   0.821,
   0.056,
   0.089
  ],
  "moving": false,
  "confidence": 0.89
 },
 {
  "name": "car#3",
  "category": "car",
  "box": [
   0.456,
   0.804,
   0.059,
   0.095
  ],
  "moving": false,
  "confidence": 0.88
 },
 {
  "name": "car#4",
  "category": "car",
  "box": [
   0.538,
   0.809,
   0.057,
   0.103
  ],
  "moving": false,
  "confidence": 0.88
 },
 {
  "name": "car#5",
  "category": "car",
  "box": [
   0.104,
   0.82,
   0.053,
   0.106
  ],
  "moving": false,
  "confidence": 0.85
 },
 {
  "name": "car#6",
  "category": "car",
  "box": [
   0.374,
   0.815,
   0.059,
   0.088
  ],
  "moving": false,
  "confidence": 0.83
 },
 {
  "name": "car#7",
  "category": "car",
  "box": [
   0.611,
   0.809,
   0.078,
   0.101
  ],
  "moving": false,
  "confidence": 0.78
 },
 {
  "name": "car#8",
  "category": "car",
  "box": [
   0.097,
   0.559,
   0.021,
   0.02
  ],
  "moving": false,
  "confidence": 0.69
 },
 {
  "name": "car#9",
  "category": "car",
  "box": [
   0.151,
   0.557,
   0.021,
   0.021
  ],
  "moving": false,
  "confidence": 0.65
 },
 {
  "name": "car#10",
  "category": "car",
  "box": [
   0.729,
   0.699,
   0.088,
   0.076
  ],
  "moving": false,
  "confidence": 0.54
 },
 {
  "name": "car#11",
  "category": "car",
  "box": [
   0.818,
   0.617,
   0.015,
   0.019
  ],
  "moving": false,
  "confidence": 0.54
 },
 {
  "name": "car#12",
  "category": "car",
  "box": [
   0.187,
   0.556,
   0.022,
   0.021
  ],
  "moving": false,
  "confidence": 0.42
 },
 {
  "name": "car#13",
  "category": "car",
  "box": [
   0.619,
   0.623,
   0.03,
   0.041
  ],
  "moving": false,
  "confidence": 0.38
 },
 {
  "name": "truck#1",
  "category": "truck",
  "box": [
   0.728,
   0.7,
   0.089,
   0.075
  ],
  "moving": false,
  "confidence": 0.38
 },
 {
  "name": "car#14",
  "category": "car",
  "box": [
   0.71,
   0.654,
   0.052,
   0.046
  ],
  "moving": false,
  "confidence": 0.37
 }
]
```

### browser -> POST /analyze (frame 12s)
```json
{
 "video_id": "flow-demo-0001",
 "t": 12,
 "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABA... (40 KB JPEG)",
 "history": [
  {
   "t": 0,
   "analysis": {
    "description": "A high-angle view of a parking lot with multiple parked vehicles, including a white van and several cars, under a cloudy sky.",
    "objects": [
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#1 is parked in the lot",
      "name": "car#1",
      "confidence": 0.92
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#2 is parked in the lot",
      "name": "car#2",
      "confidence": 0.89
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#3 is parked in the lot",
      "name": "car#3",
      "confidence": 0.88
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#4 is parked in the lot",
      "name": "car#4",
      "confidence": 0.88
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#5 is parked in the lot",
      "name": "car#5",
      "confidence": 0.85
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#6 is parked in the lot",
      "name": "car#6",
      "confidence": 0.83
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#7 is parked in the lot",
      "name": "car#7",
      "confidence": 0.78
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#8 is parked in the lot",
      "name": "car#8",
      "confidence": 0.69
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#9 is parked in the lot",
      "name": "car#9",
      "confidence": 0.65
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#10 is parked in the lot",
      "name": "car#10",
      "confidence": 0.54
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#11 is parked in the lot",
      "name": "car#11",
      "confidence": 0.54
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#12 is parked in the lot",
      "name": "car#12",
      "confidence": 0.42
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#13 is parked in the lot",
      "name": "car#13",
      "confidence": 0.38
     },
     {
      "category": "truck",
      "count": 1,
      "color": "unknown",
      "description": "truck#1 is parked in the lot",
      "name": "truck#1",
      "confidence": 0.38
     },
     {
      "category": "car",
      "count": 1,
      "color": "unknown",
      "description": "car#14 is parked in the lot",
      "name": "car#14",
      "confidence": 0.37
     }
    ],
    "suspicious": false,
    "reason": null
   }
  }
 ],
 "clock": null,
 "camera_id": "G328",
 "before_image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABA... (40 KB JPEG)",
 "before_gap": 3
}
```

### backend -> openrouter/meta/muse-ember-1.1:free request (vision prompt)
```json
{
 "temperature": 0,
 "max_tokens": 900,
 "messages": [
  {
   "role": "system",
   "content": "You analyse a single frame from a docked security drone's fixed camera watching one property; the camera does not move. Describe the view as it is (only call it aerial or overhead if the camera clearly looks straight down). Describe only what is visible in this frame; do not guess what happened before or after. You may get the object detector's list of people and vehicles as JSON: name (its category first), box (centre x, y and width, height as fractions of the image; 0, 0 is top left), moving (true, false, or null when unknown: then compare with the earlier image yourself). It is the source for people and vehicles: give exactly one object per entry, with its name, its category and count 1, and add the colour and what it is or is doing in at most 6 words (e.g. 'parked in front row'); do not add people or vehicles it does not list, and use the names in description (e.g. 'car#14 is driving away'). Names with # are tracker IDs that stay the same all video. Without a detector list, list the people and vehicles you can see; group similar objects in the same area into one entry with a count (e.g. 12 people on the beach is one entry, count 12), at most 10 entries. Give a colour only when it is clearly visible, and never name a vehicle make or model unless a badge or very distinctive shape makes it certain. Set suspicious to true only when something visible needs a security person's attention, and say why. description is exactly one sentence. reason is null when suspicious is false. You may get earlier frames' analyses as JSON in the same schema as your answer (oldest first, t in seconds). In description, do not restate the unchanged background: say only what is new or happening now (who or what arrived, left or moved, or what someone is doing), e.g. 'a person walks from the van towards the building'. If nothing changed, description is 'No change.' Every object has a name. When an object is one from an earlier frame, copy its name exactly, and use that name in description (e.g. 'the white SUV from before is now driving away', not 'a white car'). objects always lists everything visible now, changed or not. Without earlier frames, describe the whole scene in one sentence. Never report anything not visible now. You may also get an earlier image from the same camera a few seconds before the current one, because motion was detected. Use it only to say what moved: say in the description and the object's description which vehicle or person is moving and where (e.g. 'a maroon car is driving from left to right along the road'), or that something arrived or left. List only objects visible in the current (last) image."
  },
  {
   "role": "user",
   "content": [
    {
     "type": "text",
     "text": "Earlier frames (JSON, oldest first):\n[{\"t\": 0.0, \"analysis\": {\"description\": \"A high-angle view of a parking lot with multiple parked vehicles, including a white van and several cars, under a cloudy sky.\", \"objects\": [{\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#1 is parked in the lot\", \"name\": \"car#1\", \"confidence\": 0.92}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#2 is parked in the lot\", \"name\": \"car#2\", \"confidence\": 0.89}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#3 is parked in the lot\", \"name\": \"car#3\", \"confidence\": 0.88}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#4 is parked in the lot\", \"name\": \"car#4\", \"confidence\": 0.88}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#5 is parked in the lot\", \"name\": \"car#5\", \"confidence\": 0.85}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#6 is parked in the lot\", \"name\": \"car#6\", \"confidence\": 0.83}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#7 is parked in the lot\", \"name\": \"car#7\", \"confidence\": 0.78}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#8 is parked in the lot\", \"name\": \"car#8\", \"confidence\": 0.69}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#9 is parked in the lot\", \"name\": \"car#9\", \"confidence\": 0.65}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#10 is parked in the lot\", \"name\": \"car#10\", \"confidence\": 0.54}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#11 is parked in the lot\", \"name\": \"car#11\", \"confidence\": 0.54}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#12 is parked in the lot\", \"name\": \"car#12\", \"confidence\": 0.42}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#13 is parked in the lot\", \"name\": \"car#13\", \"confidence\": 0.38}, {\"category\": \"truck\", \"count\": 1, \"color\": \"unknown\", \"description\": \"truck#1 is parked in the lot\", \"name\": \"truck#1\", \"confidence\": 0.38}, {\"category\": \"car\", \"count\": 1, \"color\": \"unknown\", \"description\": \"car#14 is parked in the lot\", \"name\": \"car#14\", \"confidence\": 0.37}], \"suspicious\": false, \"reason\": null}}]\n\nObject detector, current image (JSON):\n[{\"name\":\"car#1\",\"box\":[0.68,0.81,0.06,0.08],\"moving\":false},{\"name\":\"car#2\",\"box\":[0.31,0.82,0.06,0.09],\"moving\":false},{\"name\":\"car#3\",\"box\":[0.46,0.8,0.06,0.1],\"moving\":false},{\"name\":\"car#4\",\"box\":[0.54,0.81,0.06,0.1],\"moving\":false},{\"name\":\"car#5\",\"box\":[0.1,0.82,0.05,0.1],\"moving\":false},{\"name\":\"car#6\",\"box\":[0.37,0.81,0.06,0.09],\"moving\":false},{\"name\":\"car#7\",\"box\":[0.61,0.81,0.08,0.1],\"moving\":false},{\"name\":\"car#8\",\"box\":[0.1,0.56,0.02,0.02],\"moving\":false},{\"name\":\"car#9\",\"box\":[0.15,0.56,0.02,0.02],\"moving\":false},{\"name\":\"car#10\",\"box\":[0.73,0.7,0.09,0.08],\"moving\":false},{\"name\":\"car#11\",\"box\":[0.82,0.62,0.02,0.02],\"moving\":false},{\"name\":\"car#12\",\"box\":[0.19,0.56,0.02,0.02],\"moving\":false},{\"name\":\"car#13\",\"box\":[0.62,0.62,0.03,0.04],\"moving\":false},{\"name\":\"truck#1\",\"box\":[0.73,0.7,0.09,0.07],\"moving\":false},{\"name\":\"car#14\",\"box\":[0.71,0.65,0.05,0.04],\"moving\":false},{\"name\":\"car#15\",\"box\":[0.04,0.77,0.05,0.07],\"moving\":true}]\n\nAnalyse the current frame."
    },
    {
     "type": "text",
     "text": "Earlier image, 3 s before (motion detected since):"
    },
    {
     "type": "image_url",
     "image_url": {
      "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABA... (40 KB JPEG)"
     }
    },
    {
     "type": "text",
     "text": "Current image:"
    },
    {
     "type": "image_url",
     "image_url": {
      "url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABA... (40 KB JPEG)"
     }
    }
   ]
  }
 ]
}
```

### openrouter/meta/muse-ember-1.1:free raw reply after 27.4s
```json
{
 "content": "{\"description\": \"car#15 is driving into the frame from the left along the parking lot road.\", \"objects\": [{\"category\": \"car\", \"count\": 1, \"color\": \"silver\", \"description\": \"car#1 is parked in front row\", \"name\": \"car#1\", \"confidence\": 0.92}, {\"category\": \"car\", \"count\": 1, \"color\": \"tan\", \"description\": \"car#2 is parked in front row\", \"name\": \"car#2\", \"confidence\": 0.89}, {\"category\": \"car\", \"count\": 1, \"color\": \"white\", \"description\": \"car#3 is parked in front row\", \"name\": \"car#3\", \"confidence\": 0.88}, {\"category\": \"car\", \"count\": 1, \"color\": \"gray\", \"description\": \"car#4 is parked in front row\", \"name\": \"car#4\", \"confidence\": 0.88}, {\"category\": \"car\", \"count\": 1, \"color\": \"black\", \"description\": \"car#5 is parked in front row\", \"name\": \"car#5\", \"confidence\": 0.85}, {\"category\": \"car\", \"count\": 1, \"color\": \"tan\", \"description\": \"car#6 is parked in front row\", \"name\": \"car#6\", \"confidence\": 0.83}, {\"category\": \"car\", \"count\": 1, \"color\": \"gray\", \"description\": \"car#7 is parked in front row\", \"name\": \"car#7\", \"confidence\": 0.78}, {\"category\": \"car\", \"count\": 1, \"color\": null, \"description\": \"car#8 is parked in background\", \"name\": \"car#8\", \"confidence\": 0.69}, {\"category\": \"car\", \"count\": 1, \"color\": null, \"description\": \"car#9 is parked in background\", \"name\": \"car#9\", \"confidence\": 0.65}, {\"category\": \"car\", \"count\": 1, \"color\": \"white\", \"description\": \"car#10 is parked near white van\", \"name\": \"car#10\", \"confidence\": 0.54}, {\"category\": \"car\", \"count\": 1, \"color\": null, \"description\": \"car#11 is parked in background\", \"name\": \"car#11\", \"confidence\": 0.54}, {\"category\": \"car\", \"count\": 1, \"color\": null, \"description\": \"car#12 is parked in background\", \"name\": \"car#12\", \"confidence\": 0.42}, {\"category\": \"car\", \"count\": 1, \"color\": \"white\", \"description\": \"car#13 is parked near building\", \"name\": \"car#13\", \"confidence\": 0.38}, {\"category\": \"truck\", \"count\": 1, \"color\": \"white\", \"description\": \"truck#1 is parked on right side\", \"name\": \"truck#1\", \"confidence\": 0.38}, {\"category\": \"car\", \"count\": 1, \"color\": null, \"description\": \"car#14 is parked near white van\", \"name\": \"car#14\", \"confidence\": 0.37}, {\"category\": \"car\", \"count\": 1, \"color\": \"white\", \"description\": \"car#15 is driving into frame\", \"name\": \"car#15\", \"confidence\": 0.85}], \"suspicious\": false, \"reason\": null}",
 "tool_calls": []
}
```

### POST /analyze reply (200, 44.4s total)
```json
{
 "t": 12.0,
 "analysis": {
  "description": "car#15 is driving into the frame from the left along the parking lot road.",
  "objects": [
   {
    "category": "car",
    "count": 1,
    "color": "silver",
    "description": "car#1 is parked in front row",
    "name": "car#1",
    "confidence": 0.92
   },
   {
    "category": "car",
    "count": 1,
    "color": "tan",
    "description": "car#2 is parked in front row",
    "name": "car#2",
    "confidence": 0.89
   },
   {
    "category": "car",
    "count": 1,
    "color": "white",
    "description": "car#3 is parked in front row",
    "name": "car#3",
    "confidence": 0.88
   },
   {
    "category": "car",
    "count": 1,
    "color": "gray",
    "description": "car#4 is parked in front row",
    "name": "car#4",
    "confidence": 0.89
   },
   {
    "category": "car",
    "count": 1,
    "color": "black",
    "description": "car#5 is parked in front row",
    "name": "car#5",
    "confidence": 0.84
   },
   {
    "category": "car",
    "count": 1,
    "color": "tan",
    "description": "car#6 is parked in front row",
    "name": "car#6",
    "confidence": 0.82
   },
   {
    "category": "car",
    "count": 1,
    "color": "gray",
    "description": "car#7 is parked in front row",
    "name": "car#7",
    "confidence": 0.75
   },
   {
    "category": "car",
    "count": 1,
    "color": null,
    "description": "car#8 is parked in background",
    "name": "car#8",
    "confidence": 0.7
   },
   {
    "category": "car",
    "count": 1,
    "color": null,
    "description": "car#9 is parked in background",
    "name": "car#9",
    "confidence": 0.63
   },
   {
    "category": "car",
    "count": 1,
    "color": "white",
    "description": "car#10 is parked near white van",
    "name": "car#10",
    "confidence": 0.53
   },
   {
    "category": "car",
    "count": 1,
    "color": null,
    "description": "car#11 is parked in background",
    "name": "car#11",
    "confidence": 0.59
   },
   {
    "category": "car",
    "count": 1,
    "color": null,
    "description": "car#12 is parked in background",
    "name": "car#12",
    "confidence": 0.39
   },
   {
    "category": "car",
    "count": 1,
    "color": "white",
    "description": "car#13 is parked near building",
    "name": "car#13",
    "confidence": 0.37
   },
   {
    "category": "truck",
    "count": 1,
    "color": "white",
    "description": "truck#1 is parked on right side",
    "name": "truck#1",
    "confidence": 0.37
   },
   {
    "category": "car",
    "count": 1,
    "color": null,
    "description": "car#14 is parked near white van",
    "name": "car#14",
    "confidence": 0.37
   },
   {
    "category": "car",
    "count": 1,
    "color": "white",
    "description": "car#15 is driving into frame",
    "name": "car#15",
    "confidence": 0.87
   }
  ],
  "suspicious": false,
  "reason": null
 },
 "stored": false,
 "model": "openrouter/meta/muse-ember-1.1:free"
}
```

### detector list the backend built for 12s
```json
[
 {
  "name": "car#1",
  "category": "car",
  "box": [
   0.678,
   0.812,
   0.061,
   0.08
  ],
  "moving": false,
  "confidence": 0.92
 },
 {
  "name": "car#2",
  "category": "car",
  "box": [
   0.307,
   0.821,
   0.056,
   0.089
  ],
  "moving": false,
  "confidence": 0.89
 },
 {
  "name": "car#3",
  "category": "car",
  "box": [
   0.455,
   0.804,
   0.06,
   0.096
  ],
  "moving": false,
  "confidence": 0.89
 },
 {
  "name": "car#4",
  "category": "car",
  "box": [
   0.539,
   0.81,
   0.057,
   0.103
  ],
  "moving": false,
  "confidence": 0.89
 },
 {
  "name": "car#5",
  "category": "car",
  "box": [
   0.104,
   0.82,
   0.053,
   0.105
  ],
  "moving": false,
  "confidence": 0.84
 },
 {
  "name": "car#6",
  "category": "car",
  "box": [
   0.374,
   0.815,
   0.059,
   0.088
  ],
  "moving": false,
  "confidence": 0.83
 },
 {
  "name": "car#7",
  "category": "car",
  "box": [
   0.611,
   0.808,
   0.079,
   0.102
  ],
  "moving": false,
  "confidence": 0.72
 },
 {
  "name": "car#8",
  "category": "car",
  "box": [
   0.097,
   0.559,
   0.021,
   0.02
  ],
  "moving": false,
  "confidence": 0.7
 },
 {
  "name": "car#9",
  "category": "car",
  "box": [
   0.151,
   0.556,
   0.02,
   0.021
  ],
  "moving": false,
  "confidence": 0.63
 },
 {
  "name": "car#10",
  "category": "car",
  "box": [
   0.729,
   0.699,
   0.089,
   0.076
  ],
  "moving": false,
  "confidence": 0.51
 },
 {
  "name": "car#11",
  "category": "car",
  "box": [
   0.818,
   0.617,
   0.016,
   0.021
  ],
  "moving": false,
  "confidence": 0.64
 },
 {
  "name": "car#12",
  "category": "car",
  "box": [
   0.187,
   0.557,
   0.021,
   0.019
  ],
  "moving": false,
  "confidence": 0.39
 },
 {
  "name": "car#13",
  "category": "car",
  "box": [
   0.619,
   0.622,
   0.03,
   0.04
  ],
  "moving": false,
  "confidence": 0.37
 },
 {
  "name": "truck#1",
  "category": "truck",
  "box": [
   0.729,
   0.7,
   0.089,
   0.075
  ],
  "moving": false,
  "confidence": 0.38
 },
 {
  "name": "car#14",
  "category": "car",
  "box": [
   0.711,
   0.652,
   0.053,
   0.04
  ],
  "moving": false,
  "confidence": 0.35
 },
 {
  "name": "car#17",
  "category": "car",
  "box": [
   0.788,
   0.611,
   0.02,
   0.028
  ],
  "moving": false,
  "confidence": 0.36
 },
 {
  "name": "car#16",
  "category": "car",
  "box": [
   0.697,
   0.626,
   0.031,
   0.026
  ],
  "moving": false,
  "confidence": 0.37
 },
 {
  "name": "car#15",
  "category": "car",
  "box": [
   0.035,
   0.765,
   0.047,
   0.075
  ],
  "moving": true,
  "confidence": 0.7
 }
]
```

### browser -> GET /track/{id} reply (poll every 2 s; boxes trimmed to 2 objects x 2 points)
```json
{
 "status": "running",
 "progress": 0.093,
 "events": [
  {
   "t": 0.0,
   "kind": "in_view",
   "subject": null,
   "text": "In view at the start: car#1, car#2, car#3, car#4, car#5, car#6, car#7, car#8, car#9, car#10, car#11, car#12, car#13, truck#1, car#14, car#17, car#16",
   "clock": null
  },
  {
   "t": 12.0,
   "kind": "arrived",
   "subject": "car#15",
   "text": "car#15 entered",
   "clock": null
  },
  {
   "t": 25.8,
   "kind": "arrived",
   "subject": "car#18",
   "text": "car#18 entered",
   "clock": null
  },
  {
   "t": 26.0,
   "kind": "left",
   "subject": "car#15",
   "text": "car#15 went out of view",
   "clock": null
  }
 ],
 "seen": 28.0,
 "boxes": [
  {
   "name": "car#1",
   "cls": "car",
   "conf": 0.92,
   "pts": [
    [
     0.0,
     0.6779,
     0.8132,
     0.0617,
     0.0811
    ],
    [
     0.2,
     0.6779,
     0.8131,
     0.0617,
     0.0811
    ]
   ]
  },
  {
   "name": "car#2",
   "cls": "car",
   "conf": 0.89,
   "pts": [
    [
     0.0,
     0.3068,
     0.8212,
     0.0555,
     0.0895
    ],
    [
     0.2,
     0.3068,
     0.8211,
     0.0554,
     0.0894
    ]
   ]
  }
 ]
}
```
