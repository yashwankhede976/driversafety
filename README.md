# Driver Safety Monitor

A real-time driver drowsiness detector. It watches the driver through a webcam. If the driver's eyes stay closed too long, it sounds an alarm and can send an SMS alert through Twilio.

It uses classic computer vision (OpenCV Haar cascades plus a pixel-based eye-openness check). It does not use deep learning or a GPU, so it runs on an ordinary laptop.

---

## Table of contents

1. [Features](#features)
2. [How it works](#how-it-works)
3. [Algorithms used](#algorithms-used)
4. [Project structure](#project-structure)
5. [Requirements](#requirements)
6. [Setup and run](#setup-and-run)
7. [Web dashboard](#web-dashboard)
8. [Configuration](#configuration)
9. [Enabling SMS alerts (Twilio)](#enabling-sms-alerts-twilio)
10. [On-screen display (HUD)](#on-screen-display-hud)
11. [Threading model](#threading-model)
12. [Platform notes](#platform-notes)
13. [Limitations](#limitations)
14. [Troubleshooting](#troubleshooting)

---

## Features

- Live webcam face and eye detection for frontal, left-profile, and right-profile views.
- Open/closed eye classification. Detecting an eye region is not enough, because the eye cascade also fires on closed eyes.
- Continuous beep alarm after the eyes have been closed for 3 seconds.
- SMS alert to a configured phone number after the eyes have been closed for 5 seconds (Twilio).
- Three consecutive open-eye frames reset the alarm. SMS attempts have a five-minute cooldown.
- Responsive local web dashboard with live annotated video, controls, status cards, alarm feedback, and SMS state.
- Classic OpenCV desktop window remains available.
- Runs on Windows and macOS (macOS uses a small `afplay`-based beep stand-in).

---

## How it works

For every camera frame the program runs this pipeline:

```
Camera frame
   │
   ▼
Mirror flip → Grayscale → Low-light boost (gamma) → Local contrast (CLAHE)
   │       (near-black frame → "Too dark", nothing else runs)
   │
   ▼
Frontal face detection; profile fallback for left/right views
   │
   ▼
Select largest face → take the eye band (20–65 % of face height), enlarge 2×
   │
   ▼
Eye detection (Haar cascade) → filter out tiny detections
   │
   ▼
First ~1 s: learn the driver's open-eye contrast (calibration)
After that: eye open if its contrast is near that baseline
   │
   ▼
Are open eyes confirmed for 3 consecutive frames?
   ├── yes → reset timer and stop alarm
   └── no  → start or advance the "eyes closed" timer
                 ├── ≥ 3 s → start beep alarm thread
                 └── ≥ 5 s → send SMS (subject to 5-minute cooldown)
   │
   ▼
Draw HUD → show window → check for Q / ESC
```

If no face is found, the HUD reports "Face Not Detected" and clears the closed-eye timer. This avoids sending a false SMS when nobody is in view. Only the largest face is tracked so a passenger cannot reset the driver's timer.

---

## Algorithms used

### 1. Viola-Jones object detection (Haar cascade classifiers)

Face detection uses `haarcascade_frontalface_default.xml` first. If it finds nothing, `haarcascade_profileface.xml` scans the frame and a mirrored copy, covering left and right profiles. Eye detection uses `haarcascade_eye.xml`, with `haarcascade_eye_tree_eyeglasses.xml` as a fallback. All detectors call `cv2.CascadeClassifier.detectMultiScale`. The cascade method combines four ideas:

| Component | What it does |
|---|---|
| **Haar-like features** | Simple rectangular patterns that compare the sum of pixel intensities in adjacent regions. For example, the eye area is usually darker than the cheeks. |
| **Integral image** | A precomputed table that lets any rectangle sum be calculated in constant time. This makes thousands of features fast enough for real time. |
| **AdaBoost** | During training, it picks the few most useful features out of a very large pool and combines many weak classifiers into one strong classifier. |
| **Cascade of classifiers** | The strong classifiers are chained in stages. Early stages are cheap and reject most non-face windows quickly. Only promising windows reach the later, more expensive stages. |

Parameters used in the code:

| Use | `scaleFactor` | `minNeighbors` | `minSize` |
|---|---|---|---|
| Frontal/profile face | 1.2 | 5 | (120, 120) |
| Frontal eye (on 2× band) | 1.1 | 4 | (30, 30) |
| Profile eye (on 2× band) | 1.1 | 3 | (30, 30) |

- **Multi-scale sliding window.** The detector slides a window over the image and repeats at several image scales. `scaleFactor` is the size step between scales.
- **Neighbor grouping (a form of non-maximum suppression).** True objects produce many overlapping detections. `minNeighbors` keeps only candidates supported by enough overlapping hits, which removes false positives.

### 2. Low-light preprocessing

`preprocess()` in `driver_safety.py` turns each grayscale frame into two images:

- **Brightened frame.** A gamma curve lifts dark frames toward a mean grey level of 110 (`TARGET_BRIGHTNESS`). Gamma brightens shadows more than highlights, so a face in a dark room keeps its shape. Frames that are already bright are left unchanged. This image is used to measure eye contrast.
- **Detection frame.** The brightened frame plus CLAHE (contrast-limited adaptive histogram equalization). CLAHE works on small tiles, so it handles a face lit from one side better than equalizing the whole frame. The Haar cascades run on this image.

If the raw frame's mean brightness is below 10 (`LOW_LIGHT_BRIGHTNESS`), the app reports "Too dark" and skips detection. This stops a black frame from being read as closed eyes, which would start the alarm and the SMS.

### 3. Region-of-interest (ROI) restriction

The eye detector searches only the **eye band**: 20 % to 65 % of the face box height (`EYE_BAND_TOP`, `EYE_BAND_BOTTOM`). The Haar face box starts high on the forehead, so the top half of the box is mostly forehead. The band is enlarged 2× (`EYE_UPSCALE`) before the eye cascade runs, because at normal laptop distance an eye is only about 20 px wide. Restricting the search does two things:
- It speeds up detection by searching a smaller area.
- It removes false eye detections on the nose and mouth.

### 4. Eye-openness classification (per-driver calibration)

The Haar eye cascade finds the eye **region**. It does not tell open from closed. Fixed open/closed thresholds failed in testing: in a dim room with glare on glasses, open eyes never passed them.

Instead, `EyeCalibrator` in `driver_safety.py` learns each driver's own open-eye look:

1. For each eye box, compute the **contrast**: the standard deviation of pixel intensity in the centre of the patch. An open eye has a dark iris next to brighter sclera and skin, so its contrast is higher than a closed lid's.
2. **Calibration.** For the first 20 frames in which an eye is found (`CALIBRATION_FRAMES`, about 1 second), record the contrast. The median becomes the driver's baseline. During calibration the HUD shows "Calibrating" and the closed-eye timer does not run, so **keep your eyes open and look at the camera right after starting**.
3. **Classification.** After calibration, an eye counts as **open** when its contrast is at least 80 % of the baseline (`EYE_OPEN_CONTRAST_RATIO`). A frame with no eye found counts as closed, because the cascade often loses an eye once the lid shuts.
4. **Lighting changes.** Contrast rises and falls with light, so if the frame brightness changes by more than 2× from calibration (`RECALIBRATE_BRIGHTNESS_FACTOR`), calibration restarts automatically.

This is a hand-tuned detector, not a trained neural network. Brief detector gaps reuse the last face box for up to eight frames so a head turn does not immediately reset monitoring.

### 5. Time-based state machine (drowsiness logic)

The program keeps a timestamp `eyes_closed_since`:

| State | Condition | Action |
|---|---|---|
| Eyes open | An open eye is found for 3 consecutive frames | Clear the timer and stop the alarm |
| Eyes closed | A face is present but no open eye is confirmed | Start the timer if it is not running, then compute `closed_duration` |
| Alarm | `closed_duration ≥ ALARM_SECONDS` (3 s) | Start the beep thread (once) |
| SMS | `closed_duration ≥ SMS_SECONDS` (5 s) | Request an SMS unless the 5-minute cooldown is active |

The SMS worker returns its result through a thread-safe queue. The HUD distinguishes sending, sent, failed, and cooldown states.

### 6. Image processing for the display

- `cv2.flip(frame, 1)`: horizontal mirror, so the display behaves like a mirror.
- `cv2.cvtColor(..., COLOR_BGR2GRAY)`: grayscale conversion for the detectors.
- `cv2.addWeighted`: alpha blending, used to draw the translucent dark banner behind the status text.
- Drawing primitives (`rectangle`, `circle`, `putText`) for the face box, eye markers, progress bar, and badges.

---

## Project structure

```
driverSafety/
├── driver_safety.py   # Detection, eye scoring, alarms, SMS, and desktop HUD
├── web_app.py         # Local Flask server, camera worker, status API, and MJPEG stream
├── templates/         # Dashboard HTML
├── static/            # Dashboard CSS and JavaScript
├── run.py             # Desktop launcher with Twilio configuration checks
├── sound_fallback.py  # Beep stand-in used on non-Windows systems
├── requirements.txt   # Python dependencies
├── tests/             # Eye, face, tracking, and configuration tests
├── .env.example       # Template for Twilio credentials (copy to .env)
├── .gitignore
└── README.md
```

| File | Role |
|---|---|
| `driver_safety.py` | Contains multi-view face detection, short-term face tracking, eye scoring, alarms, SMS handling, the desktop HUD, and the desktop camera loop. |
| `web_app.py` | Runs one background camera worker and exposes the local dashboard, MJPEG stream, and non-sensitive status/start/stop API. |
| `templates/` and `static/` | Responsive dashboard interface. It contains no API keys, phone numbers, third-party scripts, or external assets. |
| `run.py` | Checks the Twilio settings that `driver_safety.py` loaded, turns SMS off with a warning if any are missing or malformed, then calls `driver_safety.main()`. |
| `sound_fallback.py` | Provides `Beep(frequency, duration)` using `afplay` and the system "Ping" sound. `driver_safety.py` imports it only when not running on Windows, where the real `winsound` module is used. |

---

## Requirements

- Python 3.9 or newer (developed on 3.14)
- A webcam
- `opencv-python` below version 5. OpenCV 5.0 ships an empty `data/` folder, so the Haar cascade XML files that this app loads are missing.
- `twilio`
- `Flask` for the local web dashboard
- On macOS: camera permission for your terminal app

---

## Setup and run

```bash
# 1. Go to the project
cd driverSafety

# 2. Create a virtual environment
python3 -m venv .venv

# 3. Install dependencies
.venv/bin/python -m pip install -r requirements.txt

# 4. Run the web dashboard
.venv/bin/python web_app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), then press **Start monitoring**.

To use the original desktop window instead:

```bash
.venv/bin/python run.py
```

Run the automated checks without opening the camera:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

On Windows, use `.venv\Scripts\python` in place of `.venv/bin/python`. You can also run `driver_safety.py` directly once the Twilio values are set (see below).

**Desktop controls:** press `Q` or `ESC` in the video window to quit.

---

## Web dashboard

The Flask server binds to `127.0.0.1` by default, so other devices cannot access it. One background worker owns the webcam and shares its latest annotated frame with all browser tabs.

The browser receives only:

- JPEG camera frames with detection annotations.
- Face view, eye state, timer, alarm state, and SMS delivery state.
- A boolean indicating whether SMS is configured.

Twilio credentials and phone numbers remain inside the Python process and are never returned by the API. A random per-process dashboard token protects the status, control, and video endpoints from cross-origin pages, and Flask accepts only loopback hostnames to prevent DNS-rebinding access. The five-minute SMS cooldown remains active when monitoring is stopped and restarted within the same server process. The dashboard loads no third-party scripts, fonts, analytics, or remote assets. Do not change the bind address or trusted-host list for public access without adding authentication, HTTPS, and CSRF protection.

Optional server settings can be supplied as ordinary environment variables:

```bash
CAMERA_INDEX=0 WEB_PORT=5000 .venv/bin/python web_app.py
```

Stop monitoring from the dashboard before terminating the server with `Ctrl+C`.

---

## Configuration

All settings are constants near the top of `driver_safety.py`.

| Constant | Default | Meaning |
|---|---|---|
| `ALARM_SECONDS` | `3` | Seconds of closed eyes before the beep alarm starts |
| `SMS_SECONDS` | `5` | Seconds of closed eyes before the SMS is sent |
| `BEEP_FREQ` | `1000` | Beep frequency in Hz (Windows only; ignored by the macOS shim) |
| `BEEP_DURATION` | `400` | Length of each beep in ms |
| `BEEP_PAUSE` | `100` | Pause between beeps in ms |
| `MIN_EYE_AREA` | `900` | Minimum eye box area in px². Smaller detections are ignored |
| `TARGET_BRIGHTNESS` | `110` | Mean grey level that dark frames are brightened toward |
| `LOW_LIGHT_BRIGHTNESS` | `10` | Below this mean grey level the frame is reported as too dark |
| `EYE_BAND_TOP` / `EYE_BAND_BOTTOM` | `0.20` / `0.65` | Part of the face box height searched for eyes |
| `EYE_UPSCALE` | `2.0` | Enlargement of the eye band before eye detection |
| `CALIBRATION_FRAMES` | `20` | Eye-visible frames used to learn the open-eye baseline |
| `EYE_OPEN_CONTRAST_RATIO` | `0.80` | An eye is open if its contrast is at least this fraction of the baseline |
| `RECALIBRATE_BRIGHTNESS_FACTOR` | `2.0` | Recalibrate when frame brightness changes by more than this factor |
| `OPEN_CONFIRM_FRAMES` | `3` | Consecutive open-eye frames required to clear an alert |
| `SMS_COOLDOWN_SECONDS` | `300` | Minimum time between SMS attempts |

**Tuning the openness check:**
- Closed eyes still look open: raise `EYE_OPEN_CONTRAST_RATIO` (for example 0.85).
- Open eyes are wrongly seen as closed: lower it (for example 0.70).
- Either way, make sure your eyes were open during calibration. Stop and start monitoring to recalibrate.

---

## Enabling SMS alerts (Twilio)

`driver_safety.py` reads the Twilio settings from environment variables or from a `.env` file in the project folder. When started through `run.py`, a missing or badly formatted value is reported at startup and the SMS step is skipped. The rest of the app keeps working.

To send real SMS messages:

1. Create a [Twilio](https://www.twilio.com) account and get your Account SID, Auth Token, and a Twilio phone number.
2. Copy the example file and fill in your values:
   ```bash
   cp .env.example .env
   ```
   ```
   TWILIO_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
   TWILIO_TOKEN=your_auth_token
   TWILIO_FROM=+15551234567
   ALERT_TO=+919876543210
   ```
   Phone numbers must be in E.164 format: a `+`, the country code, and the number, with no spaces or dashes.
3. Run `.venv/bin/python run.py`. If no warning appears at startup, SMS is enabled.

`.env` is listed in `.gitignore`. **Never commit your Twilio credentials to GitHub.** On a Twilio trial account you can only message numbers you have verified in the Twilio console.

---

## On-screen display (HUD)

| Element | Meaning |
|---|---|
| Green text "Eyes Open - Safe" | Open eyes confirmed across three frames |
| Orange text "Eyes Closed N.Ns" | Eyes closed, alarm not yet started |
| Yellow text "Calibrating - Eyes Open" | Learning your open-eye baseline (about 1 s) |
| Orange text "Too Dark - Add Light" | Frame too dark to judge the eyes |
| Red text "WARNING: EYES CLOSED!" | Alarm active |
| Light blue box | Detected face |
| Green circle on an eye | Eye classified as open |
| Red circle on an eye | Eye region found but classified as closed |
| Yellow circle on an eye | Eye found during calibration |
| Bottom progress bar and "Alarm in N.Ns" | Countdown to the alarm |
| Top-right badge | Shows the SMS threshold, sending, sent, failed, or cooldown state |
| Flashing red border | Alarm is sounding |

---

## Threading model

- **Main thread:** reads frames, runs detection, updates the state machine, draws the display.
- **`AlarmThread`:** a daemon thread that loops `winsound.Beep(...)` until a `threading.Event` is set. Beeping is blocking, so it runs off the main thread to keep the video smooth.
- **SMS thread:** a daemon thread per alert, so the network call to Twilio does not freeze the video. It reports success or failure through a queue.

Daemon threads end automatically when the program exits.

---

## Platform notes

- `winsound` is a Windows-only standard library module. On other systems, `sound_fallback.py` takes its place and plays the system Ping sound with `afplay`.
- On first launch, macOS asks for camera permission. Grant it under System Settings → Privacy & Security → Camera.

---

## Limitations

- **Heuristic openness check.** The open-eye baseline is learned per driver, but it assumes the eyes were open during calibration. Results still depend on camera quality, lighting, and face distance.
- **Sunglasses and heavy glasses glare** can hide the eyes and cause false "closed" readings.
- **Distance.** Faces narrower than 120 px in the 640×480 frame are ignored. Sit about an arm's length from the camera. Across a room, or with a hand or cup covering the face, no face is found.
- **Very dark rooms.** Brightening helps, but a webcam cannot see a face in near-darkness. Real driver monitors use infrared cameras.
- **Limited profile range.** Left and right profiles are supported, but extreme rotation, a fully turned-away head, or an occluded visible eye can still produce "Face Not Detected".
- **Limited smoothing.** Opening requires three consecutive positive frames, but the heuristic can still be affected by camera noise and lighting.
- **Not a certified safety device.** This is an educational project. Do not rely on it as the only safeguard against drowsy driving.

### Possible improvements

- Eye Aspect Ratio (EAR) from facial landmarks (MediaPipe or dlib), which is the standard method for blink and drowsiness detection.
- A small CNN trained to classify open and closed eyes.
- Yawn and head-pose (nodding) detection.
- Validate and tune thresholds with labeled recordings under different lighting and eyewear conditions.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot open camera.` | Grant camera permission to your terminal app and make sure no other app is using the camera. |
| `RuntimeError: Cascade files not found` | Install OpenCV 4.x: `pip install "opencv-python<5"`. |
| `SMS alerts are DISABLED` at startup | Create `.env` from `.env.example` and fill in all four Twilio values. |
| No sound on macOS | Check system volume. The shim uses `/System/Library/Sounds/Ping.aiff` through `afplay`. |
| Closed eyes still read as open (or the reverse) | Restart monitoring with your eyes open to recalibrate. If it persists, adjust `EYE_OPEN_CONTRAST_RATIO` (see [Configuration](#configuration)). |
| "Face not detected" while you are in view | Sit about an arm's length from the camera, face it directly, and keep your hands away from your face. |
| "Too dark" | Turn on a light in front of you. Light behind you leaves your face in shadow. |
| SMS status shows "Failed" | On a Twilio trial account, verify the `ALERT_TO` number in the Twilio console. Also check the SID and token in `.env`. |
