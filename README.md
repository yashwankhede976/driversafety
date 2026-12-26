# Driver Safety Monitor

A real-time driver drowsiness detector. It watches the driver through a webcam. If the driver's eyes stay closed too long, it sounds an alarm and can send an SMS alert through Twilio.

It uses classic computer vision (OpenCV Haar cascades plus a per-driver eye-contrast calibration). It does not use deep learning or a GPU, so it runs on an ordinary laptop.

---

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env          # optional: only needed for SMS alerts
.venv/bin/python web_app.py   # then open http://127.0.0.1:5000
```

Press **Start monitoring**. This installs the basic (Haar) mode. For the much more accurate landmark mode, follow [Accurate mode](#accurate-mode-recommended) below.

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

## Tech stack

| Part | Technology |
|---|---|
| Detection | Python, OpenCV Haar cascades, NumPy |
| Dashboard backend | Flask (local server, MJPEG video stream) |
| Dashboard frontend | HTML, CSS and plain JavaScript, no external assets |
| SMS alerts | Twilio |
| Tests | Python `unittest` |

---

## How it works

For every camera frame the program runs this pipeline:

```
Camera frame
   │
   ▼
Mirror flip → Grayscale → Histogram equalization
   │
   ▼
Frontal face detection; profile fallback for left/right views
   │
   ▼
Select largest face → take its upper half (the eye region)
   │
   ▼
Eye detection (Haar cascade) → filter out tiny detections
   │
   ▼
Open/closed check on each eye patch (contrast + dark-pixel ratio)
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

### Accurate mode: landmark eye state

`landmark_eyes.py` runs MediaPipe's Face Landmarker, which returns 478 face landmarks and blendshape scores for each video frame. Two numbers decide whether the eyes are closed:

- **Eye aspect ratio (EAR).** Eyelid opening divided by eye width, from six landmarks per eye: `(|p2-p6| + |p3-p5|) / (2 * |p1-p4|)`. It measures the eye's shape, so it does not depend on skin tone, glare on glasses, or how dark the iris looks.
- **Blink score.** The model's `eyeBlinkLeft` and `eyeBlinkRight` outputs, averaged. They respond to the eyelid directly.

Measured on live video, open eyes read EAR about 0.27 to 0.36 and blink score below 0.12. Shut eyes read EAR about 0.03 and blink score about 0.7. The two clusters are far apart, so the thresholds are not delicate.

A small filter with **hysteresis** turns the numbers into a state. Eyes close when blink score is above 0.55 or EAR is below 0.12. They reopen only when blink score is below 0.35 and EAR is above 0.18. A half-closed lid therefore cannot flicker between states. If landmarks drop out for a few frames (a quick head turn), the last state is held instead of flipping.

Head turn is estimated from the nose position between the cheeks and labeled frontal, left-profile or right-profile. Raw frames are fed to the model. Brightening them first was tested and made detection worse in very dark frames, because it amplifies noise.

**Where it does not help.** The model needs to see the face. A hand over the face, a head turned far away, or a room too dark for the webcam still gives no result, and the app reports that instead of guessing.

The sections below describe the Haar method used in basic mode and as the fallback.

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
| Frontal eye | 1.1 | 6 | (30, 30) |
| Profile eye | 1.1 | 4 | (30, 30) |

- **Multi-scale sliding window.** The detector slides a window over the image and repeats at several image scales. `scaleFactor` is the size step between scales.
- **Neighbor grouping (a form of non-maximum suppression).** True objects produce many overlapping detections. `minNeighbors` keeps only candidates supported by enough overlapping hits, which removes false positives.

### 2. Histogram equalization

`cv2.equalizeHist` is applied to a copy of the grayscale frame used by the Haar detectors. It spreads the intensity histogram so detection is less sensitive to dim or uneven lighting. Eye openness is measured from the original grayscale patch; equalizing a small patch can turn ordinary skin texture into misleading high contrast.

### 3. Region-of-interest (ROI) restriction

The eye detector searches only the **upper half of the detected face box** (`fy : fy + fh // 2`). This does two things:
- It speeds up detection by searching a smaller area.
- It removes false eye detections on the nose and mouth.

### 4. Eye-openness classification (pixel-statistics heuristic)

The Haar eye cascade finds the eye **region**. It does not tell open from closed, and it often still detects a closed eye. `is_eye_open()` in `driver_safety.py` analyzes the pixels inside each detected region:

1. Keep the original grayscale eye patch so its intensity distribution remains meaningful.
2. Crop to the central band (rows 20% to 80%, columns 15% to 85%), where the iris and pupil are. This ignores eyebrow and shadow pixels at the edges.
3. Compute two measures:
   - **Contrast:** the standard deviation of pixel intensity. An open eye has a bright sclera next to a dark iris, so the value is high. A closed eye is a fairly uniform patch of skin, so the value is low.
   - **Dark-pixel ratio:** the fraction below a threshold derived from the patch brightness. This adapts to bright and dim scenes while looking for the iris or pupil.
4. The eye counts as **open** only if both measures pass their thresholds:
   - `EYE_STDDEV_MIN = 22.0`
   - `EYE_DARK_RATIO_MIN = 0.045`

This is a hand-tuned multi-view detector, not a trained neural network. The thresholds may need adjusting for your camera and lighting (see [Configuration](#configuration)). Brief detector gaps reuse the last face box for up to eight frames so a head turn does not immediately reset monitoring.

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

## Measured accuracy

Run `python evaluate_eyes.py --timeline` to measure your own camera. It speaks cues ("close your eyes now"), records what the detector reports, fits one global reaction lag, and prints how many closed and open frames were classified correctly.

Results on the author's setup (one person with glasses, a laptop webcam, a dimly lit room):

| Mode | Closed eyes detected | Open eyes detected | Accuracy |
|---|---|---|---|
| Accurate (landmarks), run 1 | 131 / 300 | 435 / 450 | 75.5% |
| Accurate (landmarks), run 2 | 275 / 300 | 445 / 450 | 96.0% |
| Basic (Haar cascades) | 67 / 300 | 326 / 342 | 61.2% |

Run 1 was weaker than run 2 on the same camera. A per-second timeline was not recorded for run 1, so the cause is not confirmed. Run 2's timeline shows the state switching about 1.4 seconds after each cue, which is the reaction time. In basic mode, 108 frames also produced no result (no face or still calibrating).

Treat these as one person's measurements, not a benchmark. They cover one face, one camera, and one lighting condition, with about 150 closed-eye frames per mode per window. Other people, cameras, sunglasses and darker rooms are untested.

---

## Project structure

```
driverSafety/
├── driver_safety.py   # Haar detection, alarms, SMS, and the desktop loop
├── landmark_eyes.py   # Landmark eye-state detector (eye aspect ratio + blink scores)
├── analyzer.py        # Picks landmark or Haar detection and returns one result type
├── download_model.py  # Fetches and verifies the landmark model
├── evaluate_eyes.py   # Guided open/closed test that reports accuracy on your camera
├── web_app.py         # Local Flask server, camera worker, status API, and MJPEG stream
├── templates/         # Dashboard HTML
├── static/            # Dashboard CSS and JavaScript
├── run.py             # Desktop launcher with Twilio configuration checks
├── sound_fallback.py  # Beep stand-in used on non-Windows systems
├── requirements.txt           # Basic mode dependencies
├── requirements-accurate.txt  # Accurate mode dependencies
├── tests/             # Eye, face, tracking, and configuration tests
├── .env.example       # Template for Twilio credentials (copy to .env)
├── .gitignore
└── README.md
```

| File | Role |
|---|---|
| `landmark_eyes.py` | Runs the MediaPipe Face Landmarker, computes the eye aspect ratio and blink score, and filters them with hysteresis. Its helpers are pure NumPy so they are unit tested without MediaPipe. |
| `analyzer.py` | `DriverAnalyzer` uses the landmark detector when available and falls back to the Haar method. Both return the same `FrameAnalysis`, so the alarm and SMS code does not change. |
| `download_model.py` | Downloads `models/face_landmarker.task` and rejects it if its SHA-256 differs. The `models/` folder is git-ignored. |
| `evaluate_eyes.py` | Spoken open/closed test that scores the active detector. See [Measured accuracy](#measured-accuracy). |
| `driver_safety.py` | Contains multi-view face detection, short-term face tracking, eye scoring, alarms, SMS handling, the desktop HUD, and the desktop camera loop. |
| `web_app.py` | Runs one background camera worker and exposes the local dashboard, MJPEG stream, and non-sensitive status/start/stop API. |
| `templates/` and `static/` | Responsive dashboard interface. It contains no API keys, phone numbers, third-party scripts, or external assets. |
| `run.py` | Checks the Twilio settings that `driver_safety.py` loaded, turns SMS off with a warning if any are missing or malformed, then calls `driver_safety.main()`. |
| `sound_fallback.py` | Provides `Beep(frequency, duration)` using `afplay` and the system "Ping" sound. `driver_safety.py` imports it only when not running on Windows, where the real `winsound` module is used. |

---

## Requirements

- Python 3.9 or newer (developed on 3.14)
- A webcam
- Basic mode: `opencv-python` below version 5 (`requirements.txt`). OpenCV 5.0 ships an empty `data/` folder, so the Haar cascade XML files are missing.
- Accurate mode: `mediapipe` 1.x, which installs `opencv-contrib-python` itself (`requirements-accurate.txt`). Check MediaPipe's supported Python versions for your platform.
- `twilio`
- `Flask` for the local web dashboard
- On macOS: camera permission for your terminal app

---

## Accurate mode (recommended)

Basic mode uses Haar cascades, which find an eye region but cannot tell whether the lid is shut. On the author's camera it flagged only 22% of closed-eye frames. Accurate mode reads eyelid position from 478 face landmarks and flagged 92%. See [Measured accuracy](#measured-accuracy).

Use a **fresh** virtual environment. MediaPipe depends on `opencv-contrib-python`, which conflicts with `opencv-python` because both provide the `cv2` module.

```bash
python3 -m venv .venv-accurate
.venv-accurate/bin/python -m pip install -r requirements-accurate.txt
.venv-accurate/bin/python download_model.py     # one-time, 3.7 MB, checksum-verified
.venv-accurate/bin/python web_app.py
```

The dashboard shows "accurate mode" or "basic mode" under the face card, and the desktop app prints which one it uses. If MediaPipe or the model file is missing, the app falls back to basic mode and says why. No code changes are needed to switch.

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
| `EYE_STDDEV_MIN` | `22.0` | Minimum contrast for an eye to count as open |
| `EYE_DARK_RATIO_MIN` | `0.045` | Minimum fraction of dark pixels for an eye to count as open |
| `OPEN_CONFIRM_FRAMES` | `3` | Consecutive open-eye frames required to clear an alert |
| `SMS_COOLDOWN_SECONDS` | `300` | Minimum time between SMS attempts |

**Accurate mode thresholds** are constants at the top of `landmark_eyes.py`: `BLINK_CLOSE` (0.55), `BLINK_OPEN` (0.35), `EAR_CLOSE` (0.12), `EAR_OPEN` (0.18) and `FRONTAL_RANGE` (0.35 to 0.65). The defaults sit well inside the gap between the open and closed clusters, so they rarely need changing.

**Tuning the basic (Haar) openness check:**
- Closed eyes still look open: raise `EYE_DARK_RATIO_MIN` (for example 0.06) and/or `EYE_STDDEV_MIN`.
- Open eyes are wrongly seen as closed: lower them.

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
| Red text "WAKE UP! EYES CLOSED!" | Alarm active |
| Light blue box | Detected face |
| Green circle on an eye | Eye classified as open |
| Red circle on an eye | Eye region found but classified as closed |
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

## Privacy

- Video is processed on your computer. Frames are never saved or uploaded.
- The dashboard binds to `127.0.0.1` and rejects other hostnames.
- Twilio credentials live in `.env`, which is git-ignored. They are never sent to the browser.
- While monitoring, the only network call is the Twilio request when an SMS alert fires.
- Accurate mode downloads its 3.7 MB model once, when you run `download_model.py`, from `storage.googleapis.com`. The file is checked against a pinned SHA-256 and the model then runs fully offline on your machine.

---

## Limitations

- **Accuracy is measured on one person.** The 96.0% accurate-mode result comes from one face with glasses, one laptop webcam and a dim room. Other faces, sunglasses and cameras are untested. Run `evaluate_eyes.py` on your own setup.
- **Accurate mode needs a visible face.** In testing, landmarks were found down to a frame brightness of about 11 out of 255. A hand over the face, a head turned far away, or a near-black room gives no result.
- **Basic mode is weak at closed eyes.** The Haar method flagged 22% of closed-eye frames in the same test. Use accurate mode when it matters.
- **Sunglasses and heavy glasses glare** can hide the eyes and cause false "closed" readings.
- **Limited profile range.** Left and right profiles are supported, but extreme rotation, a fully turned-away head, or an occluded visible eye can still produce "Face Not Detected".
- **Limited smoothing.** Opening requires three consecutive positive frames, but the heuristic can still be affected by camera noise and lighting.
- **Not a certified safety device.** This is an educational project. Do not rely on it as the only safeguard against drowsy driving.

### Possible improvements

- Infrared camera support for night driving.
- A trained eye-state model to replace the contrast heuristic.
- Saving a per-driver calibration so it need not be repeated each session.

- Eye Aspect Ratio (EAR) from facial landmarks (MediaPipe or dlib), which is the standard method for blink and drowsiness detection.
- A small CNN trained to classify open and closed eyes.
- Yawn and head-pose (nodding) detection.
- Validate and tune thresholds with labeled recordings under different lighting and eyewear conditions.

---

## FAQ

**Do I need Twilio?** No. Without credentials the app still detects, shows the dashboard and sounds the alarm. Only the SMS step is skipped.

**Which detector am I using?** The dashboard shows "accurate mode" or "basic mode" under the face card, and the desktop app prints it at startup. Accurate mode needs MediaPipe and the model file (see [Accurate mode](#accurate-mode-recommended)).

**Why does it say "Calibrating" at the start?** Only basic mode calibrates. It learns how your open eyes look in the current light, so keep your eyes open and look at the camera for about a second. Accurate mode needs no calibration.

**Can I check the accuracy myself?** Yes. Run `python evaluate_eyes.py --timeline` and follow the spoken cues. Add `--haar` to test basic mode.

**Can I use an external webcam?** Yes. Set `CAMERA_INDEX=1` (or the right index) before running `web_app.py`.

**Does it work at night?** Only with enough light on your face. An ordinary webcam cannot see in the dark.

**Is there a desktop version?** Yes. Run `.venv/bin/python run.py` to use the OpenCV window instead of the web dashboard. Press `Q` or `ESC` to quit.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera works in another app but not here | Only one app can use the camera at a time. Close the other app, or set `CAMERA_INDEX` to another camera. |
| "Model file not found" or "MediaPipe is not installed" at startup | The app fell back to basic mode. Install `requirements-accurate.txt` in a fresh environment and run `python download_model.py`. |
| "Checksum mismatch" from `download_model.py` | The download was corrupted or altered, so the file was discarded. Run the script again. If it keeps failing, do not use the file. |
| Haar cascade or `cv2` errors after installing MediaPipe | `opencv-python` and `opencv-contrib-python` are both installed and fight over the `cv2` module. Create a fresh virtual environment and install only one requirements file. |
| `Cannot open camera.` | Grant camera permission to your terminal app and make sure no other app is using the camera. |
| `RuntimeError: Cascade files not found` | Install OpenCV 4.x: `pip install "opencv-python<5"`. |
| `SMS alerts are DISABLED` at startup | Create `.env` from `.env.example` and fill in all four Twilio values. |
| No sound on macOS | Check system volume. The shim uses `/System/Library/Sounds/Ping.aiff` through `afplay`. |
| Closed eyes still read as open (or the reverse) | Adjust `EYE_STDDEV_MIN` and `EYE_DARK_RATIO_MIN` (see [Configuration](#configuration)). |
