"""
Driver Safety App  (with Twilio SMS Alert)
==========================================
Timeline:
  3 sec  closed eyes  →  continuous beep alarm
  5 sec closed eyes   →  SMS sent to ALERT_TO number
  Eyes open           →  alarm stops, SMS flag resets

Controls:  Q / ESC to quit
"""

import cv2
import numpy as np
import time
import threading
import sys
import os
import queue
from twilio.rest import Client

# Real winsound on Windows; a small afplay-based stand-in elsewhere.
if sys.platform == "win32":
    import winsound
else:
    import sound_fallback as winsound

# ─────────────────────────────────────────────────────────────
#  Twilio credentials  (keep these private – don't share code)
# ─────────────────────────────────────────────────────────────
def _load_dotenv(path):
    """Load KEY=VALUE lines from .env; real environment variables win."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

TWILIO_SID   = os.environ.get("TWILIO_SID", "")
TWILIO_TOKEN = os.environ.get("TWILIO_TOKEN", "")
TWILIO_FROM  = os.environ.get("TWILIO_FROM", "")   # your Twilio phone number
ALERT_TO     = os.environ.get("ALERT_TO", "")      # your verified mobile number


# ─────────────────────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────────────────────
ALARM_SECONDS   = 3     # beep alarm starts after this many seconds
SMS_SECONDS     = 5     # SMS sent after this many seconds
SMS_COOLDOWN_SECONDS = 300  # minimum time between SMS attempts
BEEP_FREQ       = 1000  # Hz
BEEP_DURATION   = 400   # ms per beep
BEEP_PAUSE      = 100   # ms between beeps
MIN_EYE_AREA    = 900   # px² – ignore tiny false detections
OPEN_CONFIRM_FRAMES = 3 # consecutive open-eye frames required to reset
MAX_FRAME_FAILURES = 30  # retry transient camera failures before stopping
FACE_MISS_GRACE_FRAMES = 8  # retain the last face through brief detector gaps

# Eye-openness check: the Haar eye cascade also fires on CLOSED eyes
# (it locates the eye *region*, not an open eye). To tell open vs. closed
# we inspect the pixels inside each detected eye region. An open eye shows
# a dark iris/pupil against brighter sclera/skin → a small, distinctly dark
# blob and high local contrast. A closed eye is a comparatively uniform,
# skin-toned patch with no such dark blob.
EYE_DARK_RATIO_MIN = 0.045  # min fraction of very-dark pixels for "open"
EYE_STDDEV_MIN     = 22.0   # min intensity std-dev (contrast) for "open"

# ─────────────────────────────────────────────────────────────
#  Load Haar cascades bundled with OpenCV
# ─────────────────────────────────────────────────────────────
_DATA          = os.path.join(os.path.dirname(cv2.__file__), "data")
FACE_CASCADE = cv2.CascadeClassifier(os.path.join(_DATA, "haarcascade_frontalface_default.xml"))
PROFILE_CASCADE = cv2.CascadeClassifier(os.path.join(_DATA, "haarcascade_profileface.xml"))
EYE_CASCADE = cv2.CascadeClassifier(os.path.join(_DATA, "haarcascade_eye.xml"))
EYE_GLASSES_CASCADE = cv2.CascadeClassifier(
    os.path.join(_DATA, "haarcascade_eye_tree_eyeglasses.xml")
)

if any(cascade.empty() for cascade in (
    FACE_CASCADE, PROFILE_CASCADE, EYE_CASCADE, EYE_GLASSES_CASCADE
)):
    raise RuntimeError("Cascade files not found. Check OpenCV installation.")




# ─────────────────────────────────────────────────────────────
#  Low-light preprocessing
# ─────────────────────────────────────────────────────────────
TARGET_BRIGHTNESS = 110.0   # mean grey level that dark frames are lifted toward
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def brighten(gray, target=TARGET_BRIGHTNESS):
    """Lift dark frames with a gamma curve; leave bright frames unchanged.

    A gamma curve brightens shadows more than highlights, so a face in a dark
    car keeps its shape instead of being flattened. Bright frames are returned
    as-is.
    """
    mean = max(float(gray.mean()), 1.0)
    if mean >= target:
        return gray
    gamma = np.log(target / 255.0) / np.log(mean / 255.0)
    gamma = min(max(gamma, 0.2), 1.0)
    lut = ((np.arange(256) / 255.0) ** gamma * 255.0).astype(np.uint8)
    return cv2.LUT(gray, lut)


def preprocess(gray):
    """Return (analysis_gray, detection_gray) for one grayscale frame.

    analysis_gray: brightened only, used for the eye-openness pixel check.
    detection_gray: brightened plus local contrast (CLAHE), used by the Haar
    cascades. CLAHE works per tile, so it copes with a face lit from one side
    far better than a whole-frame histogram equalization.
    """
    analysis = brighten(gray)
    return analysis, _CLAHE.apply(analysis)


def _largest_box(boxes):
    """Return the largest (x, y, width, height) box, or None."""
    return max(boxes, key=lambda box: box[2] * box[3]) if len(boxes) else None


def _unmirror_box(box, image_width):
    """Map a box detected in a mirrored image back to source coordinates."""
    x, y, width, height = box
    return image_width - x - width, y, width, height



class FaceTracker:
    """Retain the last driver box through short detector dropouts."""

    def __init__(self, grace_frames=FACE_MISS_GRACE_FRAMES):
        self.grace_frames = grace_frames
        self.last_face = None
        self.missed_frames = 0

    def update(self, detected_face):
        if detected_face is not None:
            self.last_face = detected_face
            self.missed_frames = 0
            return detected_face, False

        if self.last_face is not None and self.missed_frames < self.grace_frames:
            self.missed_frames += 1
            return self.last_face, True

        self.last_face = None
        return None, False

def detect_driver_face(gray):
    """Detect the closest frontal, left-profile, or right-profile face.

    Frontal detection runs first because it is the common case. Profile
    cascades run only when no frontal face is found, limiting extra CPU use.
    Right-facing profiles are detected by mirroring the image and mapping the
    result back to the original coordinates.
    """
    options = dict(
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(120, 120),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    frontal = FACE_CASCADE.detectMultiScale(gray, **options)
    box = _largest_box(frontal)
    if box is not None:
        return (*box, "frontal")

    left_profiles = PROFILE_CASCADE.detectMultiScale(gray, **options)
    mirrored = cv2.flip(gray, 1)
    right_mirrored = PROFILE_CASCADE.detectMultiScale(mirrored, **options)
    right_profiles = [_unmirror_box(box, gray.shape[1]) for box in right_mirrored]

    profiles = [(*box, "left-profile") for box in left_profiles]
    profiles.extend((*box, "right-profile") for box in right_profiles)
    return max(profiles, key=lambda face: face[2] * face[3]) if profiles else None


# ─────────────────────────────────────────────────────────────
#  Continuous beep alarm thread
# ─────────────────────────────────────────────────────────────
class AlarmThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            winsound.Beep(BEEP_FREQ, BEEP_DURATION)
            self._stop_event.wait(BEEP_PAUSE / 1000.0)

    def stop(self):
        self._stop_event.set()


# ─────────────────────────────────────────────────────────────
#  Send SMS via Twilio (runs on a background thread)
# ─────────────────────────────────────────────────────────────
def send_sms_alert(closed_secs):
    try:
        client = Client(TWILIO_SID, TWILIO_TOKEN)
        msg = client.messages.create(
            body=(
                "DRIVER DROWSINESS ALERT!\n"
                f"The driver appeared drowsy for {closed_secs:.0f} seconds.\n"
                "Please contact them and ask them to stop safely."
            ),
            from_=TWILIO_FROM,
            to=ALERT_TO,
        )
        print("SMS sent successfully.")
        return True
    except Exception as exc:
        print(f"SMS failed ({type(exc).__name__}). Check Twilio configuration and logs.")
        return False


# ─────────────────────────────────────────────────────────────
#  Eye detection inside face ROI
# ─────────────────────────────────────────────────────────────
def detect_eyes(face_gray, face_view="frontal"):
    """Detect visible eyes, with profile and eyeglasses fallbacks."""
    options = dict(
        scaleFactor=1.1,
        minNeighbors=3 if face_view != "frontal" else 4,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    eyes = EYE_CASCADE.detectMultiScale(face_gray, **options)
    if len(eyes) == 0:
        eyes = EYE_GLASSES_CASCADE.detectMultiScale(face_gray, **options)
    return [eye for eye in eyes if eye[2] * eye[3] >= MIN_EYE_AREA]


# ─────────────────────────────────────────────────────────────
#  Is a detected eye region actually OPEN?
#  The eye cascade fires on closed eyes too, so presence alone is
#  not enough. We analyse the pixels inside the region: an open eye
#  has a dark iris/pupil (dark blob) and high contrast against the
#  brighter sclera/skin; a closed eye is a flatter, uniform patch.
# ─────────────────────────────────────────────────────────────
def is_eye_open(eye_patch):
    if eye_patch is None or eye_patch.size == 0:
        return False

    # Keep the original intensity distribution. Equalizing this small patch
    # artificially turns ordinary skin texture into high-contrast dark pixels.
    patch = eye_patch

    # Focus on the central band of the region, where the iris/pupil sits,
    # to avoid eyebrow / shadow pixels near the edges biasing the result.
    h, w = patch.shape[:2]
    y0, y1 = int(h * 0.20), int(h * 0.80)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    center = patch[y0:y1, x0:x1]
    if center.size == 0:
        center = patch

    # Contrast: an open eye has bright sclera next to a dark iris/pupil.
    stddev = float(center.std())

    # Use a threshold relative to the patch brightness. A fixed value misses
    # pupils in bright scenes and overreacts to shadows in dim scenes.
    median_intensity = float(cv2.medianBlur(center, 3).mean())
    dark_threshold = max(20.0, min(110.0, median_intensity * 0.50))
    dark_ratio = float((center < dark_threshold).sum()) / float(center.size)

    return stddev >= EYE_STDDEV_MIN and dark_ratio >= EYE_DARK_RATIO_MIN


# ─────────────────────────────────────────────────────────────
#  Eye search band + per-driver calibration
#
#  The Haar face box starts high on the forehead, so the eyes sit
#  around 20–65 % of its height, not in the top half. At normal
#  distance an eye is only ~20 px wide, so the band is enlarged
#  before the eye cascade runs.
#
#  Fixed open/closed thresholds fail under dim light and glasses
#  glare. Instead, the first frames after monitoring starts record
#  the driver's own open-eye contrast. Later an eye counts as open
#  while its contrast stays near that baseline.
# ─────────────────────────────────────────────────────────────
EYE_BAND_TOP = 0.20               # fraction of face height
EYE_BAND_BOTTOM = 0.65
EYE_UPSCALE = 2.0                 # enlarge the band before eye detection
CALIBRATION_FRAMES = 20           # eye-visible frames used to learn the baseline
EYE_OPEN_CONTRAST_RATIO = 0.80    # open if contrast >= baseline * ratio
LOW_LIGHT_BRIGHTNESS = 10.0       # below this mean grey level eyes can't be judged
RECALIBRATE_BRIGHTNESS_FACTOR = 2.0  # recalibrate if light changes by this factor


def too_dark(gray):
    """True when the camera image is too dark to judge the eyes at all."""
    return float(gray.mean()) < LOW_LIGHT_BRIGHTNESS


def find_eyes(detection_gray, face):
    """Return eye boxes (x, y, w, h) in frame coordinates for a face."""
    fx, fy, fw, fh, face_view = face
    y0 = fy + int(fh * EYE_BAND_TOP)
    y1 = fy + int(fh * EYE_BAND_BOTTOM)
    band = detection_gray[y0:y1, fx:fx + fw]
    if band.size == 0:
        return []
    enlarged = cv2.resize(band, None, fx=EYE_UPSCALE, fy=EYE_UPSCALE,
                          interpolation=cv2.INTER_CUBIC)
    boxes = []
    for ex, ey, ew, eh in detect_eyes(enlarged, face_view):
        boxes.append((
            fx + int(ex / EYE_UPSCALE),
            y0 + int(ey / EYE_UPSCALE),
            max(1, int(ew / EYE_UPSCALE)),
            max(1, int(eh / EYE_UPSCALE)),
        ))
    return boxes


def eye_contrast(patch):
    """Intensity spread in the centre of an eye patch (iris vs. sclera/skin)."""
    if patch is None or patch.size == 0:
        return 0.0
    h, w = patch.shape[:2]
    center = patch[int(h * 0.20):int(h * 0.80), int(w * 0.15):int(w * 0.85)]
    return float((center if center.size else patch).std())


class EyeCalibrator:
    """Learn the driver's open-eye contrast, then classify against it."""

    def __init__(self, frames=CALIBRATION_FRAMES, ratio=EYE_OPEN_CONTRAST_RATIO,
                 brightness_factor=RECALIBRATE_BRIGHTNESS_FACTOR):
        self.frames = frames
        self.ratio = ratio
        self.brightness_factor = brightness_factor
        self._samples = []
        self._brightness = []
        self.baseline = None
        self.baseline_brightness = None

    @property
    def calibrated(self):
        return self.baseline is not None

    @property
    def progress(self):
        return 1.0 if self.calibrated else len(self._samples) / self.frames

    def reset(self):
        self._samples.clear()
        self._brightness.clear()
        self.baseline = None
        self.baseline_brightness = None

    def _lighting_changed(self, brightness):
        if brightness is None or not self.baseline_brightness:
            return False
        ratio = max(brightness, 1.0) / max(self.baseline_brightness, 1.0)
        return ratio > self.brightness_factor or ratio < 1.0 / self.brightness_factor

    def classify(self, contrasts, brightness=None):
        """Return "open", "closed", or "calibrating" for one frame.

        contrasts: eye_contrast() of every eye box found in the frame.
        brightness: mean grey level of the raw frame. Eye contrast scales
        with light, so a large lighting change restarts calibration.
        No eye boxes counts as closed, because the cascade often loses
        an eye once the lid shuts.
        """
        if self.calibrated and self._lighting_changed(brightness):
            self.reset()
        if not self.calibrated:
            if contrasts:
                self._samples.append(max(contrasts))
                if brightness is not None:
                    self._brightness.append(brightness)
                if len(self._samples) >= self.frames:
                    self.baseline = float(np.median(self._samples))
                    if self._brightness:
                        self.baseline_brightness = float(np.median(self._brightness))
            return "calibrating"
        if not contrasts:
            return "closed"
        return "open" if max(contrasts) >= self.baseline * self.ratio else "closed"


def analyze_eyes(analysis_gray, detection_gray, face, calibrator, brightness=None):
    """Find eyes on a face and classify them.

    Returns (state, boxes): state is "open", "closed" or "calibrating";
    boxes is a list of (x, y, w, h, contrast) in frame coordinates.
    brightness is the raw frame's mean grey level (see EyeCalibrator).
    """
    boxes = []
    for x, y, w, h in find_eyes(detection_gray, face):
        boxes.append((x, y, w, h, eye_contrast(analysis_gray[y:y + h, x:x + w])))
    state = calibrator.classify([b[4] for b in boxes], brightness)
    return state, boxes


def draw_eyes(frame, boxes, state, calibrator):
    """Circle each eye: green open, red closed, yellow while calibrating."""
    for x, y, w, h, contrast in boxes:
        if state == "calibrating":
            color = (0, 210, 255)
        elif calibrator.baseline and contrast >= calibrator.baseline * calibrator.ratio:
            color = (40, 220, 120)
        else:
            color = (30, 50, 240)
        cv2.circle(frame, (x + w // 2, y + h // 2), max(4, w // 2), color, 2)


# ─────────────────────────────────────────────────────────────
#  HUD overlay
# ─────────────────────────────────────────────────────────────
def draw_hud(frame, face_detected, eyes_open, closed_secs, alarm_on, sms_status,
             low_light=False, calibrating=False):
    h, w = frame.shape[:2]

    # Top dark banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Main status text
    if alarm_on:
        label = "WARNING: EYES CLOSED!"
        color = (0, 0, 255)
    elif low_light:
        label = "Too Dark - Add Light"
        color = (0, 165, 255)
    elif not face_detected:
        label = "Face Not Detected"
        color = (0, 165, 255)
    elif calibrating:
        label = "Calibrating - Eyes Open"
        color = (0, 210, 255)
    elif eyes_open:
        label = "Eyes Open - Safe"
        color = (0, 220, 80)
    else:
        label = f"Eyes Closed  {closed_secs:.1f}s"
        color = (0, 165, 255)

    cv2.putText(frame, label, (12, 58),
                cv2.FONT_HERSHEY_DUPLEX, 1.3, color, 2, cv2.LINE_AA)

    # SMS badge reflects the actual delivery request result.
    sms_badges = {
        "sending": ("SMS SENDING", (0, 120, 180)),
        "sent": ("SMS SENT", (0, 120, 0)),
        "failed": ("SMS FAILED", (0, 0, 150)),
        "cooldown": ("SMS COOLDOWN", (70, 70, 70)),
    }
    badge_text, badge_color = sms_badges.get(
        sms_status, (f"SMS @ {SMS_SECONDS}s", (40, 40, 40))
    )
    cv2.rectangle(frame, (w - 190, 8), (w - 8, 42), badge_color, -1)
    cv2.putText(frame, badge_text, (w - 181, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)

    # Flashing red border during alarm
    if alarm_on and int(time.time() * 3) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0,230), 8)

    # Bottom progress bar (counts toward alarm)
    if face_detected and not calibrating and not eyes_open and not alarm_on:
        ratio     = min(closed_secs / ALARM_SECONDS, 1.0)
        bar_w     = int(w * ratio)
        bar_color = (0, int(200 * (1 - ratio)), 200) if ratio < 0.5 else (0, 0, 220)
        cv2.rectangle(frame, (0, h - 28), (bar_w, h - 8), bar_color, -1)
        remaining = max(0, ALARM_SECONDS - closed_secs)
        cv2.putText(frame, f"Alarm in {remaining:.1f}s",
                    (10, h - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)

    # Quit hint
    cv2.putText(frame, "Q / ESC to quit",
                (10, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────────────────────
def mask_phone(number):
    """Hide all but the last four digits of a phone number in logs."""
    if not number or len(number) < 4:
        return "(not configured)"
    return f"***{number[-4:]}"


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS,          30)

    print("Driver Safety App started.")
    print(f"  Beep alarm  →  eyes closed >= {ALARM_SECONDS}s")
    print(f"  SMS alert   →  eyes closed >= {SMS_SECONDS}s  →  {mask_phone(ALERT_TO)}")
    print("Press  Q  or  ESC  to quit.\n")

    eyes_closed_since = None
    alarm_thread      = None
    alarm_active      = False
    sms_attempted_this_closure = False
    sms_status = "idle"
    last_sms_attempt = None
    sms_results = queue.Queue()
    open_frame_streak = 0
    frame_failures = 0
    face_tracker = FaceTracker()
    eye_calibrator = EyeCalibrator()
    print("Calibrating: look at the camera with your eyes open for a moment.")

    while True:
        ret, frame = cap.read()
        if not ret:
            frame_failures += 1
            if frame_failures >= MAX_FRAME_FAILURES:
                print("Camera failed repeatedly; monitoring has stopped.")
                winsound.Beep(BEEP_FREQ, BEEP_DURATION)
                break
            if frame_failures == 1:
                print("Camera frame unavailable; retrying...")
            time.sleep(0.1)
            continue
        frame_failures = 0

        frame = cv2.flip(frame, 1)
        raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        analysis_gray, detection_gray = preprocess(raw_gray)
        brightness = float(raw_gray.mean())
        low_light = too_dark(raw_gray)

        # ── Detect face + eyes ────────────────────────────────
        # A near-black frame shows nothing; treat it like "no face" so it
        # never starts the closed-eye alarm or SMS.
        detected_face = None if low_light else detect_driver_face(detection_gray)
        driver_face, using_cached_face = face_tracker.update(detected_face)
        if low_light:
            driver_face = None
        face_detected = driver_face is not None
        raw_eyes_open = False
        eye_state = None

        # Track only the largest face, which is normally the driver closest
        # to the camera. A passenger must not reset the driver's timer.
        if face_detected:
            fx, fy, fw, fh, face_view = driver_face
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (100, 200, 255), 2)
            view_label = f"{face_view} (tracked)" if using_cached_face else face_view
            cv2.putText(frame, view_label, (fx, max(20, fy - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1, cv2.LINE_AA)

            eye_state, eye_boxes = analyze_eyes(
                analysis_gray, detection_gray, driver_face, eye_calibrator, brightness
            )
            draw_eyes(frame, eye_boxes, eye_state, eye_calibrator)
            raw_eyes_open = eye_state == "open"

        if eye_state == "calibrating":
            open_frame_streak = 0
        elif face_detected and raw_eyes_open:
            open_frame_streak += 1
        else:
            open_frame_streak = 0
        eyes_detected = open_frame_streak >= OPEN_CONFIRM_FRAMES

        # Collect the result without updating UI state from the SMS thread.
        try:
            sms_status = "sent" if sms_results.get_nowait() else "failed"
        except queue.Empty:
            pass

        # ── State machine ─────────────────────────────────────
        now = time.monotonic()

        if not face_detected:
            # Missing the driver is different from detecting closed eyes.
            # Clear alerts rather than sending a false drowsiness SMS.
            eyes_closed_since = None
            sms_attempted_this_closure = False
            sms_status = "idle"
            if alarm_active:
                alarm_thread.stop()
                alarm_thread = None
                alarm_active = False
        elif eyes_detected or eye_state == "calibrating":
            # ── Eyes OPEN (or still calibrating) → no closed-eye timer ──
            eyes_closed_since = None
            sms_attempted_this_closure = False
            if sms_status not in ("sending", "sent", "failed"):
                sms_status = "idle"

            if alarm_active:
                alarm_thread.stop()
                alarm_thread = None
                alarm_active = False
                print("Eyes opened — alarm cleared.")

        else:
            # ── Eyes CLOSED → advance timer ───────────────────
            if eyes_closed_since is None:
                eyes_closed_since = now

            closed_duration = now - eyes_closed_since

            # Beep alarm at ALARM_SECONDS
            if closed_duration >= ALARM_SECONDS and not alarm_active:
                print(f"Eyes closed {closed_duration:.1f}s — starting beep alarm!")
                alarm_thread = AlarmThread()
                alarm_thread.start()
                alarm_active = True

            # SMS alert at SMS_SECONDS, rate-limited across closure events.
            if closed_duration >= SMS_SECONDS and not sms_attempted_this_closure:
                sms_attempted_this_closure = True
                cooldown_over = (
                    last_sms_attempt is None
                    or now - last_sms_attempt >= SMS_COOLDOWN_SECONDS
                )
                if cooldown_over:
                    print(f"Eyes closed {closed_duration:.1f}s — sending SMS to {mask_phone(ALERT_TO)} ...")
                    last_sms_attempt = now
                    sms_status = "sending"
                    threading.Thread(
                        target=lambda secs=closed_duration: sms_results.put(send_sms_alert(secs)),
                        daemon=True,
                    ).start()
                else:
                    sms_status = "cooldown"
                    print("SMS skipped: cooldown is active.")

        # ── Draw HUD ──────────────────────────────────────────
        closed_secs = (now - eyes_closed_since) if eyes_closed_since else 0.0
        draw_hud(frame, face_detected, eyes_detected, closed_secs, alarm_active, sms_status,
                 low_light=low_light, calibrating=eye_state == "calibrating")

        cv2.imshow("Driver Safety Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        window_closed = cv2.getWindowProperty(
            "Driver Safety Monitor", cv2.WND_PROP_VISIBLE
        ) < 1
        if key in (ord('q'), ord('Q'), 27) or window_closed:
            break

    # Cleanup
    if alarm_active and alarm_thread:
        alarm_thread.stop()
        alarm_thread.join(timeout=1.0)

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
