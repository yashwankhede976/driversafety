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
import time
import threading
import sys
import os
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
BEEP_FREQ       = 1000  # Hz
BEEP_DURATION   = 400   # ms per beep
BEEP_PAUSE      = 100   # ms between beeps
MIN_EYE_AREA    = 900   # px² – ignore tiny false detections
OPEN_CONFIRM_FRAMES = 3 # consecutive open-eye frames required to reset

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
FACE_CASCADE   = cv2.CascadeClassifier(os.path.join(_DATA, "haarcascade_frontalface_default.xml"))
EYE_CASCADE    = cv2.CascadeClassifier(os.path.join(_DATA, "haarcascade_eye.xml"))

if FACE_CASCADE.empty() or EYE_CASCADE.empty():
    raise RuntimeError("Cascade files not found. Check OpenCV installation.")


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
        print(f"✅ SMS sent! SID: {msg.sid}")
    except Exception as e:
        print(f"❌ SMS failed: {e}")


# ─────────────────────────────────────────────────────────────
#  Eye detection inside face ROI
# ─────────────────────────────────────────────────────────────
def detect_eyes(face_gray):
    eyes = EYE_CASCADE.detectMultiScale(
        face_gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(eyes) == 0:
        return []
    return [e for e in eyes if e[2] * e[3] >= MIN_EYE_AREA]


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

    # Dark-blob fraction: proportion of near-black pixels (iris/pupil).
    dark_ratio = float((center < 45).sum()) / float(center.size)

    return stddev >= EYE_STDDEV_MIN and dark_ratio >= EYE_DARK_RATIO_MIN


# ─────────────────────────────────────────────────────────────
#  HUD overlay
# ─────────────────────────────────────────────────────────────
def draw_hud(frame, face_detected, eyes_open, closed_secs, alarm_on, sms_sent):
    h, w = frame.shape[:2]

    # Top dark banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Main status text
    if alarm_on:
        label = "⚠  WAKE UP! EYES CLOSED!"
        color = (0, 0, 255)
    elif not face_detected:
        label = "Face Not Detected"
        color = (0, 165, 255)
    elif eyes_open:
        label = "Eyes Open  —  Safe"
        color = (0, 220, 80)
    else:
        label = f"Eyes Closed  {closed_secs:.1f}s"
        color = (0, 165, 255)

    cv2.putText(frame, label, (12, 58),
                cv2.FONT_HERSHEY_DUPLEX, 1.3, color, 2, cv2.LINE_AA)

    # SMS badge (top-right)
    if sms_sent:
        cv2.rectangle(frame, (w - 175, 8), (w - 8, 42), (0, 120, 0), -1)
        cv2.putText(frame, "SMS SENT", (w - 166, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        cv2.rectangle(frame, (w - 175, 8), (w - 8, 42), (40, 40, 40), -1)
        cv2.putText(frame, f"SMS @ {SMS_SECONDS}s", (w - 166, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (140, 140, 140), 1, cv2.LINE_AA)

    # Flashing red border during alarm
    if alarm_on and int(time.time() * 3) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0,230), 8)

    # Bottom progress bar (counts toward alarm)
    if face_detected and not eyes_open and not alarm_on:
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
    sms_sent          = False
    open_frame_streak = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed.")
            break

        frame = cv2.flip(frame, 1)
        raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detection_gray = cv2.equalizeHist(raw_gray)

        # ── Detect face + eyes ────────────────────────────────
        faces = FACE_CASCADE.detectMultiScale(
            detection_gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(120, 120),
        )

        face_detected = len(faces) > 0
        raw_eyes_open = False

        # Track only the largest face, which is normally the driver closest
        # to the camera. A passenger must not reset the driver's timer.
        if face_detected:
            fx, fy, fw, fh = max(faces, key=lambda face: face[2] * face[3])
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (100, 200, 255), 2)

            eye_detection = detection_gray[fy : fy + fh // 2, fx : fx + fw]
            eye_raw = raw_gray[fy : fy + fh // 2, fx : fx + fw]
            eye_color = frame[fy : fy + fh // 2, fx : fx + fw]

            eyes = detect_eyes(eye_detection)
            for (ex, ey, ew, eh) in eyes:
                patch = eye_raw[ey : ey + eh, ex : ex + ew]
                is_open = is_eye_open(patch)
                raw_eyes_open = raw_eyes_open or is_open
                color = (0, 255, 100) if is_open else (0, 0, 255)
                cv2.circle(eye_color, (ex + ew // 2, ey + eh // 2), ew // 2, color, 2)

        if face_detected and raw_eyes_open:
            open_frame_streak += 1
        else:
            open_frame_streak = 0
        eyes_detected = open_frame_streak >= OPEN_CONFIRM_FRAMES

        # ── State machine ─────────────────────────────────────
        now = time.monotonic()

        if not face_detected:
            # Missing the driver is different from detecting closed eyes.
            # Clear alerts rather than sending a false drowsiness SMS.
            eyes_closed_since = None
            sms_sent = False
            if alarm_active:
                alarm_thread.stop()
                alarm_thread = None
                alarm_active = False
        elif eyes_detected:
            # ── Eyes OPEN → reset after consecutive confirmations ──
            eyes_closed_since = None
            sms_sent = False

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

            # SMS alert at SMS_SECONDS
            if closed_duration >= SMS_SECONDS and not sms_sent:
                print(f"Eyes closed {closed_duration:.1f}s — sending SMS to {mask_phone(ALERT_TO)} ...")
                sms_sent = True   # set flag first to avoid duplicate sends
                threading.Thread(
                    target=send_sms_alert,
                    args=(closed_duration,),
                    daemon=True
                ).start()

        # ── Draw HUD ──────────────────────────────────────────
        closed_secs = (now - eyes_closed_since) if eyes_closed_since else 0.0
        draw_hud(frame, face_detected, eyes_detected, closed_secs, alarm_active, sms_sent)

        cv2.imshow("Driver Safety Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break

    # Cleanup
    if alarm_active and alarm_thread:
        alarm_thread.stop()

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
