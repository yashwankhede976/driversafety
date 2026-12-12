"""Local Flask dashboard for the Driver Safety Monitor.

The server owns the webcam and detection loop. Browser clients receive only
annotated JPEG frames and non-sensitive status fields; Twilio credentials never
leave the Python process.
"""

import atexit
import hmac
import os
import re
import secrets
import threading
import time

import cv2
from flask import Flask, Response, abort, jsonify, render_template, request

import driver_safety as detector


class MonitoringService:
    """Run camera detection in one background thread for all web clients."""

    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None
        self._alarm_thread = None
        self._session_id = 0
        self._last_sms_attempt = None
        self._latest_jpeg = self._placeholder_frame("Monitor stopped")
        self._status = {
            "running": False,
            "camera_ready": False,
            "face_detected": False,
            "face_view": None,
            "eyes": "unknown",
            "closed_seconds": 0.0,
            "alarm_active": False,
            "sms_status": "disabled" if not self._sms_configured() else "idle",
            "sms_configured": self._sms_configured(),
            "message": "Press Start monitoring to begin.",
        }

    @staticmethod
    def _sms_configured():
        values = (
            detector.TWILIO_SID,
            detector.TWILIO_TOKEN,
            detector.TWILIO_FROM,
            detector.ALERT_TO,
        )
        return (
            all(values)
            and re.fullmatch(r"AC[A-Za-z0-9]{32}", detector.TWILIO_SID) is not None
            and re.fullmatch(r"\+[1-9]\d{6,14}", detector.TWILIO_FROM) is not None
            and re.fullmatch(r"\+[1-9]\d{6,14}", detector.ALERT_TO) is not None
        )

    @staticmethod
    def _placeholder_frame(message):
        frame = cv2.UMat(480, 640, cv2.CV_8UC3).get()
        frame[:] = (17, 24, 39)
        cv2.putText(
            frame,
            message,
            (55, 245),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (190, 205, 225),
            2,
            cv2.LINE_AA,
        )
        ok, encoded = cv2.imencode(".jpg", frame)
        return encoded.tobytes() if ok else b""

    def status(self):
        with self._lock:
            return dict(self._status)

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return False
            self._stop_event.clear()
            self._status.update(
                running=True,
                message="Opening camera...",
                sms_status="idle" if self._sms_configured() else "disabled",
            )
            self._session_id += 1
            session_id = self._session_id
            self._thread = threading.Thread(
                target=self._run,
                args=(session_id,),
                name="driver-monitor",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self):
        with self._lock:
            thread = self._thread
            if not thread or not thread.is_alive():
                self._set_stopped_locked("Monitor is already stopped.")
                return False
            self._stop_event.set()

        self._stop_alarm()
        thread.join(timeout=3.0)
        with self._lock:
            if thread.is_alive():
                self._status["message"] = "Stop requested; waiting for the camera worker."
                return False
            self._set_stopped_locked("Monitoring stopped.")
            return True

    def _set_stopped_locked(self, message):
        self._status.update(
            running=False,
            camera_ready=False,
            face_detected=False,
            face_view=None,
            eyes="unknown",
            closed_seconds=0.0,
            alarm_active=False,
            message=message,
        )
        self._latest_jpeg = self._placeholder_frame("Monitor stopped")

    def frames(self):
        """Yield the newest JPEG repeatedly as an MJPEG response."""
        while True:
            with self._lock:
                jpeg = self._latest_jpeg
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(0.05)

    def _stop_alarm(self):
        alarm = self._alarm_thread
        if alarm:
            alarm.stop()
            alarm.join(timeout=1.0)
            self._alarm_thread = None

    def _send_sms(self, closed_seconds, session_id):
        sent = detector.send_sms_alert(closed_seconds)
        with self._lock:
            if self._status["running"] and session_id == self._session_id:
                self._status["sms_status"] = "sent" if sent else "failed"

    def _publish_frame(self, frame, **status):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        with self._lock:
            if ok:
                self._latest_jpeg = encoded.tobytes()
            self._status.update(status)

    def _run(self, session_id):
        camera = cv2.VideoCapture(self.camera_index)
        if not camera.isOpened():
            with self._lock:
                self._set_stopped_locked("Camera unavailable. Check permissions and other apps.")
            camera.release()
            return

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)

        with self._lock:
            self._status.update(camera_ready=True, message="Monitoring driver.")

        tracker = detector.FaceTracker()
        open_streak = 0
        closed_since = None
        alarm_active = False
        sms_attempted = False
        frame_failures = 0

        try:
            while not self._stop_event.is_set():
                ok, frame = camera.read()
                if not ok:
                    frame_failures += 1
                    if frame_failures >= detector.MAX_FRAME_FAILURES:
                        with self._lock:
                            self._status["message"] = "Camera stream failed repeatedly."
                        break
                    time.sleep(0.1)
                    continue
                frame_failures = 0

                frame = cv2.flip(frame, 1)
                raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detection_gray = cv2.equalizeHist(raw_gray)

                detected = detector.detect_driver_face(detection_gray)
                driver_face, cached = tracker.update(detected)
                face_detected = driver_face is not None
                face_view = None
                raw_eyes_open = False

                if face_detected:
                    fx, fy, fw, fh, face_view = driver_face
                    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (90, 210, 255), 2)
                    label = f"{face_view} (tracked)" if cached else face_view
                    cv2.putText(
                        frame,
                        label,
                        (fx, max(20, fy - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (90, 210, 255),
                        1,
                        cv2.LINE_AA,
                    )

                    eye_detection = detection_gray[fy : fy + fh // 2, fx : fx + fw]
                    eye_raw = raw_gray[fy : fy + fh // 2, fx : fx + fw]
                    eye_color = frame[fy : fy + fh // 2, fx : fx + fw]
                    for ex, ey, ew, eh in detector.detect_eyes(eye_detection, face_view):
                        is_open = detector.is_eye_open(eye_raw[ey : ey + eh, ex : ex + ew])
                        raw_eyes_open = raw_eyes_open or is_open
                        color = (40, 220, 120) if is_open else (30, 50, 240)
                        cv2.circle(
                            eye_color,
                            (ex + ew // 2, ey + eh // 2),
                            max(4, ew // 2),
                            color,
                            2,
                        )

                open_streak = open_streak + 1 if face_detected and raw_eyes_open else 0
                eyes_open = open_streak >= detector.OPEN_CONFIRM_FRAMES
                now = time.monotonic()
                message = "Monitoring driver."

                if not face_detected:
                    closed_since = None
                    sms_attempted = False
                    message = "Position your face in the camera view."
                    if alarm_active:
                        self._stop_alarm()
                        alarm_active = False
                elif eyes_open:
                    closed_since = None
                    sms_attempted = False
                    if alarm_active:
                        self._stop_alarm()
                        alarm_active = False
                    message = "Driver appears alert."
                else:
                    if closed_since is None:
                        closed_since = now
                    closed_duration = now - closed_since
                    message = f"Eyes not confirmed open for {closed_duration:.1f} seconds."

                    if closed_duration >= detector.ALARM_SECONDS and not alarm_active:
                        self._alarm_thread = detector.AlarmThread()
                        self._alarm_thread.start()
                        alarm_active = True

                    if closed_duration >= detector.SMS_SECONDS and not sms_attempted:
                        sms_attempted = True
                        with self._lock:
                            cooldown_over = (
                                self._last_sms_attempt is None
                                or now - self._last_sms_attempt >= detector.SMS_COOLDOWN_SECONDS
                            )
                        if not self._sms_configured():
                            with self._lock:
                                self._status["sms_status"] = "disabled"
                        elif cooldown_over:
                            with self._lock:
                                self._last_sms_attempt = now
                                self._status["sms_status"] = "sending"
                            threading.Thread(
                                target=self._send_sms,
                                args=(closed_duration, session_id),
                                name="sms-alert",
                                daemon=True,
                            ).start()
                        else:
                            with self._lock:
                                self._status["sms_status"] = "cooldown"

                closed_seconds = now - closed_since if closed_since else 0.0
                eyes_status = "open" if eyes_open else "closed" if face_detected else "unknown"
                banner_color = (35, 185, 95) if eyes_open else (30, 80, 230)
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (15, 22, 35), -1)
                cv2.putText(
                    frame,
                    "EYES OPEN" if eyes_open else "EYES CLOSED" if face_detected else "NO FACE",
                    (14, 29),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.72,
                    banner_color,
                    2,
                    cv2.LINE_AA,
                )

                self._publish_frame(
                    frame,
                    running=True,
                    camera_ready=True,
                    face_detected=face_detected,
                    face_view=face_view,
                    eyes=eyes_status,
                    closed_seconds=round(closed_seconds, 1),
                    alarm_active=alarm_active,
                    message=message,
                )
        finally:
            self._stop_alarm()
            camera.release()
            with self._lock:
                self._set_stopped_locked("Monitoring stopped.")


app = Flask(__name__)
app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost", "[::1]"]
monitor = MonitoringService(camera_index=int(os.environ.get("CAMERA_INDEX", "0")))
DASHBOARD_TOKEN = secrets.token_urlsafe(32)


@app.before_request
def protect_local_endpoints():
    """Block cross-origin pages from controlling or embedding the monitor."""
    if not (request.path.startswith("/api/") or request.path == "/video_feed"):
        return None
    supplied = request.headers.get("X-Dashboard-Token") or request.args.get("token", "")
    if not hmac.compare_digest(supplied, DASHBOARD_TOKEN):
        abort(403)
    return None


@app.after_request
def add_security_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; "
        "style-src 'self'; script-src 'self'; connect-src 'self'"
    )
    return response


@app.get("/")
def index():
    return render_template("index.html", dashboard_token=DASHBOARD_TOKEN)


@app.get("/video_feed")
def video_feed():
    return Response(
        monitor.frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def status():
    return jsonify(monitor.status())


@app.post("/api/start")
def start_monitoring():
    started = monitor.start()
    return jsonify({"started": started, "status": monitor.status()})


@app.post("/api/stop")
def stop_monitoring():
    stopped = monitor.stop()
    return jsonify({"stopped": stopped, "status": monitor.status()})


atexit.register(monitor.stop)


if __name__ == "__main__":
    port = int(os.environ.get("WEB_PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
