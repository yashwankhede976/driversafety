"""Per-frame driver analysis shared by the desktop app and the web dashboard.

DriverAnalyzer uses the landmark model (accurate mode) when MediaPipe and the
model file are available, and otherwise falls back to the Haar cascade method
in driver_safety.py. Both paths return the same FrameAnalysis, so the alarm and
SMS logic does not care which one produced it.
"""

from dataclasses import dataclass, field

import cv2

from landmark_eyes import LandmarkEyeDetector, LandmarkUnavailable

STATUS_COLORS = {
    "open": (40, 220, 120),
    "closed": (30, 50, 240),
    "calibrating": (0, 210, 255),
}
FACE_COLOR = (100, 200, 255)


@dataclass
class FrameAnalysis:
    low_light: bool = False
    face: tuple = None            # (x, y, w, h, view) or None
    cached: bool = False          # face box reused from an earlier frame
    eye_state: str = None         # "open", "closed", "calibrating" or None
    eye_boxes: list = field(default_factory=list)   # [(x, y, w, h, status)]
    calibration_progress: float = 1.0


class DriverAnalyzer:
    """Find the driver and decide whether their eyes are open or closed.

    haar: the driver_safety module (passed in so this file does not import it
    and create a circular import when driver_safety.py is run directly).
    """

    def __init__(self, haar, use_landmarks=True, model_path=None):
        self.haar = haar
        self.landmarks = None
        self.fallback_reason = None
        if use_landmarks:
            try:
                self.landmarks = LandmarkEyeDetector(model_path)
            except LandmarkUnavailable as exc:
                self.fallback_reason = str(exc)
        self.mode = "landmarks" if self.landmarks else "haar"
        self._tracker = haar.FaceTracker()
        self._calibrator = haar.EyeCalibrator()
        self._last_state = None

    def reset(self):
        self._tracker = self.haar.FaceTracker()
        self._calibrator.reset()
        self._last_state = None
        if self.landmarks:
            self.landmarks.reset()

    def close(self):
        if self.landmarks:
            self.landmarks.close()

    def analyze(self, frame_bgr):
        """Analyze one mirrored BGR frame."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # A near-black frame shows nothing. Report it instead of treating the
        # missing eyes as closed, which would start the alarm and the SMS.
        if self.haar.too_dark(gray):
            self._tracker.update(None)
            self._last_state = None
            return FrameAnalysis(low_light=True)
        if self.landmarks:
            return self._analyze_landmarks(frame_bgr)
        return self._analyze_haar(gray)

    def _analyze_landmarks(self, frame_bgr):
        result = self.landmarks.detect(frame_bgr)
        detected = (*result.face_box, result.face_view) if result else None
        face, cached = self._tracker.update(detected)
        if face is None:
            self._last_state = None
            return FrameAnalysis()

        if result:
            state = "closed" if result.eyes_closed else "open"
            self._last_state = state
            boxes = [(*box, state) for box in result.eye_boxes]
        else:
            # Landmarks dropped out for a few frames (head turn, motion blur).
            # Hold the last state instead of flipping on missing data.
            state = self._last_state
            boxes = []
        return FrameAnalysis(face=face, cached=cached, eye_state=state, eye_boxes=boxes)

    def _analyze_haar(self, gray):
        haar = self.haar
        analysis_gray, detection_gray = haar.preprocess(gray)
        face, cached = self._tracker.update(haar.detect_driver_face(detection_gray))
        if face is None:
            return FrameAnalysis(calibration_progress=self._calibrator.progress)

        state, raw_boxes = haar.analyze_eyes(
            analysis_gray, detection_gray, face, self._calibrator, float(gray.mean())
        )
        cal = self._calibrator
        boxes = []
        for x, y, w, h, contrast in raw_boxes:
            if state == "calibrating":
                status = "calibrating"
            elif cal.baseline and contrast >= cal.baseline * cal.ratio:
                status = "open"
            else:
                status = "closed"
            boxes.append((x, y, w, h, status))
        return FrameAnalysis(
            face=face, cached=cached, eye_state=state, eye_boxes=boxes,
            calibration_progress=cal.progress,
        )

    @staticmethod
    def draw(frame, analysis):
        """Draw the face box, view label and one marker per eye."""
        if analysis.face is None:
            return
        x, y, w, h, view = analysis.face
        cv2.rectangle(frame, (x, y), (x + w, y + h), FACE_COLOR, 2)
        label = f"{view} (tracked)" if analysis.cached else view
        cv2.putText(frame, label, (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, FACE_COLOR, 1, cv2.LINE_AA)
        for ex, ey, ew, eh, status in analysis.eye_boxes:
            cv2.circle(frame, (ex + ew // 2, ey + eh // 2), max(4, ew // 2),
                       STATUS_COLORS[status], 2)
