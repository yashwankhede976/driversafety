"""Landmark-based eye state detection (MediaPipe Face Landmarker).

Haar cascades only locate an eye region; they cannot tell open from closed.
This module reads 478 face landmarks and the model's blink blendshape scores,
which respond directly to eyelid position, so a closed eye is detected as
reliably as an open one. It works from frontal views to roughly 60 degrees of
head turn, with or without glasses.

The pure helpers (eye_aspect_ratio, face_view_from_landmarks, EyeStateFilter)
need only NumPy so they can be unit tested without MediaPipe. MediaPipe is
imported lazily by LandmarkEyeDetector.
"""

import os
import time
from dataclasses import dataclass, field

import numpy as np

# MediaPipe FaceMesh indices: p1..p6 for the eye aspect ratio.
# Order: outer corner, upper-outer, upper-inner, inner corner, lower-inner, lower-outer.
RIGHT_EYE = (33, 160, 158, 133, 153, 144)
LEFT_EYE = (362, 385, 387, 263, 373, 380)
NOSE_TIP = 1
LEFT_CHEEK = 234
RIGHT_CHEEK = 454

# Measured on live video: open eyes read EAR about 0.27-0.36 and blink score
# below 0.12; shut eyes read EAR about 0.03 and blink score about 0.7.
# Two thresholds (hysteresis) stop a half-closed lid from flickering.
BLINK_CLOSE = 0.55       # blink score above this closes the eyes
BLINK_OPEN = 0.35        # blink score must fall below this to reopen
EAR_CLOSE = 0.12         # EAR below this closes the eyes
EAR_OPEN = 0.18          # EAR must rise above this to reopen

# Nose position between the cheeks: about 0.5 when facing the camera.
FRONTAL_RANGE = (0.35, 0.65)

DEFAULT_MODEL = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "face_landmarker.task"
)


class LandmarkUnavailable(RuntimeError):
    """MediaPipe or its model file is missing."""


def eye_aspect_ratio(points, indices):
    """Eye aspect ratio: eyelid opening divided by eye width.

    points: array of (x, y) landmark pixel coordinates.
    indices: six landmark indices in the order of RIGHT_EYE / LEFT_EYE.
    """
    p = [np.asarray(points[i], dtype=float) for i in indices]
    width = 2.0 * np.linalg.norm(p[0] - p[3])
    if width < 1e-6:
        return 0.0
    height = np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])
    return float(height / width)


def face_view_from_landmarks(nose_x, left_x, right_x):
    """Classify head turn as frontal, left-profile or right-profile."""
    span = right_x - left_x
    if span <= 0:
        return "frontal"
    ratio = (nose_x - left_x) / span
    if ratio < FRONTAL_RANGE[0]:
        return "left-profile"
    if ratio > FRONTAL_RANGE[1]:
        return "right-profile"
    return "frontal"


def bounding_box(points, indices=None, pad=0.0):
    """Integer (x, y, w, h) box around landmark points, padded by a fraction."""
    pts = np.asarray(points if indices is None else [points[i] for i in indices], dtype=float)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    w, h = x1 - x0, y1 - y0
    x0 -= w * pad
    y0 -= h * pad
    return int(x0), int(y0), max(1, int(w * (1 + 2 * pad))), max(1, int(h * (1 + 2 * pad)))


class EyeStateFilter:
    """Decide open or closed from EAR and blink score, with hysteresis."""

    def __init__(self):
        self.closed = False

    def reset(self):
        self.closed = False

    def update(self, ear, blink):
        """Return True while the eyes are closed.

        ear: mean EAR of both eyes. blink: mean blink blendshape score, or
        None when the model gave no blendshapes (EAR alone is then used).
        """
        if self.closed:
            reopened = ear > EAR_OPEN and (blink is None or blink < BLINK_OPEN)
            if reopened:
                self.closed = False
        else:
            if ear < EAR_CLOSE or (blink is not None and blink > BLINK_CLOSE):
                self.closed = True
        return self.closed


@dataclass
class LandmarkResult:
    face_box: tuple            # (x, y, w, h) in frame pixels
    face_view: str             # frontal / left-profile / right-profile
    eye_boxes: list = field(default_factory=list)   # [(x, y, w, h), ...]
    ear: float = 0.0
    blink: float = None
    eyes_closed: bool = False


class LandmarkEyeDetector:
    """Run the MediaPipe Face Landmarker on video frames."""

    def __init__(self, model_path=None):
        model_path = model_path or DEFAULT_MODEL
        if not os.path.isfile(model_path):
            raise LandmarkUnavailable(
                f"Model file not found: {model_path}. Run: python download_model.py"
            )
        # Quiet the C++ runtime's INFO logging before MediaPipe loads.
        os.environ.setdefault("GLOG_minloglevel", "2")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise LandmarkUnavailable(
                "MediaPipe is not installed. Run: pip install -r requirements-accurate.txt"
            ) from exc

        self._mp = mp
        try:
            self._landmarker = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=model_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_faces=1,
                    output_face_blendshapes=True,
                )
            )
        except Exception as exc:  # corrupt model, unsupported platform
            raise LandmarkUnavailable(f"Could not start the landmark model: {exc}") from exc
        self._filter = EyeStateFilter()
        self._last_ms = 0

    def reset(self):
        self._filter.reset()

    def _timestamp_ms(self):
        now = int(time.monotonic() * 1000)
        self._last_ms = max(now, self._last_ms + 1)  # MediaPipe needs strictly increasing
        return self._last_ms

    def detect(self, frame_bgr):
        """Return a LandmarkResult for the largest face, or None if no face."""
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms())
        if not result.face_landmarks:
            self._filter.reset()
            return None

        height, width = rgb.shape[:2]
        points = np.array([[p.x * width, p.y * height] for p in result.face_landmarks[0]])

        ear = (eye_aspect_ratio(points, RIGHT_EYE) + eye_aspect_ratio(points, LEFT_EYE)) / 2.0
        blink = None
        if result.face_blendshapes:
            scores = {c.category_name: c.score for c in result.face_blendshapes[0]}
            if "eyeBlinkLeft" in scores and "eyeBlinkRight" in scores:
                blink = (scores["eyeBlinkLeft"] + scores["eyeBlinkRight"]) / 2.0

        return LandmarkResult(
            face_box=bounding_box(points),
            face_view=face_view_from_landmarks(
                points[NOSE_TIP][0], points[LEFT_CHEEK][0], points[RIGHT_CHEEK][0]
            ),
            eye_boxes=[
                bounding_box(points, RIGHT_EYE, pad=0.25),
                bounding_box(points, LEFT_EYE, pad=0.25),
            ],
            ear=ear,
            blink=blink,
            eyes_closed=self._filter.update(ear, blink),
        )

    def close(self):
        self._landmarker.close()
