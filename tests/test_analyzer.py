import unittest

import numpy as np

import driver_safety
from analyzer import DriverAnalyzer
from landmark_eyes import LandmarkResult


class FakeLandmarks:
    """Returns scripted results; None simulates a dropout."""

    def __init__(self, results):
        self.results = list(results)
        self.reset_calls = 0

    def detect(self, _frame):
        return self.results.pop(0)

    def reset(self):
        self.reset_calls += 1

    def close(self):
        pass


def result(closed):
    return LandmarkResult(
        face_box=(40, 30, 80, 90),
        face_view="frontal",
        eye_boxes=[(50, 50, 20, 10), (90, 50, 20, 10)],
        ear=0.03 if closed else 0.34,
        blink=0.7 if closed else 0.03,
        eyes_closed=closed,
    )


def make_analyzer(results):
    analyzer = DriverAnalyzer(driver_safety, use_landmarks=False)
    analyzer.landmarks = FakeLandmarks(results)
    analyzer.mode = "landmarks"
    return analyzer


BRIGHT = np.full((120, 160, 3), 100, dtype=np.uint8)
DARK = np.full((120, 160, 3), 2, dtype=np.uint8)


class LandmarkAnalysisTests(unittest.TestCase):
    def test_open_eyes_are_reported_open(self):
        analysis = make_analyzer([result(False)]).analyze(BRIGHT)
        self.assertEqual(analysis.eye_state, "open")
        self.assertEqual(analysis.face[:4], (40, 30, 80, 90))
        self.assertTrue(all(box[4] == "open" for box in analysis.eye_boxes))

    def test_closed_eyes_are_reported_closed(self):
        analysis = make_analyzer([result(True)]).analyze(BRIGHT)
        self.assertEqual(analysis.eye_state, "closed")
        self.assertTrue(all(box[4] == "closed" for box in analysis.eye_boxes))

    def test_dropout_holds_last_state_briefly(self):
        analyzer = make_analyzer([result(True), None, None])
        analyzer.analyze(BRIGHT)
        held = analyzer.analyze(BRIGHT)
        self.assertEqual(held.eye_state, "closed")
        self.assertTrue(held.cached)
        self.assertEqual(held.eye_boxes, [])

    def test_long_dropout_clears_the_face(self):
        grace = driver_safety.FACE_MISS_GRACE_FRAMES
        analyzer = make_analyzer([result(False)] + [None] * (grace + 1))
        analyzer.analyze(BRIGHT)
        analysis = None
        for _ in range(grace + 1):
            analysis = analyzer.analyze(BRIGHT)
        self.assertIsNone(analysis.face)
        self.assertIsNone(analysis.eye_state)

    def test_no_face_ever_seen_reports_no_face(self):
        analysis = make_analyzer([None]).analyze(BRIGHT)
        self.assertIsNone(analysis.face)
        self.assertIsNone(analysis.eye_state)


class LightingAndFallbackTests(unittest.TestCase):
    def test_dark_frame_is_flagged_and_skips_detection(self):
        analyzer = make_analyzer([])   # an empty script would raise if detect ran
        analysis = analyzer.analyze(DARK)
        self.assertTrue(analysis.low_light)
        self.assertIsNone(analysis.face)

    def test_missing_model_falls_back_to_haar(self):
        analyzer = DriverAnalyzer(driver_safety, model_path="/nonexistent/model.task")
        self.assertEqual(analyzer.mode, "haar")
        self.assertIn("download_model.py", analyzer.fallback_reason)

    def test_haar_mode_returns_a_frame_analysis(self):
        analyzer = DriverAnalyzer(driver_safety, use_landmarks=False)
        analysis = analyzer.analyze(BRIGHT)
        self.assertFalse(analysis.low_light)
        self.assertIsNone(analysis.face)   # a flat grey frame contains no face

    def test_draw_handles_missing_face(self):
        frame = BRIGHT.copy()
        DriverAnalyzer.draw(frame, make_analyzer([None]).analyze(BRIGHT))
        self.assertTrue(np.array_equal(frame, BRIGHT))

    def test_draw_marks_face_and_eyes(self):
        analyzer = make_analyzer([result(False)])
        frame = BRIGHT.copy()
        DriverAnalyzer.draw(frame, analyzer.analyze(BRIGHT))
        self.assertFalse(np.array_equal(frame, BRIGHT))


if __name__ == "__main__":
    unittest.main()
