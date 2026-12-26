import unittest

import numpy as np

import landmark_eyes as le


def eye_points(opening):
    """Six eye landmarks: width 20 px, total vertical opening `opening` px."""
    half = opening / 2.0
    pts = {i: (0.0, 0.0) for i in range(500)}
    a, b, c, d, e, f = le.RIGHT_EYE
    pts[a] = (0.0, 0.0)
    pts[b] = (6.0, -half)
    pts[c] = (14.0, -half)
    pts[d] = (20.0, 0.0)
    pts[e] = (14.0, half)
    pts[f] = (6.0, half)
    return pts


class EyeAspectRatioTests(unittest.TestCase):
    def test_wide_open_eye(self):
        # vertical sum 2*8 = 16, width 2*20 = 40 -> 0.4
        self.assertAlmostEqual(le.eye_aspect_ratio(eye_points(8.0), le.RIGHT_EYE), 0.4)

    def test_closed_eye_is_near_zero(self):
        self.assertLess(le.eye_aspect_ratio(eye_points(0.5), le.RIGHT_EYE), 0.03)

    def test_degenerate_eye_width_returns_zero(self):
        pts = {i: (1.0, 1.0) for i in range(500)}
        self.assertEqual(le.eye_aspect_ratio(pts, le.RIGHT_EYE), 0.0)


class FaceViewTests(unittest.TestCase):
    def test_nose_centered_is_frontal(self):
        self.assertEqual(le.face_view_from_landmarks(50, 0, 100), "frontal")

    def test_nose_near_left_cheek_is_left_profile(self):
        self.assertEqual(le.face_view_from_landmarks(15, 0, 100), "left-profile")

    def test_nose_near_right_cheek_is_right_profile(self):
        self.assertEqual(le.face_view_from_landmarks(85, 0, 100), "right-profile")

    def test_zero_width_face_defaults_to_frontal(self):
        self.assertEqual(le.face_view_from_landmarks(5, 5, 5), "frontal")


class BoundingBoxTests(unittest.TestCase):
    def test_box_covers_points(self):
        pts = np.array([[10, 20], [30, 60], [20, 40]])
        self.assertEqual(le.bounding_box(pts), (10, 20, 20, 40))

    def test_padding_grows_box_on_all_sides(self):
        pts = np.array([[10, 10], [30, 30]])
        x, y, w, h = le.bounding_box(pts, pad=0.5)
        self.assertEqual((x, y, w, h), (0, 0, 40, 40))


class EyeStateFilterTests(unittest.TestCase):
    def test_open_eyes_stay_open(self):
        f = le.EyeStateFilter()
        self.assertFalse(f.update(0.34, 0.03))

    def test_high_blink_score_closes(self):
        f = le.EyeStateFilter()
        self.assertTrue(f.update(0.30, 0.72))

    def test_low_ear_closes_without_blendshapes(self):
        f = le.EyeStateFilter()
        self.assertTrue(f.update(0.03, None))

    def test_hysteresis_keeps_closed_until_clearly_open(self):
        f = le.EyeStateFilter()
        f.update(0.03, 0.72)
        self.assertTrue(f.update(0.30, 0.45))   # blink score still above reopen limit
        self.assertFalse(f.update(0.34, 0.05))  # clearly open

    def test_half_open_does_not_flicker_closed(self):
        f = le.EyeStateFilter()
        self.assertFalse(f.update(0.22, 0.30))
        self.assertFalse(f.update(0.22, 0.45))


class MissingModelTests(unittest.TestCase):
    def test_missing_model_file_raises_clear_error(self):
        with self.assertRaises(le.LandmarkUnavailable) as ctx:
            le.LandmarkEyeDetector(model_path="/nonexistent/face_landmarker.task")
        self.assertIn("download_model.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
