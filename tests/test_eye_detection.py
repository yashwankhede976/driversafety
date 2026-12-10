import unittest

import cv2
import numpy as np

import driver_safety


class EyeOpennessTests(unittest.TestCase):
    def setUp(self):
        self.skin = np.full((40, 40), 150, dtype=np.uint8)

    def test_uniform_skin_is_not_an_open_eye(self):
        self.assertFalse(driver_safety.is_eye_open(self.skin))

    def test_closed_eye_line_is_not_an_open_eye(self):
        patch = self.skin.copy()
        patch[19:22, 6:34] = 100
        self.assertFalse(driver_safety.is_eye_open(patch))

    def test_high_contrast_iris_is_an_open_eye(self):
        patch = self.skin.copy()
        cv2.ellipse(patch, (20, 20), (14, 7), 0, 0, 360, 220, -1)
        cv2.circle(patch, (20, 20), 6, 70, -1)
        cv2.circle(patch, (20, 20), 4, 20, -1)
        self.assertTrue(driver_safety.is_eye_open(patch))

    def test_bright_eye_uses_relative_dark_threshold(self):
        patch = np.full((40, 40), 210, dtype=np.uint8)
        cv2.ellipse(patch, (20, 20), (14, 7), 0, 0, 360, 235, -1)
        cv2.circle(patch, (20, 20), 5, 90, -1)
        self.assertTrue(driver_safety.is_eye_open(patch))

    def test_dim_eye_uses_relative_dark_threshold(self):
        patch = np.full((40, 40), 85, dtype=np.uint8)
        cv2.ellipse(patch, (20, 20), (14, 7), 0, 0, 360, 115, -1)
        cv2.circle(patch, (20, 20), 5, 30, -1)
        self.assertTrue(driver_safety.is_eye_open(patch))


if __name__ == "__main__":
    unittest.main()
