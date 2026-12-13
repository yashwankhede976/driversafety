import unittest

import numpy as np

import driver_safety
from driver_safety import EyeCalibrator


class BrightenTests(unittest.TestCase):
    def test_dark_frame_is_lifted(self):
        dark = np.full((60, 60), 10, dtype=np.uint8)
        self.assertGreater(driver_safety.brighten(dark).mean(), 60)

    def test_bright_frame_is_unchanged(self):
        bright = np.full((60, 60), 150, dtype=np.uint8)
        self.assertTrue(np.array_equal(driver_safety.brighten(bright), bright))

    def test_preprocess_returns_two_same_size_images(self):
        gray = np.random.default_rng(0).integers(0, 30, (48, 64), dtype=np.uint8)
        analysis, detection = driver_safety.preprocess(gray)
        self.assertEqual(analysis.shape, gray.shape)
        self.assertEqual(detection.shape, gray.shape)


class EyeCalibratorTests(unittest.TestCase):
    def calibrated(self, baseline=20.0, frames=5):
        calibrator = EyeCalibrator(frames=frames, ratio=0.8)
        for _ in range(frames):
            self.assertEqual(calibrator.classify([baseline]), "calibrating")
        self.assertTrue(calibrator.calibrated)
        return calibrator

    def test_frames_without_eyes_do_not_count_toward_calibration(self):
        calibrator = EyeCalibrator(frames=3)
        for _ in range(10):
            calibrator.classify([])
        self.assertFalse(calibrator.calibrated)

    def test_contrast_near_baseline_is_open(self):
        self.assertEqual(self.calibrated().classify([17.0]), "open")

    def test_low_contrast_is_closed(self):
        self.assertEqual(self.calibrated().classify([12.0]), "closed")

    def test_no_eyes_after_calibration_is_closed(self):
        self.assertEqual(self.calibrated().classify([]), "closed")

    def test_reset_requires_new_calibration(self):
        calibrator = self.calibrated()
        calibrator.reset()
        self.assertEqual(calibrator.classify([20.0]), "calibrating")


if __name__ == "__main__":
    unittest.main()


class LightingTests(unittest.TestCase):
    def test_near_black_frame_is_too_dark(self):
        self.assertTrue(driver_safety.too_dark(np.full((10, 10), 5, dtype=np.uint8)))
        self.assertFalse(driver_safety.too_dark(np.full((10, 10), 20, dtype=np.uint8)))

    def test_large_lighting_change_restarts_calibration(self):
        calibrator = EyeCalibrator(frames=3, ratio=0.8, brightness_factor=2.0)
        for _ in range(3):
            calibrator.classify([20.0], brightness=20.0)
        self.assertTrue(calibrator.calibrated)
        self.assertEqual(calibrator.classify([20.0], brightness=30.0), "open")
        self.assertEqual(calibrator.classify([40.0], brightness=120.0), "calibrating")
        self.assertFalse(calibrator.calibrated)
