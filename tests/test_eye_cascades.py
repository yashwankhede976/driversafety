import unittest

import numpy as np

import driver_safety


class FakeCascade:
    def __init__(self, boxes):
        self.boxes = np.array(boxes, dtype=np.int32)
        self.options = None

    def detectMultiScale(self, _image, **options):
        self.options = options
        return self.boxes


class EyeCascadeTests(unittest.TestCase):
    def setUp(self):
        self.original_eye = driver_safety.EYE_CASCADE
        self.original_glasses = driver_safety.EYE_GLASSES_CASCADE
        self.image = np.zeros((100, 160), dtype=np.uint8)

    def tearDown(self):
        driver_safety.EYE_CASCADE = self.original_eye
        driver_safety.EYE_GLASSES_CASCADE = self.original_glasses

    def test_eyeglasses_cascade_is_used_as_fallback(self):
        primary = FakeCascade([])
        fallback = FakeCascade([(10, 10, 32, 32)])
        driver_safety.EYE_CASCADE = primary
        driver_safety.EYE_GLASSES_CASCADE = fallback
        self.assertEqual(len(driver_safety.detect_eyes(self.image)), 1)
        self.assertIsNotNone(fallback.options)

    def test_profile_detection_accepts_fewer_neighbors(self):
        primary = FakeCascade([(10, 10, 32, 32)])
        driver_safety.EYE_CASCADE = primary
        driver_safety.EYE_GLASSES_CASCADE = FakeCascade([])
        driver_safety.detect_eyes(self.image, "left-profile")
        self.assertEqual(primary.options["minNeighbors"], 4)

    def test_tiny_eye_regions_are_filtered(self):
        driver_safety.EYE_CASCADE = FakeCascade([(0, 0, 29, 30), (0, 0, 31, 30)])
        driver_safety.EYE_GLASSES_CASCADE = FakeCascade([])
        eyes = driver_safety.detect_eyes(self.image)
        self.assertEqual(len(eyes), 1)


if __name__ == "__main__":
    unittest.main()
