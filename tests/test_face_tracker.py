import unittest

from driver_safety import FaceTracker


class FaceTrackerTests(unittest.TestCase):
    def test_new_detection_replaces_cached_face(self):
        tracker = FaceTracker(grace_frames=2)
        first = (1, 2, 100, 120, "frontal")
        second = (5, 6, 110, 130, "left-profile")
        self.assertEqual(tracker.update(first), (first, False))
        self.assertEqual(tracker.update(second), (second, False))

    def test_short_dropout_reuses_last_face(self):
        tracker = FaceTracker(grace_frames=2)
        face = (1, 2, 100, 120, "frontal")
        tracker.update(face)
        self.assertEqual(tracker.update(None), (face, True))
        self.assertEqual(tracker.update(None), (face, True))

    def test_cache_expires_after_grace_period(self):
        tracker = FaceTracker(grace_frames=1)
        face = (1, 2, 100, 120, "frontal")
        tracker.update(face)
        tracker.update(None)
        self.assertEqual(tracker.update(None), (None, False))


if __name__ == "__main__":
    unittest.main()
