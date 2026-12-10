import unittest

import driver_safety


class FaceGeometryTests(unittest.TestCase):
    def test_unmirror_box_maps_to_source_coordinates(self):
        mirrored_box = (20, 30, 100, 120)
        self.assertEqual(
            driver_safety._unmirror_box(mirrored_box, 640),
            (520, 30, 100, 120),
        )

    def test_largest_box_prefers_closest_face(self):
        boxes = [(0, 0, 120, 120), (10, 10, 180, 160), (20, 20, 130, 140)]
        self.assertEqual(driver_safety._largest_box(boxes), (10, 10, 180, 160))

    def test_largest_box_handles_no_faces(self):
        self.assertIsNone(driver_safety._largest_box([]))


if __name__ == "__main__":
    unittest.main()
