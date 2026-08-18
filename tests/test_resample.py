"""Small numerical checks for the resampling routines."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from resample import bilinear, nearest_neighbour  # noqa: E402


class ResamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.array([[[0], [100]], [[200], [255]]], dtype=np.uint8)

    def test_nearest_neighbour_uses_closest_pixel(self) -> None:
        actual = nearest_neighbour(self.image, 3, 3)
        expected = np.array([[[0], [0], [100]], [[0], [0], [100]], [[200], [200], [255]]], dtype=np.uint8)
        np.testing.assert_array_equal(actual, expected)

    def test_bilinear_blends_four_neighbours(self) -> None:
        actual = bilinear(self.image, 3, 3)
        expected = np.array([[[0], [50], [100]], [[100], [139], [178]], [[200], [228], [255]]], dtype=np.uint8)
        np.testing.assert_array_equal(actual, expected)

    def test_identity_size_preserves_pixels(self) -> None:
        np.testing.assert_array_equal(bilinear(self.image, 2, 2), self.image)


if __name__ == "__main__":
    unittest.main()
