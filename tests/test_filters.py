import unittest

import torch

from gpu_image_capstone.filters import apply_filter


class ImageFilterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.image = torch.rand((24, 32, 3), dtype=torch.float32)

    def test_filters_preserve_dimensions_and_valid_range(self):
        for name in ("blur", "sharpen", "edges"):
            with self.subTest(name=name):
                result = apply_filter(self.image, name)
                self.assertEqual(result.shape, self.image.shape)
                self.assertTrue(torch.isfinite(result).all().item())
                self.assertGreaterEqual(result.min().item(), 0.0)
                self.assertLessEqual(result.max().item(), 1.0)

    def test_edge_filter_highlights_a_step_boundary(self):
        image = torch.zeros((17, 17, 3), dtype=torch.float32)
        image[:, 9:, :] = 1.0
        edges = apply_filter(image, "edges")
        self.assertGreater(edges[:, 8, :].mean().item(), edges[:, 2, :].mean().item())

    def test_invalid_image_shape_and_filter_are_rejected(self):
        with self.assertRaises(ValueError):
            apply_filter(torch.zeros((10, 10)), "blur")
        with self.assertRaises(ValueError):
            apply_filter(self.image, "emboss")


if __name__ == "__main__":
    unittest.main()
