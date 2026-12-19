import base64
from io import BytesIO
import unittest

import numpy as np
from PIL import Image
import torch

from dental_xray.adapters.segmentation import Segmenter


class SegmentationMetricsTests(unittest.TestCase):
    def predict(self, probabilities):
        values = torch.tensor(probabilities, dtype=torch.float32)
        segmenter = Segmenter.__new__(Segmenter)
        segmenter.device = "cpu"
        segmenter.model = lambda _: torch.logit(values)[None, None]
        result = segmenter(Image.new("RGB", (values.shape[1], values.shape[0])))
        mask = np.asarray(Image.open(BytesIO(base64.b64decode(result["mask_png"])))) > 0
        return result, mask

    def test_foreground_probability_and_area(self):
        result, mask = self.predict([[0.1, 0.5], [0.7, 0.9]])
        self.assertEqual(result["lesion_pixels"], 3)
        self.assertEqual(result["lesion_pixels"], int(mask.sum()))
        self.assertAlmostEqual(result["lesion_area_fraction"], 0.75)
        self.assertAlmostEqual(result["mean_lesion_probability"], 0.7)
        self.assertAlmostEqual(result["peak_lesion_probability"], 0.9)
        self.assertEqual(result["mask_threshold"], 0.5)

    def test_empty_mask_probability_is_unavailable(self):
        result, mask = self.predict([[0.1, 0.2], [0.3, 0.4]])
        self.assertFalse(mask.any())
        self.assertEqual(result["lesion_pixels"], 0)
        self.assertEqual(result["lesion_area_fraction"], 0)
        self.assertIsNone(result["mean_lesion_probability"])
        self.assertAlmostEqual(result["peak_lesion_probability"], 0.4)


if __name__ == "__main__":
    unittest.main()
