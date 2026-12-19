import unittest
import numpy as np
from dental_xray.quality import segmentation_metrics


class SegmentationQualityTests(unittest.TestCase):
    def test_partial_overlap_counts_foreground_only(self):
        prediction = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        truth = np.array([[1, 0], [1, 0]], dtype=np.uint8)
        result = segmentation_metrics(prediction, truth)
        self.assertAlmostEqual(result["dice"], .5)
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertEqual(result["true_positive_pixels"], 1)

    def test_empty_prediction_with_lesion_scores_zero(self):
        result = segmentation_metrics(np.zeros((2, 2)), np.ones((2, 2)))
        self.assertEqual(result["dice"], 0)
        self.assertEqual(result["iou"], 0)

    def test_both_empty_convention_and_invalid_dimensions(self):
        result = segmentation_metrics(np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertEqual(result["dice"], 1)
        self.assertEqual(result["iou"], 1)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            segmentation_metrics(np.zeros((2, 2)), np.zeros((3, 2)))
