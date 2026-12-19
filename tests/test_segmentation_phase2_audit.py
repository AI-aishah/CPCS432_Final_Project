import unittest

import numpy as np

from scripts.segmentation_phase2_audit import rasterize_polygon_annotations


class SegmentationGroundTruthRegressionTests(unittest.TestCase):
    def test_only_periapical_category_is_binary_foreground(self):
        annotations = [
            {"id": 1, "category_id": 1, "iscrowd": 0,
             "segmentation": [[1, 1, 5, 1, 5, 5, 1, 5]]},
            {"id": 2, "category_id": 2, "iscrowd": 0,
             "segmentation": [[8, 2, 12, 2, 12, 6, 8, 6]]},
        ]
        lesion = rasterize_polygon_annotations(annotations, 16, 10, category_id=2)
        crown = rasterize_polygon_annotations(annotations, 16, 10, category_id=1)
        self.assertTrue(lesion.any())
        self.assertTrue(crown.any())
        self.assertFalse(np.logical_and(lesion, crown).any())
        self.assertEqual(int(lesion.sum()), 25)
        self.assertEqual(int(crown.sum()), 25)

    def test_unannotated_lesion_mask_is_empty(self):
        annotations = [{"id": 1, "category_id": 1, "iscrowd": 0,
                        "segmentation": [[1, 1, 4, 1, 4, 4, 1, 4]]}]
        lesion = rasterize_polygon_annotations(annotations, 8, 8, category_id=2)
        self.assertEqual(lesion.shape, (8, 8))
        self.assertEqual(int(lesion.sum()), 0)


if __name__ == "__main__":
    unittest.main()
