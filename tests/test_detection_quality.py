import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from dental_xray.quality import detection_metrics, get_detection_quality, image_fingerprint


class DetectionQualityTests(unittest.TestCase):
    def test_wrong_class_and_duplicate_are_false_positives(self):
        box = [0, 0, 10, 10]
        ground_truth = [{"class": "PAI 3", "box_xyxy": box}]
        predictions = [{"class": label, "box_xyxy": box, "confidence": score}
                       for label, score in (("PAI 4", .9), ("PAI 3", .8), ("PAI 3", .7))]
        result = detection_metrics(predictions, ground_truth)
        self.assertEqual(result["matched"], 1)
        self.assertEqual(result["false_positives"], 2)
        self.assertAlmostEqual(result["precision"], 1 / 3)
        self.assertEqual(result["recall"], 1)
        self.assertEqual(result["f1"], .5)
        self.assertEqual(result["mean_matched_iou"], 1)

    def test_empty_predictions_are_misses_and_precision_is_undefined(self):
        result = detection_metrics([], [{"class": "PAI 3", "box_xyxy": [0, 0, 10, 10]}])
        self.assertIsNone(result["precision"])
        self.assertIsNone(result["mean_matched_iou"])
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["f1"], 0)
        self.assertEqual(result["missed"], 1)

    def test_filename_cannot_match_different_image_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "HANOI" / "Detection"
            directory.mkdir(parents=True)
            image = Image.new("RGB", (20, 10), "black")
            reference = {"demo_pixel_sha256": image_fingerprint(image), "image_size": [20, 10],
                         "source_image": "demo.jpg", "split": "validation", "annotations": []}
            (directory / "demo.json").write_text(json.dumps(reference))
            self.assertIsNotNone(get_detection_quality(image, [], root))
            self.assertIsNone(get_detection_quality(Image.new("RGB", (20, 10), "white"), [], root))
