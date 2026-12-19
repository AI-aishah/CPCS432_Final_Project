import base64
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from dental_xray import InferenceService


class DetectionReportingTests(unittest.TestCase):
    def test_original_reporting_threshold_filters_before_overlay(self):
        image = Image.new("RGB", (200, 100))
        candidates = [
            {"class": "PAI 3", "confidence": 0.249, "box_xyxy": [10, 40, 30, 60]},
            {"class": "PAI 4", "confidence": 0.25, "box_xyxy": [100, 40, 130, 60]},
            {"class": "PAI 5", "confidence": 0.8, "box_xyxy": [150, 40, 180, 60]},
        ]
        service = InferenceService(artifact_root=Path("artifacts"), device="cpu")
        with patch.object(service, "_load", return_value=lambda _: candidates):
            result = service.analyze(image, "a2_fcos", input_kind="radiograph")
        self.assertEqual(result["detections"], candidates[1:])
        self.assertEqual(result["candidate_count"], 3)
        self.assertEqual(result["confidence_threshold"], 0.25)
        overlay = np.asarray(Image.open(BytesIO(base64.b64decode(result["annotated_png"]))))
        np.testing.assert_array_equal(overlay[40:61, 10:31], 0)

    def test_all_candidates_below_threshold_produces_empty_overlay(self):
        image = Image.new("RGB", (200, 100), "gray")
        service = InferenceService(artifact_root=Path("artifacts"), device="cpu")
        candidates = [{"class": "PAI 3", "confidence": 0.05, "box_xyxy": [20, 20, 40, 40]}]
        with patch.object(service, "_load", return_value=lambda _: candidates):
            result = service.analyze(image, "a2_retinanet", input_kind="radiograph")
        self.assertEqual(result["detections"], [])
        overlay = Image.open(BytesIO(base64.b64decode(result["annotated_png"])))
        self.assertEqual(overlay.tobytes(), image.tobytes())
