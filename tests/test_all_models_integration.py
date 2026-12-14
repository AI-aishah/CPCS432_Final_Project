"""Opt-in full CPU real-checkpoint smoke suite (never held-out evaluation)."""
import base64
import io
import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dental_xray import InferenceService


@unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_ALL_MODEL_TESTS"), "Requires all audited checkpoints and development samples")
class AllModelsIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = InferenceService(Path(os.environ["DENTAL_XRAY_ARTIFACT_ROOT"]), "cpu")
        cls.hanoi_crop = Image.open(os.environ["DENTAL_XRAY_HANOI_CROP"])
        cls.tooth_crop = Image.open(os.environ["DENTAL_XRAY_DENTEX_CROP"])
        cls.radiograph = Image.open(os.environ["DENTAL_XRAY_RADIOGRAPH"])

    def test_all_registered_models_load_and_infer(self):
        for spec in self.service.list_models():
            mid, task = spec["id"], spec["task"]
            if mid.startswith("a1_"):
                image = self.hanoi_crop if spec["dataset"] == "hanoi" else self.tooth_crop
                result = self.service.analyze(image, mid, input_kind=spec["input_kind"])
                self.assertTrue(result.get("label") or result.get("labels"), mid)
            elif task == "classification":
                result = self.service.analyze(self.hanoi_crop, mid, input_kind="lesion_crop")
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
            elif task == "detection":
                result = self.service.analyze(self.radiograph, mid)
                annotated = Image.open(io.BytesIO(base64.b64decode(result["annotated_png"])))
                self.assertEqual(annotated.size, self.radiograph.size, mid)
                width, height = self.radiograph.size
                for detection in result["detections"]:
                    x1, y1, x2, y2 = detection["box_xyxy"]
                    self.assertTrue(0 <= x1 <= x2 <= width and 0 <= y1 <= y2 <= height, mid)
                    self.assertIn(detection["class"], ("PAI 3", "PAI 4", "PAI 5"))
            else:
                result = self.service.analyze(self.radiograph, mid)
                mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png"])))
                self.assertEqual(mask.size, self.radiograph.size, mid)
                self.assertEqual(result["size"], list(self.radiograph.size))

    def test_final_cnn_and_r3_reference_parity(self):
        image = self.hanoi_crop
        reference = np.load(os.environ["DENTAL_XRAY_R3_REFERENCE"], allow_pickle=False)
        result = self.service.analyze(image, "final_r3", input_kind="lesion_crop")
        np.testing.assert_allclose(list(result["probabilities"].values()), reference["prob"][0], atol=2e-6, rtol=1e-6)
        np.testing.assert_allclose(list(result["gate_weights"].values()), reference["gates"][0], atol=2e-6, rtol=1e-6)

    def test_voting_and_compatible_comparison(self):
        for model_id in ("final_e2", "final_e3"):
            output = self.service.analyze(self.hanoi_crop, model_id, input_kind="lesion_crop")
            expected = sum(output["weights"][name] * np.asarray(list(probabilities.values()))
                           for name, probabilities in output["member_probabilities"].items())
            np.testing.assert_allclose(list(output["probabilities"].values()), expected, atol=1e-12)
        comparison = self.service.compare(["a2_mobilenetv2", "a2_resnet50", "final_e3"],
                                          self.hanoi_crop, "lesion_crop")
        self.assertEqual(len(comparison), 3)

    def test_detection_and_segmentation_comparison(self):
        detections = self.service.compare(["a2_yolov8n", "a2_ssdlite320"],
                                          self.radiograph, "radiograph")
        masks = self.service.compare(["a2_fcn_resnet50", "a2_deeplabv3_mobilenetv3_large"],
                                     self.radiograph, "radiograph")
        self.assertEqual(len(detections), 2)
        self.assertEqual(len(masks), 2)
        self.assertTrue(all(item["task"] == "detection" for item in detections))
        self.assertTrue(all(item["task"] == "segmentation" for item in masks))


if __name__ == "__main__":
    unittest.main()
