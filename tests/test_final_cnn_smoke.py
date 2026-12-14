"""Opt-in CPU checkpoint parity test against the saved development smoke outputs."""
import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dental_xray.inference import InferenceService


@unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_MODEL_TESTS"), "Requires external checkpoints and saved sample files")
class FinalCNNCheckpointSmokeTest(unittest.TestCase):
    def test_final_models_match_saved_pooled_features_and_probabilities(self):
        root = Path(os.environ["DENTAL_XRAY_ARTIFACT_ROOT"])
        image = Image.open(os.environ["DENTAL_XRAY_SMOKE_CROP"])
        reference = np.load(os.environ["DENTAL_XRAY_SMOKE_OUTPUTS"], allow_pickle=False)
        service = InferenceService(root, "cpu")
        for name, model_id in (("MobileNetV2", "a2_mobilenetv2"),
                               ("ResNet50", "a2_resnet50"),
                               ("EfficientNet-B0", "a2_efficientnet_b0")):
            pooled, probabilities = service._load(model_id).extract(image)
            np.testing.assert_allclose(pooled.numpy()[0], reference[name + "_pooled"][0], rtol=1e-5, atol=2e-5)
            np.testing.assert_allclose(probabilities, reference[name + "_probabilities"][0], rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
