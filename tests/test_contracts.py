import unittest
from pathlib import Path

from dental_xray.inference import InferenceService
from dental_xray.registry import ModelRegistry


class RegistryContractTests(unittest.TestCase):
    def test_registry_has_37_unique_configurations(self):
        models = ModelRegistry().list()
        self.assertEqual(len(models), 37)
        self.assertEqual(len({model["id"] for model in models}), 37)

    def test_comparison_rejects_incompatible_label_sets(self):
        service = InferenceService(artifact_root=Path("artifacts"), device="cpu")
        with self.assertRaisesRegex(ValueError, "share task"):
            service.compare(["a2_mobilenetv2", "a1_dentex4_cnn_plain"], object(), "lesion_crop")

    def test_input_kind_is_required(self):
        service = InferenceService(artifact_root=Path("artifacts"), device="cpu")
        with self.assertRaisesRegex(ValueError, "requires input_kind"):
            service.predict_classification("a2_mobilenetv2", object(), "radiograph")


if __name__ == "__main__":
    unittest.main()
