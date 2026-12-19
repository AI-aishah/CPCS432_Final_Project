"""Streamlit UI smoke checks; no model weights are loaded by these tests."""
import unittest
import os
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False


@unittest.skipUnless(STREAMLIT_AVAILABLE, "Install requirements-app.txt to test the Streamlit interface")
class StreamlitApplicationTests(unittest.TestCase):
    app_file = Path(__file__).resolve().parents[1] / "streamlit_app.py"

    def test_analyze_sections_render_without_loading_weights(self):
        app = AppTest.from_file(str(self.app_file), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([radio.label for radio in app.radio], ["Section"])
        self.assertIn("Run analysis", [button.label for button in app.button])
        choices = {option.split(" · ")[0]: option for option in app.selectbox[2].options}
        base_ready = all(choices[name].endswith("ready")
                         for name in ("MobileNetV2", "ResNet50", "EfficientNet-B0"))
        self.assertEqual(choices["E2"].endswith("ready"), base_ready)
        if not base_ready:
            app.selectbox[2].set_value(choices["E2"]).run()
            self.assertTrue(any("artifact" in warning.value.lower() for warning in app.warning))

    def test_invalid_upload_shows_friendly_message(self):
        app = AppTest.from_file(str(self.app_file), default_timeout=30).run()
        app.file_uploader[0].set_value(("broken.png", b"not an image", "image/png")).run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("not a readable image" in error.value.lower() for error in app.error))

    def test_compare_models_section_renders(self):
        app = AppTest.from_file(str(self.app_file), default_timeout=30).run()
        app.radio[0].set_value("Compare Models").run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("Run comparison", [button.label for button in app.button])
        self.assertTrue(any(widget.label == "Compatible model group" for widget in app.selectbox))

    def test_model_library_section_renders_registry(self):
        app = AppTest.from_file(str(self.app_file), default_timeout=30).run()
        app.radio[0].set_value("Model Library").run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(widget.label == "Search models" for widget in app.text_input))
        self.assertTrue(any(widget.label == "Model details" for widget in app.selectbox))

    def test_task_switching_keeps_registered_models_and_compatible_inputs(self):
        app = AppTest.from_file(str(self.app_file), default_timeout=30).run()
        app.selectbox[0].set_value("Detection").run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(any(widget.label == "Dataset and input type" for widget in app.selectbox))
        self.assertTrue(any(widget.label == "Model" for widget in app.selectbox))
        app.selectbox[0].set_value("Segmentation").run()
        self.assertEqual(len(app.exception), 0)

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS"),
                         "Set DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 with local audited checkpoints")
    def test_uploaded_crop_runs_a_real_backend_checkpoint(self):
        sample = Path(os.environ["DENTAL_XRAY_HANOI_CROP"])
        app = AppTest.from_file(str(self.app_file), default_timeout=60).run()
        app.selectbox[2].set_value("MobileNetV2 · ready").run()
        app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(metric.label == "Predicted class" for metric in app.metric))
        self.assertFalse(app.error)

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS"),
                         "Set DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 with local audited checkpoints")
    def test_detection_result_renders_through_ui(self):
        sample = Path(os.environ.get("DENTAL_XRAY_DETECTION_RADIOGRAPH")
                      or os.environ["DENTAL_XRAY_RADIOGRAPH"])
        app = AppTest.from_file(str(self.app_file), default_timeout=90).run()
        app.selectbox[0].set_value("Detection").run()
        app.selectbox[1].set_value("YOLOv8n · ready").run()
        app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(metric.label == "Detections" for metric in app.metric))
        self.assertFalse(app.error)

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_HANOI_DETECTION_DIR"),
                         "Set DENTAL_XRAY_HANOI_DETECTION_DIR to verified HANOI demo radiographs")
    def test_all_detectors_render_hanoi_development_samples(self):
        import base64
        import io
        import json

        import numpy as np
        from PIL import Image

        directory = Path(os.environ["DENTAL_XRAY_HANOI_DETECTION_DIR"])
        samples = sorted(directory.glob("HANOI_Detection_*.png"))
        self.assertTrue(samples)
        grades = set()
        for sample in samples:
            annotation_path = sample.with_suffix(".json")
            if not annotation_path.is_file():
                annotation_path = (self.app_file.parent / "samples" / "demo_sample_records"
                                   / "HANOI" / "Detection" / annotation_path.name)
            annotation = json.loads(annotation_path.read_text())
            self.assertIn(annotation["split"], ("train", "validation"))
            grades.update(item["class"] for item in annotation["annotations"])
        self.assertEqual(grades, {"PAI 3", "PAI 4", "PAI 5"})
        app = AppTest.from_file(str(self.app_file), default_timeout=120).run()
        app.selectbox[0].set_value("Detection").run()
        for name in ("YOLOv8n", "RetinaNet", "SSDLite320", "FCOS"):
            app.selectbox[1].set_value(name + " · ready").run()
            for sample in samples:
                with self.subTest(model=name, sample=sample.name):
                    app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/png")).run()
                    app.button[0].click().run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    result = app.session_state["analysis_result"]["result"]
                    detections = result["detections"]
                    self.assertEqual(result["confidence_threshold"], 0.25)
                    self.assertGreaterEqual(result["candidate_count"], len(detections))
                    with Image.open(sample) as original:
                        width, height = original.size
                    self.assertEqual(result["image_size"], [width, height])
                    with Image.open(io.BytesIO(base64.b64decode(result["annotated_png"]))) as overlay:
                        self.assertEqual(overlay.size, (width, height))
                        if detections:
                            pixels = np.asarray(overlay)
                            self.assertTrue(np.any(np.all(pixels == [130, 12, 12], axis=-1)))
                    count = next(m for m in app.metric if m.label == "Detections")
                    self.assertEqual(count.value, str(len(detections)))
                    self.assertGreaterEqual(len(app.image), 2)
                    if not detections:
                        self.assertTrue(any("No detections" in info.value for info in app.info))
                        continue
                    table = app.dataframe[0].value
                    self.assertEqual(len(table), len(detections))
                    for (_, row), item in zip(table.iterrows(), detections, strict=True):
                        x1, y1, x2, y2 = item["box_xyxy"]
                        self.assertTrue(0 <= x1 < x2 <= width)
                        self.assertTrue(0 <= y1 < y2 <= height)
                        self.assertIn(item["class"], grades)
                        self.assertTrue(0.25 <= item["confidence"] <= 1)
                        self.assertEqual(row["PAI grade"], item["class"])
                        self.assertAlmostEqual(row["Confidence"], item["confidence"])
                        for field, coordinate in zip(("x1", "y1", "x2", "y2"), item["box_xyxy"]):
                            self.assertAlmostEqual(row[field], round(coordinate, 1))

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS"),
                         "Set DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 with local audited checkpoints")
    def test_segmentation_result_renders_through_ui(self):
        sample = Path(os.environ["DENTAL_XRAY_RADIOGRAPH"])
        app = AppTest.from_file(str(self.app_file), default_timeout=90).run()
        app.selectbox[0].set_value("Segmentation").run()
        app.selectbox[1].set_value("U-Net ResNet18 · ready").run()
        app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.image), 3)  # Original, mask, and aligned overlay.
        self.assertFalse(app.error)

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS"),
                         "Set DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 with local audited checkpoints")
    def test_compatible_classification_comparison_runs_through_ui(self):
        sample = Path(os.environ["DENTAL_XRAY_HANOI_CROP"])
        app = AppTest.from_file(str(self.app_file), default_timeout=90).run()
        app.radio[0].set_value("Compare Models").run()
        app.multiselect[0].set_value(["MobileNetV2 · ready", "ResNet50 · ready"]).run()
        app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertFalse(app.error)
        self.assertTrue(any("PAI" in markdown.value for markdown in app.markdown))

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS"),
                         "Set DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 with local audited checkpoints")
    def test_e3_member_outputs_render_through_ui(self):
        sample = Path(os.environ["DENTAL_XRAY_HANOI_CROP"])
        app = AppTest.from_file(str(self.app_file), default_timeout=90).run()
        app.selectbox[2].set_value("E3 · ready").run()
        app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(metric.label == "Predicted class" for metric in app.metric))
        self.assertTrue(any("Soft-voting weights" in item.value for item in app.get("caption")))
        self.assertFalse(app.error)

    @unittest.skipUnless(os.environ.get("DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS"),
                         "Set DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 with local audited checkpoints")
    def test_r3_gate_weights_render_through_ui(self):
        sample = Path(os.environ["DENTAL_XRAY_HANOI_CROP"])
        app = AppTest.from_file(str(self.app_file), default_timeout=90).run()
        app.selectbox[2].set_value("R3 · ready").run()
        app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("gate weights" in item.value.lower() for item in app.get("caption")))
        self.assertFalse(app.error)


if __name__ == "__main__":
    unittest.main()
