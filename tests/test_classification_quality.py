import unittest

from dental_xray.quality import classification_metrics


class ClassificationQualityTests(unittest.TestCase):
    def test_correct_and_incorrect_multiclass(self):
        self.assertTrue(classification_metrics(["PAI 3"], ["PAI 3"])["exact_match"])
        wrong = classification_metrics(["PAI 4"], ["PAI 3"])
        self.assertFalse(wrong["exact_match"])
        self.assertEqual(wrong["f1"], 0)

    def test_partial_multilabel_match_includes_extra_and_missed(self):
        quality = classification_metrics(["Caries", "Impacted"], ["Caries", "Periapical Lesion"])
        self.assertFalse(quality["exact_match"])
        self.assertEqual(quality["precision"], .5)
        self.assertEqual(quality["recall"], .5)
        self.assertEqual(quality["f1"], .5)
        self.assertEqual(quality["extra_labels"], ["Impacted"])
        self.assertEqual(quality["missed_labels"], ["Periapical Lesion"])

    def test_empty_prediction_misses_annotated_label(self):
        quality = classification_metrics([], ["Caries"])
        self.assertFalse(quality["exact_match"])
        self.assertIsNone(quality["precision"])
        self.assertEqual(quality["f1"], 0)
