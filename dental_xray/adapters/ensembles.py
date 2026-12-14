"""E2 and E3 probability voting over the three final Assignment 2 classifiers."""
import numpy as np

WEIGHTS = {
    "final_e2": {"MobileNetV2": 1/3, "ResNet50": 1/3, "EfficientNet-B0": 1/3},
    "final_e3": {"MobileNetV2": .15, "ResNet50": .45, "EfficientNet-B0": .40},
}


def vote(model_id, probabilities):
    weights = WEIGHTS[model_id]
    if set(probabilities) != set(weights):
        raise ValueError("Ensemble requires probabilities from all three final CNNs")
    result = sum(weights[name] * np.asarray(probabilities[name], dtype=np.float64)
                 for name in weights)
    if result.shape != (3,) or not np.isfinite(result).all() or not np.isclose(result.sum(), 1):
        raise ValueError("Invalid member probability vectors")
    return result, weights
