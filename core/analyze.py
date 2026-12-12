"""Starter registry; real adapters must be registered before inference."""
from time import perf_counter

_REGISTRY = {}

def register_model(model_id, task, predict):
    if model_id in _REGISTRY:
        raise ValueError("Duplicate model ID")
    if task not in ("classification", "detection", "segmentation"):
        raise ValueError("Unknown task")
    _REGISTRY[model_id] = (task, predict)

def analyze(image, *, task, model_ids):
    results = {}
    for model_id in model_ids:
        if model_id not in _REGISTRY:
            raise ValueError(f"Model not registered: {model_id}")
        registered_task, predict = _REGISTRY[model_id]
        if registered_task != task:
            raise ValueError(f"Incompatible task: {model_id}")
        start = perf_counter()
        result = predict(image)
        results[model_id] = {"output": result, "inference_seconds": perf_counter() - start}
    return {"task": task, "results": results}
