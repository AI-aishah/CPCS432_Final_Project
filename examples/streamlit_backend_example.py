"""Backend call pattern for a future Streamlit upload widget (no Streamlit dependency)."""
from io import BytesIO

from PIL import Image
from dental_xray import InferenceService


def available_model_options(service) -> list[dict]:
    """Rows suitable for a selectbox, filtered to locally available artifacts."""
    return [{"label": row["name"], "value": row["id"]}
            for row in service.list_models() if row["available"]]


def predict_uploaded_image(uploaded_file, selected_model: str, service=None) -> dict:
    """Pass a Streamlit UploadedFile and registry model id to the backend."""
    image = Image.open(BytesIO(uploaded_file.getvalue()))
    service = service or InferenceService()  # In an app, cache and reuse this service.
    metadata = service.registry.get(selected_model)
    input_kind = metadata["input_kind"] if metadata["task"] == "classification" else "radiograph"
    return service.analyze(image, selected_model, input_kind=input_kind)


def display_fields(result: dict) -> dict:
    """Choose the fields a UI can render without reimplementing inference."""
    if result["task"] == "classification":
        return {key: result[key] for key in ("label", "labels", "probabilities", "decision_scores", "inference_ms") if key in result}
    if result["task"] == "detection":
        return {"detections": result["detections"], "annotated_png": result["annotated_png"],
                "inference_ms": result["inference_ms"]}
    return {"mask_png": result["mask_png"], "overlay_png": result["overlay_png"],
            "size": result["size"], "inference_ms": result["inference_ms"]}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("model_id")
    args = parser.parse_args()
    service = InferenceService()
    model = service.registry.get(args.model_id)
    kind = model["input_kind"] if model["task"] == "classification" else "radiograph"
    result = service.analyze(Image.open(args.image), args.model_id, input_kind=kind)
    print(json.dumps(result, indent=2))
