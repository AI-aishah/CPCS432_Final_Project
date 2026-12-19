"""Minimal Streamlit research UI over the verified dental_xray backend."""
from __future__ import annotations

import base64
import hashlib
import io
import os
from collections import defaultdict

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from dental_xray import InferenceService, compare_models, get_model_info


# Community Cloud stores configured values in st.secrets rather than exposing
# them as process environment variables. Allow the artifact root to be supplied
# there while preserving the usual environment-variable behavior elsewhere.
try:
    _cloud_artifact_root = st.secrets.get("DENTAL_XRAY_ARTIFACT_ROOT")
except Exception:  # No Streamlit secrets file/configured secrets.
    _cloud_artifact_root = None
if _cloud_artifact_root and not os.environ.get("DENTAL_XRAY_ARTIFACT_ROOT"):
    os.environ["DENTAL_XRAY_ARTIFACT_ROOT"] = str(_cloud_artifact_root)


st.set_page_config(page_title="Dental X-ray Research Demo", page_icon=None,
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
      .stApp { background: #fbfcfd; color: #202b33; }
      [data-testid="stHeader"] { background: rgba(251,252,253,.96); }
      [data-testid="stSidebar"] { background: #f4f7f8; border-right: 1px solid #e3eaed; }
      .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
      h1, h2, h3 { color: #173d49; letter-spacing: -0.02em; }
      [data-testid="stMetric"] { background: white; border: 1px solid #e2e9ec; padding: 1rem; border-radius: .55rem; }
      div.stButton > button[kind="primary"] { background: #126e82; border-color: #126e82; color: #ffffff; }
      div.stButton > button[kind="primary"]:hover { background: #0f5f70; border-color: #0f5f70; color: #ffffff; }
      [data-testid="stDataFrame"] { border: 1px solid #e2e9ec; border-radius: .45rem; }
      .app-note { color: #667780; font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(
    show_spinner="Preparing dental X-ray model artifacts..."
)
def get_service() -> InferenceService:
    """Cache one lazy backend service across Streamlit reruns."""
    from dental_xray.artifact_setup import ensure_artifacts

    ensure_artifacts()

    return InferenceService()


@st.cache_data(show_spinner=False)
def registry_snapshot() -> list[dict]:
    """Cache model metadata only; loading checkpoint weights remains lazy."""
    return get_service().list_models()


def _group_signature(model: dict) -> tuple:
    return (model["task"], model["dataset"], model["input_kind"], tuple(model["classes"]))


def _group_label(models: list[dict]) -> str:
    model = models[0]
    labels = {
        ("hanoi", "lesion_crop"): "HANOI · PAI grading · lesion crop",
        ("dentex4", "tooth_crop"): "DENTEX · four labels · tooth crop",
        ("dentex3", "tooth_crop"): "DENTEX · three labels · tooth crop",
        ("lesions", "radiograph"): "Lesion masks · full radiograph",
    }
    if model["task"] == "detection":
        return "PAI lesion detection · full radiograph"
    return labels.get((model["dataset"], model["input_kind"]),
                      f"{model['dataset']} · {model['input_kind']}")


def _groups(models: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for model in models:
        grouped[_group_signature(model)].append(model)
    return {_group_label(group): group for group in grouped.values()}


def _model_label(model: dict) -> str:
    local = "ready" if model.get("app_available", model.get("available")) else "artifacts not mounted"
    return f"{model['name']} · {local}"


def _annotate_runtime_availability(service: InferenceService, models: list[dict]) -> list[dict]:
    """Account for ensemble/R3 base checkpoints as well as each entry's files."""
    by_id = {model["id"]: model for model in models}
    memo: dict[str, bool] = {}

    def available(model_id: str, visiting: set[str] | None = None) -> bool:
        if model_id in memo:
            return memo[model_id]
        model = by_id.get(model_id)
        if model is None:
            return False
        visiting = set() if visiting is None else visiting
        if model_id in visiting:
            return False
        visiting.add(model_id)
        ok = bool(model.get("available")) and all(
            available(base_id, visiting) for base_id in model.get("base_models", [])
        )
        if model_id == "a2_resnet50":
            base_path = service.registry.artifact_root / "main/Aishah/Final_Evaluation/resnet50-11ad3fa6.pth"
            ok = ok and base_path.is_file()
        visiting.remove(model_id)
        memo[model_id] = ok
        return ok

    for model in models:
        model["app_available"] = available(model["id"])
    return models


def _output_type(model: dict) -> str:
    return {
        "classification": "class labels and model scores",
        "detection": "PAI boxes, labels, confidence",
        "segmentation": "binary mask and overlay",
    }[model["task"]]


def _decode_upload(uploaded_file) -> tuple[Image.Image, bytes]:
    raw = uploaded_file.getvalue()
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        return image.copy(), raw
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise ValueError("This file is not a readable image. Choose a PNG, JPEG, or TIFF image.") from exc


def _image_key(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _show_probability_chart(values: dict, title: str) -> None:
    frame = pd.DataFrame({"Class": list(values), "Score": [float(v) for v in values.values()]})
    st.caption(title)
    st.bar_chart(frame, x="Class", y="Score", horizontal=True, height=max(150, 42 * len(frame)))


def _show_classification_quality(result: dict, model: dict, image: Image.Image) -> None:
    from dental_xray.quality import get_classification_quality

    try:
        quality = get_classification_quality(image, result, model)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Ground-truth reference could not be read: {exc}")
        return
    if quality is None:
        st.caption("Classification quality requires a matching ground-truth label for this crop.")
        return
    st.caption(f"Quality against ground truth · {quality['split']} split")
    st.markdown("**Ground-truth labels:** " + (", ".join(quality["ground_truth_labels"]) or "None"))
    st.metric("Ground-truth match", "Correct" if quality["exact_match"] else "Incorrect")
    if quality["multilabel"]:
        st.caption("Correct requires the complete predicted label set to match the annotation.")
        st.markdown(f"**Label F1 on this crop:** {quality['f1']:.1%}")
        if quality["missed_labels"]:
            st.write("Missed labels: " + ", ".join(quality["missed_labels"]))
        if quality["extra_labels"]:
            st.write("Extra labels: " + ", ".join(quality["extra_labels"]))
    st.caption("This measures the current development crop. Dataset accuracy requires results across multiple labelled crops.")


def _show_classification(result: dict, model: dict, image: Image.Image) -> None:
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        st.image(image, caption="Uploaded crop", width="stretch")
    with right:
        st.markdown(f"**{model['name']}** · `{model['dataset']}` · {model['input_kind'].replace('_', ' ')}")
        labels = result.get("labels")
        label = result.get("label")
        if labels is not None:
            st.markdown("**Predicted labels**")
            if labels:
                st.write(", ".join(labels))
            else:
                st.write("No labels crossed the model’s configured threshold.")
        elif label is not None:
            st.metric("Predicted class", label)
            probabilities = result.get("probabilities")
            if probabilities and label in probabilities:
                st.metric("Model probability for prediction", f"{100 * float(probabilities[label]):.1f}%")

        _show_classification_quality(result, model, image)
        if result.get("probabilities"):
            _show_probability_chart(result["probabilities"], "Class probability outputs")
        elif result.get("decision_scores"):
            st.caption("Native decision scores (not calibrated probabilities or confidence).")
            _show_probability_chart(result["decision_scores"], "Decision scores")
        if result.get("weights"):
            st.caption("Soft-voting weights")
            st.json(result["weights"])
        if result.get("member_probabilities"):
            with st.expander("Individual CNN probabilities", expanded=False):
                for member, probabilities in result["member_probabilities"].items():
                    _show_probability_chart(probabilities, member)
        gates = result.get("gate_weights")
        if gates:
            st.caption("R3 fusion gate weights (model-internal values, not clinical explanations).")
            st.json(gates)
        st.caption(f"Inference time: {float(result['inference_ms']):.1f} ms")


def _show_detection_quality(result: dict, image: Image.Image, compact: bool = False) -> None:
    from dental_xray.quality import get_detection_quality

    try:
        quality = get_detection_quality(image, result["detections"])
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Ground-truth reference could not be read: {exc}")
        return
    if quality is None:
        st.caption("Precision, recall, F1 and box IoU require ground-truth annotations for this image.")
        return
    st.caption(f"Quality on this image · {quality['source_image']} · {quality['split']} split")
    scores = [("Precision", quality["precision"]), ("Recall", quality["recall"]),
              ("F1 score", quality["f1"]), ("Mean matched box IoU", quality["mean_matched_iou"])]
    if compact:
        for label, value in scores:
            st.markdown(f"**{label}:** {value:.1%}" if value is not None else f"**{label}:** N/A")
    else:
        for col, (label, value) in zip(st.columns(4), scores):
            col.metric(label, f"{value:.1%}" if value is not None else "N/A")
    st.caption(f"Annotated lesions: {quality['ground_truth_count']} · Matched: {quality['matched']} · "
               f"Missed: {quality['missed']} · False positives: {quality['false_positives']}")
    with st.expander("How quality is measured"):
        st.write("Predictions are matched once to an annotated box with the same PAI class "
                 "and box IoU ≥ 0.50, in descending confidence order. Precision measures the "
                 "fraction of predictions matched; recall measures the fraction of annotated "
                 "lesions matched. F1 combines precision and recall. Mean IoU covers matched boxes.")
        st.caption("These values describe this development example. N/A indicates an undefined "
                   "value, such as precision with no predictions or IoU with no matches.")


def _show_detection(result: dict, model: dict, image: Image.Image) -> None:
    detections = result.get("detections", [])
    st.markdown(f"**{model['name']}** · PAI grades · original-image coordinates")
    a, b = st.columns(2, gap="large")
    with a:
        st.image(image, caption="Original radiograph", width="stretch")
    with b:
        overlay = Image.open(io.BytesIO(base64.b64decode(result["annotated_png"])))
        st.image(overlay, caption="Detections", width="stretch")
    st.metric("Detections", len(detections))
    st.caption(f"Showing confidence ≥ {result.get('confidence_threshold', 0.25):.2f}")
    _show_detection_quality(result, image)
    if detections:
        rows = [{"PAI grade": item["class"], "Confidence": float(item["confidence"]),
                 "x1": round(item["box_xyxy"][0], 1), "y1": round(item["box_xyxy"][1], 1),
                 "x2": round(item["box_xyxy"][2], 1), "y2": round(item["box_xyxy"][3], 1)}
                for item in detections]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.info("No detections were returned for this image.")
    st.caption(f"Coordinates are in original image pixels · inference {float(result['inference_ms']):.1f} ms")


def _show_segmentation_metrics(result: dict, image: Image.Image, compact: bool = False) -> None:
    from dental_xray.quality import get_segmentation_quality

    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png"])))
    try:
        quality = get_segmentation_quality(image, mask)
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Ground-truth reference could not be read: {exc}")
        return
    if quality is None:
        st.caption("Dice and IoU require a matching ground-truth lesion mask for this image.")
        return
    st.caption(f"Quality against ground truth · {quality['source_image']} · {quality['split']} split")
    if compact:
        st.markdown(f"**Dice score:** {quality['dice']:.1%}  \n**Lesion IoU:** {quality['iou']:.1%}")
    else:
        dice, iou = st.columns(2)
        dice.metric("Dice score", f"{quality['dice']:.1%}")
        iou.metric("Lesion IoU", f"{quality['iou']:.1%}")
    with st.expander("How segmentation quality is measured"):
        st.write("Dice and IoU measure overlap between the predicted lesion mask and the "
                 "annotated lesion mask. Higher values mean better overlap on this image. "
                 "Crown annotations are excluded from the lesion ground truth.")
        st.caption("Both masks use the original image dimensions. An empty prediction with "
                   "an annotated lesion scores 0%. Two empty masks score 100% by convention.")


def _show_segmentation(result: dict, model: dict, image: Image.Image) -> None:
    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png"])))
    overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay_png"])))
    st.markdown(f"**{model['name']}** · binary lesion mask · original dimensions {result['size'][0]}×{result['size'][1]}")
    cols = st.columns(3, gap="medium")
    for col, view, caption in zip(cols, (image, mask, overlay),
                                  ("Original radiograph", "Predicted mask", "Mask overlay"), strict=True):
        with col:
            st.image(view, caption=caption, width="stretch")
    _show_segmentation_metrics(result, image)
    st.caption(f"Inference time: {float(result['inference_ms']):.1f} ms")


def _show_result(result: dict, model: dict, image: Image.Image) -> None:
    if result["task"] == "classification":
        _show_classification(result, model, image)
    elif result["task"] == "detection":
        _show_detection(result, model, image)
    else:
        _show_segmentation(result, model, image)


def _show_comparison_item(result: dict, model: dict, image: Image.Image) -> None:
    with st.container(border=True):
        st.markdown(f"#### {model['name']}")
        if result["task"] == "classification":
            label = result.get("label")
            labels = result.get("labels")
            if label:
                st.markdown(f"**Prediction:** {label}")
            if labels is not None:
                st.markdown("**Predicted labels:** " + (", ".join(labels) if labels else "None"))
            _show_classification_quality(result, model, image)
            if result.get("probabilities"):
                _show_probability_chart(result["probabilities"], "Class probabilities")
            elif result.get("decision_scores"):
                st.caption("Native decision scores; not probabilities or confidence.")
                _show_probability_chart(result["decision_scores"], "Decision scores")
            if result.get("weights"):
                st.caption("Soft-voting weights")
                st.json(result["weights"])
            if result.get("member_probabilities"):
                with st.expander("Individual CNN probabilities", expanded=False):
                    for member, probabilities in result["member_probabilities"].items():
                        _show_probability_chart(probabilities, member)
            if result.get("gate_weights"):
                st.caption("R3 gate weights (not clinical explanations)")
                st.json(result["gate_weights"])
            st.caption(f"Inference: {float(result['inference_ms']):.1f} ms")
        elif result["task"] == "detection":
            annotated = Image.open(io.BytesIO(base64.b64decode(result["annotated_png"])))
            st.image(annotated, caption=f"{len(result['detections'])} detections", width="stretch")
            st.caption(f"Showing confidence ≥ {result.get('confidence_threshold', 0.25):.2f}")
            _show_detection_quality(result, image, compact=True)
            st.caption(f"Inference: {float(result['inference_ms']):.1f} ms")
        else:
            overlay = Image.open(io.BytesIO(base64.b64decode(result["overlay_png"])))
            st.image(overlay, caption="Mask overlay", width="stretch")
            _show_segmentation_metrics(result, image, compact=True)
            st.caption(f"Inference: {float(result['inference_ms']):.1f} ms")


def _friendly_error(exc: Exception) -> str:
    import traceback
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    if isinstance(exc, FileNotFoundError):
        return "The selected model’s checkpoint or supporting artifact is missing. Set DENTAL_XRAY_ARTIFACT_ROOT and check the artifact setup guide."
    if isinstance(exc, (ValueError, TypeError)):
        return str(exc)
    return f"Inference could not be completed ({type(exc).__name__}). Check the model dependencies and artifact setup."


def _task_input_note(task: str, model: dict | None = None) -> str:
    if task == "classification":
        if model is None:
            return "Classification models require a lesion or tooth crop. Panoramic radiographs are not accepted as crop inputs."
        return f"Upload a compatible **{model['input_kind'].replace('_', ' ')}**. Full panoramic images are rejected by the backend."
    return "Upload a full panoramic radiograph."


def render_analyze(service: InferenceService, all_models: list[dict]) -> None:
    st.header("Analyze")
    st.write("Run one registered model on a compatible crop or full radiograph.")
    task_label = st.selectbox("Task", ["Classification", "Detection", "Segmentation"], key="analyze_task")
    task = task_label.lower()
    task_models = [m for m in all_models if m["task"] == task and m["verification_status"] == "PASS"]
    if task == "classification":
        groups = _groups(task_models)
        group_name = st.selectbox("Dataset and input type", list(groups), key="analyze_group")
        candidate_models = groups[group_name]
        st.info(_task_input_note(task, candidate_models[0]))
    else:
        candidate_models = task_models
        st.info(_task_input_note(task))
    model = st.selectbox("Model", candidate_models, format_func=_model_label,
                         key=f"analyze_model_{task}") if candidate_models else None
    uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg", "tif", "tiff"],
                                key=f"analyze_upload_{task}")
    if model and not model.get("app_available", model.get("available")):
        st.warning("Checkpoint files are not currently available at the configured artifact root. You can inspect the model, but inference is disabled.")
    run = st.button("Run analysis", type="primary", disabled=(model is None or uploaded is None or not model.get("app_available", model.get("available"))),
                    key="run_analysis")
    if uploaded:
        try:
            preview, raw = _decode_upload(uploaded)
        except ValueError as exc:
            st.error(str(exc))
            preview, raw = None, None
    else:
        preview, raw = None, None

    current_key = (task, model["id"] if model else None, _image_key(raw) if raw else None)
    if run and preview is not None and model is not None:
        try:
            with st.spinner(f"Running {model['name']}…"):
                output = service.analyze(preview, model["id"], input_kind=model["input_kind"])
            st.session_state["analysis_result"] = {"key": current_key, "result": output}
        except Exception as exc:
            st.session_state.pop("analysis_result", None)
            st.error(_friendly_error(exc))
    saved = st.session_state.get("analysis_result")
    if saved and saved["key"] == current_key and preview is not None and model is not None:
        st.divider()
        _show_result(saved["result"], model, preview)


def render_compare(service: InferenceService, all_models: list[dict]) -> None:
    st.header("Compare Models")
    st.write("Compare compatible configurations on the same image and label definition.")
    task_label = st.selectbox("Task to compare", ["Classification", "Detection", "Segmentation"], key="compare_task")
    task_models = [m for m in all_models
                   if m["task"] == task_label.lower() and m["verification_status"] == "PASS"]
    groups = _groups(task_models)
    if not groups:
        st.info("No models are registered for this task.")
        return
    group_name = st.selectbox("Compatible model group", list(groups), key="compare_group")
    candidate_models = groups[group_name]
    st.caption("Compatibility uses the backend’s task, dataset, input type, and ordered class mapping.")
    selected = st.multiselect("Models", candidate_models, format_func=_model_label,
                              key="compare_models_selected")
    if task_label == "Classification":
        st.info(_task_input_note("classification", candidate_models[0]))
    else:
        st.info(_task_input_note(task_label.lower()))
    uploaded = st.file_uploader("Image for all selected models", type=["png", "jpg", "jpeg", "tif", "tiff"],
                                key="compare_upload")
    unavailable = [m for m in selected if not m.get("app_available", m.get("available"))]
    if unavailable:
        st.warning("One or more selected checkpoints are not mounted. Inference is disabled until they are available.")
    if len(selected) < 2:
        st.info("Select at least two compatible models to compare.")
    run = st.button("Run comparison", type="primary",
                    disabled=(len(selected) < 2 or uploaded is None or bool(unavailable)),
                    key="run_comparison")
    if uploaded:
        try:
            preview, raw = _decode_upload(uploaded)
        except ValueError as exc:
            st.error(str(exc))
            preview, raw = None, None
    else:
        preview, raw = None, None
    current_key = (group_name, tuple(sorted(m["id"] for m in selected)), _image_key(raw) if raw else None)
    if run and preview is not None:
        input_kind = candidate_models[0]["input_kind"]
        try:
            with st.spinner("Running selected models…"):
                outputs = compare_models(preview, [m["id"] for m in selected],
                                         service=service, input_kind=input_kind)
            st.session_state["compare_result"] = {"key": current_key, "outputs": outputs}
        except Exception as exc:
            st.session_state.pop("compare_result", None)
            st.error(_friendly_error(exc))
    saved = st.session_state.get("compare_result")
    if saved and saved["key"] == current_key and preview is not None:
        st.divider()
        st.image(preview, caption="Input shared by the selected models", width="stretch")
        for offset in range(0, len(selected), 2):
            cols = st.columns(2, gap="medium")
            for col, model, output in zip(cols, selected[offset:offset + 2], outputs_for(saved["outputs"], selected, offset), strict=False):
                with col:
                    _show_comparison_item(output, model, preview)


def outputs_for(outputs: list[dict], models: list[dict], offset: int) -> list[dict]:
    by_id = {output["model_id"]: output for output in outputs}
    return [by_id[model["id"]] for model in models[offset:offset + 2]]


def render_library(all_models: list[dict]) -> None:
    st.header("Model Library")
    st.write("Search the registered model configurations and review their input and output contracts.")
    query = st.text_input("Search models", placeholder="Model, architecture, dataset, task, or input type")
    task_filter = st.selectbox("Task filter", ["All", "Classification", "Detection", "Segmentation"], key="library_task")
    filtered = [m for m in all_models
                if (task_filter == "All" or m["task"] == task_filter.lower())
                and query.casefold() in " ".join((m["name"], m["id"], m["dataset"], m["task"],
                                                   m["input_kind"], m["preprocessing"])).casefold()]
    rows = [{"Model": m["name"], "Task": m["task"].title(), "Architecture / method": m["name"],
             "Dataset": m["dataset"], "Input": m["input_kind"].replace("_", " "),
             "Output": _output_type(m), "Verified": m["verification_status"],
             "Artifacts available": "Yes" if m.get("app_available", m["available"]) else "No"}
            for m in filtered]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if not filtered:
        st.info("No model entries match this search.")
        return
    selected = st.selectbox("Model details", filtered, format_func=lambda m: m["name"], key="library_details")
    try:
        detail = get_model_info(selected["id"])
    except Exception:
        detail = selected
    with st.expander("Input, preprocessing, outputs, and dependencies", expanded=False):
        st.markdown(f"**Model ID:** `{detail['id']}`  \n**Dataset:** {detail['dataset']}  \n**Input:** {detail['input_kind']}")
        st.markdown(f"**Preprocessing:** {detail['preprocessing']}")
        st.markdown(f"**Classes:** {', '.join(detail['classes'])}")
        st.markdown(f"**Decoding:** {detail['decoding']}")
        st.markdown(f"**Dependencies:** {', '.join(detail['dependencies'])}")
        st.markdown(f"**Verification:** {detail['verification_status']} · **Artifacts locally available:** {selected.get('app_available', detail['available'])}")


def main() -> None:
    st.title("Dental X-ray Research Demo")
    st.markdown('<p class="app-note">Research inference interface · not for clinical diagnosis</p>', unsafe_allow_html=True)
    service = get_service()
    all_models = _annotate_runtime_availability(service, registry_snapshot())
    with st.sidebar:
        st.markdown("### Workspace")
        section = st.radio("Section", ["Analyze", "Compare Models", "Model Library"], label_visibility="collapsed")
        st.divider()
        st.caption("Models load only after an explicit inference request. Weights and datasets remain in external storage.")
    if section == "Analyze":
        render_analyze(service, all_models)
    elif section == "Compare Models":
        render_compare(service, all_models)
    else:
        render_library(all_models)
    st.divider()
    st.caption("Research demonstration only. Outputs are not clinically validated and should not be used for diagnosis.")


main()
