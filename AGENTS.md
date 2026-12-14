# Project instructions

## Goal and scope
Build the Unified Python Program for the CPCS432 dental X-ray project. This repository root is the software project. The similarly named `02_Unified_Program/` directory is a Google Drive deliverables destination only and must not be created here.

## Architecture
- Keep code organized by software component at repository root under `dental_xray/`.
- Centralize model metadata in `dental_xray/models.json`.
- Keep model loading lazy. Resolve checkpoint files from external storage via explicit configuration, not by checking model weights into Git.
- Separate classification, feature extraction, backbone loading, geometry and segmentation adapters.
- Provide a single documented backend entry point for the future application. Do not implement Streamlit or another web framework in this project.
- Export `InferenceService`, `list_models`, `get_model_info`, `analyze`, and `compare_models` as the stable backend interface.
- Load models lazily and cap the service cache at four models by default. Do not eagerly load all configurations.
- Compare outputs only when task, dataset, input type and ordered label definitions are compatible.
- Registry metadata and machine-readable verification outcomes live in `dental_xray/models.json` and `dental_xray/verification.json`; missing artifacts must remain visible as unavailable.

## Artifact and inference restrictions
- Reuse original model definitions, checkpoint contents, preprocessing, labels and decoding rules.
- Never retrain, rewrite, or replace source checkpoints. Never repeat held-out evaluation.
- Keep datasets and large experimental/model files in Drive or external storage.
- Resolve external files from `DENTAL_XRAY_ARTIFACT_ROOT`; never add `.venv`, `artifacts`, development samples or generated patient outputs to Git.
- Do not invent confidence probabilities for models that do not expose them.
- Clearly report unavailable or unverified configurations. Never label a placeholder as a working model.
- R3 uses the supplied final architecture, frozen development normalization and CPU inference contract. Do not add GLCM to R3.

## Verification and handoff
- Use development samples and saved smoke references for functional parity checks.
- Record actual commands, outputs, package/runtime versions, hardware and inference timings in `IMPLEMENTATION_STATUS.md` and the verification report.
- Use explicit PASS, FAIL, and NOT TESTED statuses. CPU and GPU verification must be reported separately.
- Do not claim completion until real checkpoint loading and inference have been verified.
- Export final deliverables to the existing Drive folder only after implementation and verification are complete.
