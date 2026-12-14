# CPCS432 Unified Python Program

The backend is under active development. `dental_xray.models.json` lists the intended model configurations. Model weights and datasets stay in external storage.

## Current verified slice

CPU inference is verified for the three final Assignment 2 classifiers and E2/E3 using the locally audited development crop. See `IMPLEMENTATION_STATUS.md` for commands, parity values, timing conditions, and configurations that still need work.

## Artifact setup

Place the audited artifacts in a directory matching the Drive-relative paths recorded in the registry. Set `DENTAL_XRAY_ARTIFACT_ROOT` to that directory. Do not add checkpoints or datasets to this repository.

The future application should construct one `InferenceService` and call `predict_classification(model_id, image, input_kind)`. `input_kind` must be the registered `lesion_crop`, `tooth_crop`, or `radiograph`. `analyze` is a convenience function for selected classification models. Other task adapters and a unified all-task entry point are still in progress.

This software is a research prototype and is not clinically validated.
