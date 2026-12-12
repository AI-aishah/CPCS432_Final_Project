# CPCS432 Final Project

Integrated dental radiograph classification, detection and segmentation with a proposed weighted soft voting ensemble. Educational and research prototype only; not a diagnostic system.

## Status
Starter scaffold; actual model adapters, checkpoint inference, ensemble experiments and application integration are pending.

## Workflow
Colab for GPU experiments; GitHub for code; authorized Google Drive storage for datasets, weights and experiment artifacts; Overleaf for the paper. Workstreams: `ensemble`, `unified-core`, `web-app`. Each member verifies her own model adapters before integration. Merge tested changes via pull requests.

## Getting started
```bash
python -m pip install -r requirements.txt
python -m pytest
streamlit run app/app.py
```
Dependencies are preliminary. Verify model-specific training-library versions before loading checkpoints. See docs/WORKFLOW.md and docs/INTERFACE.md. Never commit credentials, radiographs, patient information or model weights.
