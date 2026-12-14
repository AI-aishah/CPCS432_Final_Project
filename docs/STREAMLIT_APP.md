# Streamlit research application

Install the app and backend dependencies, configure the external artifact root, and start the UI:

```bash
uv pip install -r requirements.txt -r requirements-app.txt
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
streamlit run streamlit_app.py
```

Install `requirements-a1.txt` for the Assignment 1 Keras models and `requirements-detection.txt` for YOLOv8n when those configurations are used. Other optional libraries stay lazy-loaded by their adapters.

The UI has three sections: **Analyze**, **Compare Models**, and **Model Library**. It reads model options and compatibility from the backend registry. Classification requires the registry’s lesion/tooth crop contract; detection and segmentation require full radiographs. The backend rejects panoramic-scale inputs to crop classifiers. The page executes no inference until the user presses a run button.

One cached `InferenceService` is reused across reruns and retains the backend’s lazy, four-model LRU policy. Compare requests use the backend `compare_models` helper, which itself keeps a process-level lazy service. Errors are summarized without stack traces. Results are session-scoped and only displayed while the selected model(s) and image still match the submitted request.

UI tests use `streamlit.testing.v1.AppTest`; the default UI smoke tests do not load checkpoints. Run:

```bash
python -m unittest discover -s tests -p 'test_streamlit_app.py' -v
```

With the audited local files mounted, set `DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1`, `DENTAL_XRAY_ARTIFACT_ROOT`, `DENTAL_XRAY_HANOI_CROP`, and `DENTAL_XRAY_RADIOGRAPH` before running the same command. This also submits real uploaded images through classification, compatible comparison, detection, and segmentation result rendering.

The app is a research demonstration and is not clinically validated.
