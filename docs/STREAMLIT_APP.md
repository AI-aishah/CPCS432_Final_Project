# Streamlit research application

Install the app and backend dependencies, configure the external artifact root, and start the UI:

```bash
python -m pip install -r requirements.txt
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
streamlit run streamlit_app.py
```

The UI has three sections: **Analyze**, **Compare Models**, and **Model Library**. It reads model options and compatibility from the backend registry. Classification requires the registry’s lesion/tooth crop contract; detection and segmentation require full radiographs. The backend rejects panoramic-scale inputs to crop classifiers. The page executes no inference until the user presses a run button.

One cached `InferenceService` is reused across reruns and retains the backend’s lazy, four-model LRU policy. Compare requests use the backend `compare_models` helper, which itself keeps a process-level lazy service. Errors are summarized without stack traces. Results are session-scoped and only displayed while the selected model(s) and image still match the submitted request.

The app is a research demonstration and is not clinically validated.
