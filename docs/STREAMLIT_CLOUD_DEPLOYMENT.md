# Streamlit Community Cloud

The Streamlit interface can be deployed from this repository, but inference requires trained checkpoints and preprocessing artifacts that are intentionally stored outside Git. Without those files, the app can show the model library but cannot run predictions.

## Deploy the interface

1. Push the repository to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io), create an app from the repository and select `streamlit_app.py` as the entry point.
3. Select Python 3.12 and deploy. Cloud installs the dependencies from the root `requirements.txt`.

## Enable inference

Set `DENTAL_XRAY_ARTIFACT_ROOT` to the checkpoint directory on the running server. Configuring a path does not transfer or mount files. The app does not currently download artifacts from Drive or object storage; a private artifact staging or mounting method must be configured separately.

Keep checkpoints, datasets, sample radiographs, and credentials outside Git. Use the hosting platform's secrets manager for credentials and private storage access. Do not use public storage links for restricted data.

The full registry may exceed the memory available to a hosted instance. Start with a small verified model subset and measure resource use on the deployed host before enabling more configurations. Local CPU inference does not establish cloud capacity or clinical suitability.
