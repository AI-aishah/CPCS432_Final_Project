# Streamlit Community Cloud deployment

## Status

The code and CPU dependency setup are prepared for Community Cloud, but the
application is **not cloud-ready for inference until private model artifacts
are provisioned to the app's runtime filesystem**. This repository intentionally
contains no checkpoints or datasets. Community Cloud secrets can store access
credentials, but this app does not currently download artifacts from Drive or
object storage. Do not paste a Drive link or credential into GitHub.

The app can still start with no weights and display the registered Model
Library; inference controls for models whose artifacts are missing stay
disabled.

## Deploy the code

1. Push this repository and branch to GitHub. Confirm that the repository
visibility is appropriate for the project.
2. In [Streamlit Community Cloud](https://share.streamlit.io), choose **Create
   app**, then choose the repository, branch, and `streamlit_app.py` entrypoint.
3. In **Advanced settings**, select **Python 3.12**, matching the verified
   project runtime. Community Cloud's Python selection is configured in its
   deployment dialog; do not rely on an unrecognized runtime file.
4. Deploy. Community Cloud installs from the root `requirements.txt`; that file
   now includes `requirements-app.txt` and pins the verified CPU PyTorch family.

Dependency resolution for the combined files was checked with `uv pip compile`
for Python 3.12. It resolved 52 packages, including `torch==2.6.0+cpu`,
`torchvision==0.21.0+cpu`, Streamlit, and pandas. This verifies dependency
resolution, not a full install or a remote Community Cloud build. Optional
Assignment 1 TensorFlow and YOLO packages are deliberately excluded from this
lightweight deployment profile.

## Artifact access and lightweight profile

`DENTAL_XRAY_ARTIFACT_ROOT` must name a directory on the running server that
contains the registry's relative artifact paths. The backend reads the
environment variable directly and checks each required path before loading.
The Streamlit entrypoint also accepts a top-level
`DENTAL_XRAY_ARTIFACT_ROOT` value in Community Cloud's **Secrets** settings and
copies that value into the environment before creating the cached service.
This configures a path only; setting a path in secrets does not transfer files
or mount Drive storage.

A practical initial inference profile is E3, R3, and SSDLite320. The audited
files needed by these models, including the additional ResNet50 ImageNet base
weight used by the adapter, total about **193.4 MB** in the local audit. Stage
only these model files and their exact directory structure in private external
storage. E3 and R3 share the three final CNN checkpoints. SSDLite320 uses the
full-radiograph input contract; E3 and R3 require a lesion crop. The app's model
registry will hide unavailable configurations automatically.

For Community Cloud, an external artifact delivery mechanism is still needed:
for example, a private object-storage bucket with narrowly scoped credentials
and a secure startup download/cache step, or another persistent/private mount
supported by the chosen host. This repository has no bucket, credentials, or
artifact downloader configured, so do not set the root to an empty or fabricated
path and assume inference is available. Keep credentials in the platform's
secrets manager if a downloader is later approved and implemented; never commit
them to Git.

The 37-model configuration is not recommended as the first Community Cloud
deployment. The full artifact directory in the local audit is approximately
1.7 GB, and several segmentation checkpoints alone are hundreds of MB. The
app/backend retain up to four loaded models, so memory use must be measured on
the actual Community Cloud instance before enabling broader model sets. CPU-only
inference is selected automatically when CUDA is unavailable. Community Cloud
resource limits vary; local CPU verification does not prove cloud capacity.

## Privacy and security checks

- No checkpoints, datasets, sample radiographs, `.env` files, or Streamlit
  secrets files are tracked in Git at this revision.
- `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, local artifacts,
  samples, and virtual environments.
- Before connecting storage, use private access credentials with read-only
  permission scoped to the selected artifacts. Avoid public Drive links for
  patient or restricted materials.
- Do not upload identifiable patient images into a public demo.

## Verification and remaining gates

- Verified locally with Python 3.12.13, CPU PyTorch 2.6.0, torchvision 0.21.0,
  and the existing 37-model CPU inference suite (see
  `VERIFICATION_REPORT.md`).
- Combined deployment dependency resolution: PASS for the Python 3.12 target.
- Clean Python 3.12.13 deployment-style environment install from both
  requirement files: PASS (52 packages; PyTorch CPU wheels selected).
- In that clean environment, real-checkpoint CPU inference: PASS for E3, R3,
  and SSDLite320 using the local artifact root. This verifies dependency and
  adapter compatibility, not cloud artifact access.
- UI smoke suite: PASS (5 passed, 6 real-checkpoint UI cases skipped because
  the default smoke run does not submit model artifacts through Streamlit).
- Combined E3/R3/SSDLite320 local process peak RSS: approximately 545 MiB in
  the earlier local environment, with 1024x512 detection input. A separate
  Community Cloud resource measurement remains required.
- Actual Community Cloud install/startup: NOT TESTED; requires repository access
  in a Streamlit account.
- Secure artifact transfer to Community Cloud: BLOCKED until private storage,
  credentials, and an artifact staging method are supplied/configured.
- Cloud CPU memory and latency: NOT TESTED; must be measured after staging the
  subset on the deployed instance.
