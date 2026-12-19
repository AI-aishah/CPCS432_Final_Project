# CPCS432 Dental X-ray AI

A research inference backend and Streamlit demo for dental X-ray classification, object detection, and lesion segmentation. The application uses the trained model configurations in the registry and loads checkpoints on demand from external storage.

This project is a research demonstration, not a clinically validated diagnostic system. Model weights and source datasets are not included in this repository.

## Run locally

Use Python 3.12 and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Set `DENTAL_XRAY_ARTIFACT_ROOT` to the local directory containing the project checkpoints and preprocessing artifacts, preserving the relative paths listed in `dental_xray/models.json`:

```bash
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
streamlit run streamlit_app.py
```

The interface provides **Analyze**, **Compare Models**, and **Model Library**. Classification requires a compatible lesion or tooth crop. Detection and segmentation require a full radiograph. Models are loaded only when selected.

## Demo samples

Development sample images are kept outside Git because redistribution permission has not been confirmed. Authorized local copies can be placed in this structure and uploaded through the application:

```text
demo_samples/
├── DENTEX3/Classification/
│   ├── DENTEX3_Classification_001_Caries.png
│   └── DENTEX3_Classification_002_Impacted.png
├── DENTEX4/Classification/
│   ├── DENTEX4_Classification_001_Impacted.png
│   └── DENTEX4_Classification_002_PeriapicalLesion.png
├── HANOI/Classification/
│   ├── HANOI_Classification_001_PAI3.png
│   ├── HANOI_Classification_002_PAI4.png
│   └── HANOI_Classification_003_PAI5.png
├── HANOI/Detection/
│   ├── HANOI_Detection_001_PAI3.png
│   ├── HANOI_Detection_002_PAI4.png
│   └── HANOI_Detection_003_PAI4_PAI5.png
└── LESIONS/Segmentation/
    ├── LESIONS_Segmentation_001_PeriapicalLesion.png
    └── LESIONS_Segmentation_002_PeriapicalLesion.png
```

The local collection contains 12 images: two DENTEX3 crops, two DENTEX4 crops, three HANOI lesion crops, three HANOI radiographs, and two LESIONS radiographs. Use development samples only; do not use held-out data for demonstrations. Ground-truth quality cards are shown only when matching reference annotations are configured locally.

## Python interface

```python
from PIL import Image
from dental_xray import InferenceService

service = InferenceService()
models = service.list_models(task="classification")
result = service.analyze(
    Image.open("tooth_crop.png"),
    model_id="a2_mobilenetv2",
    input_kind="lesion_crop",
)
```

See [API usage](docs/API.md), [artifact setup](docs/ARTIFACTS.md), and [Streamlit configuration](docs/STREAMLIT_APP.md). For deployment constraints, see [Community Cloud notes](docs/STREAMLIT_CLOUD_DEPLOYMENT.md).
