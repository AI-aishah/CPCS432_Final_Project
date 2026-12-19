
# CPCS432 Dental X-ray AI

**Integrated Dental Radiograph Analysis Using CNN Ensembles and Adaptive Ordinal Feature Fusion**

A computer vision research project developed for CPCS432 at King Abdulaziz University. The project evaluates dental radiograph classification, object detection, and lesion segmentation using classical machine learning, convolutional neural networks (CNNs), pretrained deep learning models, ensemble learning, and adaptive feature fusion.

The project integrates **37 model configurations** into a unified Python inference program and an interactive Streamlit web application.

**Live Web Application:** https://cpcs432-dental-xray.streamlit.app/

**Model Artifacts:** [GitHub Release](https://github.com/AI-aishah/CPCS432_Final_Project/releases/tag/v1.0.0-models)

> **Disclaimer:** This application is intended for research and educational purposes only. It has not been clinically validated and must not be used for medical diagnosis.

## Model Overview

| Category | Models | Configurations |
|---|---|---:|
| Classical machine learning | LBP, ORB, HOG, and Gabor with ANN, SVM, and KNN | 18 |
| CNN classification | CNNs with and without dropout across three classification datasets | 6 |
| Pretrained classification | MobileNetV2, ResNet50, EfficientNetB0 | 3 |
| Ensemble learning | E2 equal voting, E3 weighted voting | 2 |
| Adaptive feature fusion | R3 adaptive ordinal feature fusion | 1 |
| Object detection | YOLOv8n, RetinaNet, SSDLite320, FCOS | 4 |
| Semantic segmentation | U-Net ResNet18, FCN-ResNet50, DeepLabV3 | 3 |
| **Total** | | **37** |

### Classification Datasets

- **HANOI:** Three-class periapical lesion severity classification (PAI 3, PAI 4, and PAI 5).
- **DENTEX-4:** Multi-label classification of Caries, Deep Caries, Periapical Lesion, and Impacted Tooth.
- **DENTEX-3:** Multi-label classification using merged Caries, Impacted Tooth, and Periapical Lesion labels.

Object detection uses full HANOI panoramic radiographs to localize lesions and predict PAI grades. Segmentation uses panoramic radiographs to generate binary periapical lesion masks.

## Main Research Contribution

The project investigates CNN ensemble learning and adaptive ordinal feature fusion for periapical lesion severity classification.

- **E2:** Equal-weight soft voting across three pretrained CNNs.
- **E3:** Weighted soft voting using development-selected weights.
- **R3:** Adaptive fusion of frozen CNN embeddings and Local Binary Pattern (LBP) features using a learned gating mechanism and an ordinal prediction head.

On the internal HANOI held-out evaluation set, E3 achieved the highest macro-F1 of **77.58%**, while R3 achieved **74.76%**. The proposed R3 model did not outperform the voting ensembles.

## Web Application

The Streamlit application provides three main sections:

### Analyze

Upload a dental image, select a compatible model, and generate predictions.

Supported outputs include:

- Classification labels and probability scores.
- Object detection bounding boxes, PAI grades, and confidence scores.
- Segmentation masks and image overlays.
- Ground-truth evaluation metrics when matching reference annotations are available.

### Compare Models

Compare compatible models using the same input image, including their predictions and available output scores.

### Model Library

Explore the available model configurations, supported tasks, and input requirements.

**Input requirements:**
- Classification models require compatible lesion or tooth crops.
- Detection and segmentation models require full panoramic radiographs.

## Run Locally

### 1. Install Dependencies

Python 3.12 is recommended.

```bash
git clone https://github.com/AI-aishah/CPCS432_Final_Project.git
cd CPCS432_Final_Project

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment using:

```powershell
.venv\Scripts\activate
```

### 2. Model Artifacts

The trained checkpoints and supporting preprocessing artifacts are distributed separately through GitHub Releases rather than being committed directly to the source repository.

The Streamlit application automatically retrieves and verifies the model artifact archive when the required files are not available locally.

Alternatively, you can configure an existing artifact directory:

```bash
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
```

On Windows PowerShell:

```powershell
$env:DENTAL_XRAY_ARTIFACT_ROOT="C:\path\to\project-artifacts"
```

The artifact directory must preserve the relative paths defined in `dental_xray/models.json`.

See [Artifact Setup](docs/ARTIFACTS.md) for further details.

### 3. Launch the Application

```bash
streamlit run streamlit_app.py
```

Open the local address displayed in the terminal.

Models are loaded on demand, and a limited model cache reduces repeated loading overhead.

## Demo Samples and Ground Truth

The project uses development samples to demonstrate classification, detection, and segmentation.

Demo image files are not included in the repository. Authorized copies can be organized as follows:

```text
demo_samples/
├── DENTEX3/
│   └── Classification/
├── DENTEX4/
│   └── Classification/
├── HANOI/
│   ├── Classification/
│   └── Detection/
└── LESIONS/
    └── Segmentation/
```

The prepared demonstration collection contains 12 images:

- 2 DENTEX-3 tooth crops.
- 2 DENTEX-4 tooth crops.
- 3 HANOI lesion crops.
- 3 HANOI panoramic radiographs.
- 2 lesion segmentation radiographs.

Reference annotations for selected development samples are provided under `samples/demo_sample_records`.

When an uploaded image matches a configured reference, the application can display task-specific evaluation results, including:

- Classification: Ground-truth labels and prediction correctness.
- Detection: Precision, recall, F1, and matched bounding-box IoU.
- Segmentation: Dice score and lesion IoU.

These metrics describe the selected sample and must not be interpreted as aggregate dataset performance.

## Unified Python Interface

The backend provides a common interface for accessing models independently of Streamlit.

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

The unified backend includes:

- A centralized model registry.
- Task-specific inference adapters.
- Input validation and preprocessing.
- On-demand checkpoint loading.
- Standardized prediction outputs.
- Model caching and artifact management.

## Deployment

The application is deployed on **Streamlit Community Cloud**:

https://cpcs432-dental-xray.streamlit.app/

Trained model artifacts are hosted through GitHub Releases and automatically downloaded and verified during application initialization when required.

Cloud deployment demonstrates the operational functionality of the integrated application. It does not establish clinical performance or equivalence across hardware and software environments.

## Documentation

- [API Usage](docs/API.md)
- [Artifact Setup](docs/ARTIFACTS.md)
- [Streamlit Application](docs/STREAMLIT_APP.md)
- [Streamlit Community Cloud Deployment](docs/STREAMLIT_CLOUD_DEPLOYMENT.md)

## Project Team

**King Abdulaziz University — CPCS432 Computer Vision**

- Aishah Abdullah Abunaja
- Jana MohammedZuhair Ageel
- Luluah Mohammed Alswill

**Course Instructor:** Dr. Arwa Basbrain

## Research Limitations

Model performance is affected by dataset size, class imbalance, annotation quality, and variations in radiographic appearance. Some historical experimental partitions overlap, and patient-level independence could not be fully verified.

The application is a research demonstration and has not undergone external clinical validation. Its predictions should not be used for patient diagnosis or treatment decisions.
