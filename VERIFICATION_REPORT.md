# Unified Program Verification Report

Updated 2026-12-14. This records integration smoke tests on saved checkpoints and development samples; it is not an experimental evaluation and does not include held-out test data.

## Summary

- Registry: 37 configurations.
- Real checkpoint loaded and inference executed: 37/37, CPU.
- Automated integration suite: all 37 configurations in the model loop plus R3 parity, E2/E3 voting consistency, compatible classification/detection/segmentation comparisons, crop-input guard, output schemas, dimensions, and coordinates. Final run: 9 tests, 8 passed, 1 optional legacy checkpoint test skipped; the all-model suite itself passed all 37 configurations.
- GPU: NOT TESTED. No GPU verification is claimed.
- Saved-reference checks: final CNN pooled features/probabilities and R3 probability/gate outputs passed. The audit did not provide stored E2/E3 final outputs; those were checked against direct weighted vector calculations.
- No clinical validation is claimed.

## Per-configuration verification matrix

| Model ID | Checkpoint located | Loaded | Real inference | Saved-reference check | CPU | GPU |
|---|---:|---:|---:|---|---:|---:|
| `a1_hanoi_lbp_ann` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_lbp_svm` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_lbp_knn` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_orb_ann` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_orb_svm` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_orb_knn` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_cnn_plain` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_hanoi_cnn_dropout` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_lbp_ann` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_lbp_svm` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_lbp_knn` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_orb_ann` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_orb_svm` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_orb_knn` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_cnn_plain` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex4_cnn_dropout` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_hog_ann` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_hog_svm` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_hog_knn` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_gabor_ann` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_gabor_svm` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_gabor_knn` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_cnn_plain` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a1_dentex3_cnn_dropout` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_mobilenetv2` | PASS | PASS | PASS | PASS: saved feature/probability parity | PASS | NOT TESTED |
| `a2_resnet50` | PASS | PASS | PASS | PASS: saved feature/probability parity | PASS | NOT TESTED |
| `a2_efficientnet_b0` | PASS | PASS | PASS | PASS: saved feature/probability parity | PASS | NOT TESTED |
| `a2_yolov8n` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_retinanet` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_ssdlite320` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_fcos` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_u_net_resnet18` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_fcn_resnet50` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `a2_deeplabv3_mobilenetv3_large` | PASS | PASS | PASS | Not available | PASS | NOT TESTED |
| `final_e2` | PASS | PASS | PASS | PASS: direct equal-soft-vote consistency; no saved ensemble output | PASS | NOT TESTED |
| `final_e3` | PASS | PASS | PASS | PASS: direct weighted-soft-vote consistency; no saved ensemble output | PASS | NOT TESTED |
| `final_r3` | PASS | PASS | PASS | PASS: probability/gate parity | PASS | NOT TESTED |

`verification.json` is the machine-readable status source consumed by the registry API. The local artifact root contained all required checkpoint and helper assets at test time. A1 Joblib files trigger scikit-learn version warnings in this environment (saved with 1.9.1; test environment 1.6.1); the stored fitted transforms and estimators were executed without changing their parameters. A1 HANOI SVM output uses original decision scores because probability estimation was not enabled.

## R3 parity

On the matched saved development reference crop, max absolute error was `1.17e-9` for PAI 3/4/5 probabilities and `4.92e-11` for Deep/LBP gate weights. The implementation uses the 4,608-D EfficientNet-B0/MobileNetV2/ResNet50 concatenation, 10-bin uniform LBP, saved frozen normalization and ordinal head. No GLCM branch is included.

## Reproduction

Run from the repository root after placing the audited artifacts and samples locally:

```bash
export DENTAL_XRAY_ARTIFACT_ROOT=/path/to/project-artifacts
export DENTAL_XRAY_HANOI_CROP=/path/to/representative-hanoi-crop.jpg
export DENTAL_XRAY_DENTEX_CROP=/path/to/representative-dentex-tooth-crop.png
export DENTAL_XRAY_RADIOGRAPH=/path/to/representative-development-radiograph.jpg
export DENTAL_XRAY_R3_REFERENCE=/path/to/saved-r3-development-reference.npz
export DENTAL_XRAY_RUN_ALL_MODEL_TESTS=1
PYTHONPATH=. python -m unittest discover -s tests -v
```

The completed run result, exact sample dimensions and package versions are recorded in `IMPLEMENTATION_STATUS.md`. Sample file names and patient-linked metadata are intentionally omitted from published test output.

## Timing method

Representative timings include a separate cold checkpoint-load measurement, cold first-request total, warm request total, and isolated preprocessing for the three pretrained CNNs, on CPU. Other adapters include their transforms within execution. They are single-sample operational observations, not general benchmarks. See `PERFORMANCE_REPORT.md`.
