# Streamlit Phase 1 Functional and Output Validation

**Assessment date:** 2026-12-15
**Repository:** repository root
**Samples:** local `demo_samples/` collection (excluded from Git)
**Scope:** read-only assessment; no application/backend code or model artifacts were changed. Segmentation annotation findings below were corrected in Phase 2; consult [Phase 2 segmentation investigation](STREAMLIT_PHASE2_SEGMENTATION.md) for the authoritative results.

## Executive result

- The local app URL returned HTTP 200. Playwright MCP and a local Playwright browser installation were unavailable, so no browser automation or screenshots were produced. Streamlit `AppTest` was used for UI checks instead.
- The existing Streamlit test file ran **11 tests, all passed**. One existing detector UI test uses a LESIONS segmentation image with a HANOI detector; this proves the UI path can render a detector result but is not counted as compatible detection validation.
- Real CPU inference succeeded on all nine demo images using registered checkpoints. Classification UI values matched the API on the representative HANOI, DENTEX-4, and DENTEX-3 samples. E2/E3 chart data and weights and R3 chart data and gates matched the API exactly in the Streamlit `AppTest` payloads.
- No sample-specific original prediction reference or original notebook/source implementation was found in the local artifacts. The repo’s previous verification report records final CNN/R3 parity for a matched development crop, but does not identify it as one of these demo samples and the reference file is not staged locally. Thus current-sample reproduction of original experiment outputs is **NOT TESTED**.
- Segmentation masks have correct native dimensions, binary encoding, and image alignment. Localization against the available `valid` annotations is poor for these two samples; see matrix below.
- A compatible HANOI development radiograph for detection was unavailable. Detection localization and model-output fidelity are **NOT TESTED**.

## Validation matrix

| Dataset / sample | Model ID(s) | Ground truth | Inference succeeded | Original output reproduced | Streamlit matches backend | Prediction vs ground truth | Status / notes |
|---|---|---|---|---|---|---|---|
| HANOI `00021__ann-00002__obj-001__pai_3__m40__bbox-1694-848-1735-890` / `HANOI_Classification_001_PAI3.png` | `a1_hanoi_cnn_plain`, `a2_mobilenetv2`, `final_e2`, `final_e3`, `final_r3` | PAI 3 | PASS | NOT TESTED for this sample; no matched reference file | PASS for A1 CNN, E2, E3, R3; the E3 model-probability display rounds 0.967849 to 96.8% | All listed predictions PAI 3 | PASS for inference/UI/label agreement; reference parity remains unverified on this sample. |
| HANOI `00341__ann-00051__obj-001__pai_4__m40__bbox-660-770-727-834` / `HANOI_Classification_002_PAI4.png` | `final_e3` | PAI 4 | PASS | NOT TESTED | NOT TESTED in UI | PAI 4 (0.525456) | PASS for inference and ground-truth match. |
| HANOI `00611__ann-00090__obj-001__pai_5__m40__bbox-718-412-810-502` / `HANOI_Classification_003_PAI5.png` | `final_e3` | PAI 5 | PASS | NOT TESTED | NOT TESTED in UI | PAI 5 (0.925932) | PASS for inference and ground-truth match. |
| DENTEX-4 `val_img1_q3_t7.png` / `DENTEX4_Classification_001.png` | `a1_dentex4_cnn_plain` | Impacted | PASS | NOT TESTED | PASS; displayed label matches API | Impacted; score 0.798843 | PASS for label match. Its per-label scores are independent and need not sum to one (sum 1.129643). |
| DENTEX-4 `val_img2_q2_t4.png` / `DENTEX4_Classification_002.png` | `a1_dentex4_cnn_plain` | Periapical Lesion | PASS | NOT TESTED | NOT TESTED in UI | **Caries** (score 0.691159); Periapical Lesion score 0.118337 | **FAIL vs ground truth** on this example. The output is consistent with the registered independent multilabel decoding; scores are not normalized as a multiclass distribution (sum 1.107099 on this sample). |
| DENTEX-3 `7_0_3.png` / `DENTEX3_Classification_001.png` | `a1_dentex3_hog_ann` | Caries=1; other labels=0 | PASS | NOT TESTED | PASS; displayed label matches API | Caries | PASS for label match. Independent per-label scores are displayed, not re-normalized. |
| DENTEX-3 `2_3_7.png` / `DENTEX3_Classification_002.png` | `a1_dentex3_hog_ann` | Impacted=1; other labels=0 | PASS | NOT TESTED | NOT TESTED in UI | Impacted | PASS for inference and ground-truth match. |
| LESIONS `284_jpg.rf.3edefe4b360fc714417019081d4045fa.jpg` / `LESIONS_Segmentation_001.png` | `a2_u_net_resnet18`, `a2_fcn_resnet50`, `a2_deeplabv3_mobilenetv3_large` | 2 annotations, including 1 crown and 1 lesion; **lesion-only** polygon mask has 245 pixels | PASS | PASS in Phase 2: original-style logits and binary masks exact for all three | AppTest renders original/mask/overlay; Phase 2 confirms pixel alignment | IoU/Dice: U-Net 0/0; FCN 0/0; DeepLab 0/0 (3 FP pixels) | Previous GT counted crowns as lesions. Corrected GT shows all three miss the small lesion on this sample. |
| LESIONS `896_jpg.rf.d537f955bb04cc963efb97cc8146d2cf.jpg` / `LESIONS_Segmentation_002.png` | `a2_u_net_resnet18`, `a2_fcn_resnet50`, `a2_deeplabv3_mobilenetv3_large` | 4 annotations, including 3 crowns and 1 lesion; **lesion-only** mask has 762 pixels | PASS | PASS in Phase 2: original-style logits and binary masks exact for all three | AppTest renders original/mask/overlay; Phase 2 confirms pixel alignment | IoU/Dice: U-Net 0.4419/0.6129; FCN 0/0; DeepLab 0.3822/0.5530 | Previous GT counted crowns as lesions; corrected lesion-only overlap is shown. Two-sample spot check, not an evaluation claim. |
| Detection | `a2_yolov8n`, `a2_retinanet`, `a2_ssdlite320`, `a2_fcos` | No compatible HANOI dev radiograph/annotation in the demo collection | NOT TESTED | NOT TESTED | NOT TESTED for compatible input | NOT TESTED | No detection sample was extracted or downloaded. An existing UI test invoked YOLOv8n with a LESIONS image, which is not a dataset-compatible HANOI detection example and is excluded from this status. |

## Ensemble and R3 numerical checks

For `HANOI_Classification_001_PAI3.png`, the three constituent probabilities were returned and E2/E3 were recomputed independently from those member vectors:

- E2 equal weights: MobileNetV2 = ResNet50 = EfficientNet-B0 = 1/3. Maximum absolute delta from the service output: **0.0**; output probabilities sum to 1.
- E3 weights: MobileNetV2 0.15, ResNet50 0.45, EfficientNet-B0 0.40. Maximum absolute delta: **0.0**; output probabilities sum to 1.
- Streamlit chart datasets for E2 and E3 matched the backend probability values and all three member probability vectors within `1e-12`. Displayed voting weights matched exactly.
- R3 returned PAI 3. Probabilities summed to `1.0000000168`; gate weights summed to `1.0000000108` (float32 rounding). The rendered Streamlit chart and displayed gate JSON matched the API values exactly.

These checks establish internal voting and UI/backend consistency. They do not independently establish that the current sample reproduces an original experiment output.

## Segmentation geometry and annotations

Both images are 1024 × 512. For all three segmenters and both samples, returned mask and overlay dimensions matched the source dimensions and the decoded mask was binary (`0`/`255`). Streamlit `AppTest` confirmed that the U-Net result page presents three image slots: original, predicted mask, and overlay. A browser-rendered pixel comparison could not be made without Playwright. The low IoUs above indicate that correct dimensions alone do not establish useful spatial localization on these examples.

## UI checks and limitations

Command used:

```bash
DENTAL_XRAY_ARTIFACT_ROOT=.venv/artifacts \
DENTAL_XRAY_RUN_STREAMLIT_CHECKPOINT_TESTS=1 \
DENTAL_XRAY_HANOI_CROP=/home/jana/CPCS432/demo_samples/HANOI/Classification/HANOI_Classification_001_PAI3.png \
DENTAL_XRAY_RADIOGRAPH=/home/jana/CPCS432/demo_samples/LESIONS/Segmentation/LESIONS_Segmentation_001.png \
./.venv/bin/python -m unittest discover -s tests -p 'test_streamlit_app.py' -v
```

Result: **11 tests passed** (including invalid upload, model library, task switching, real checkpoint classification/comparison, E3/R3 rendering, and segmentation rendering). The detector test passed as a UI invocation only, but its LESIONS input does not verify HANOI detection compatibility or localization. A separate unsupported-input UI check uploaded a panoramic radiograph to classification and received the clear error: “Classification requires a lesion/tooth crop; full panoramic radiographs are not accepted.”

Additional manual `AppTest` comparisons matched displayed labels for HANOI A1 CNN, DENTEX-4 CNN, and DENTEX-3 HOG/ANN on their tested samples. E2/E3/R3 probability chart payloads and E2/E3/R3 displayed weights/gates were compared numerically as above. The Streamlit endpoint returned HTTP 200.

Playwright MCP was not present in the available tools, and no Playwright package/browser binary was installed locally. No screenshots were captured. Streamlit `AppTest` represents app output payloads, not browser layout, viewport rendering, or download-linked image pixels. Thus side-by-side browser screenshots, exact mask/overlay pixel checks as rendered by the browser, and interactive browser model/image switching remain **NOT TESTED**.

## Prioritized follow-up

1. **High — segmentation quality:** U-Net and DeepLab detect some lesion pixels in sample 2, while all three miss the small lesion in sample 1 and FCN predicts no foreground in either. See Phase 2 source-parity evidence; no correction to model behavior was warranted.
2. **High — DENTEX-4 sample mismatch:** independently compare the saved DENTEX-4 CNN output and label mapping for `val_img2_q2_t4.png` against its source implementation/reference. Current output is Caries while the manifest label is Periapical Lesion.
3. **Medium — reference evidence:** stage or identify the sample-keyed original reference predictions (including R3 and original masks) and original inference source code, so parity can be checked on these exact examples.
4. **Medium — detector validation:** provide an already-mounted, permitted HANOI development radiograph with its annotation metadata; then test detector outputs and original-coordinate boxes. No archive was downloaded for this assessment.
5. **Medium — browser evidence:** enable Playwright MCP or provide a local browser automation installation, then repeat the flows and capture screenshots. No demo recording was made.

## Change control

No application, backend, registry, checkpoint, dataset, or test source was modified. This report is the only file added by this assessment. Existing unrelated working-tree edits were left untouched.
