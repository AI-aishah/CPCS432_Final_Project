# Phase 2A — Segmentation Investigation and Verification

**Demo follow-up (2026-12-19):** The original sample 001 in this historical report is now archived with the previous sample 002 and manifest under ignored `samples/demo_sample_records/historical_segmentation/`. The current demo sample 001 is a different validation radiograph (source 044) selected for visible masks from all three models. See `IMPLEMENTATION_STATUS.md` for its measured results. To reproduce the original two-image audit, pass `--samples-dir samples/demo_sample_records/historical_segmentation`.

**Date:** 2026-12-15
**Scope:** two existing LESIONS `valid` development examples; three original segmenters; no training, threshold tuning, checkpoint edits, held-out evaluation, or app/backend behavior changes.

## Finding

The low initial IoUs were caused by an **incorrect ground-truth construction in the Phase 1 spot check**: the calculation included both COCO categories, crowns and peri-apical lesions, as foreground. The trained models predict the lesion class only. Reconstructing the source pipeline's binary target with category ID 2 resolves the false discrepancy. This did not change any model output. The corrected results still show misses on sample 1 and a zero mask from FCN on sample 2; those are genuine predictions from the saved checkpoints on these examples, not a confirmed software defect.

No model or Streamlit implementation correction was justified. Phase 1's segmentation rows have been corrected and now point to this report. A regression-tested audit script records the correct lesion-only mask semantics.

## Provenance, pairing, and mask reconstruction

The two samples are from the original cleaned LESIONS V2 `valid` split and match both the source COCO JSON and the shared segmentation manifest:

| Demo image | COCO image ID / source name | COCO file name | Annotations (crown, lesion) | Crown foreground pixels excluded | Verified lesion GT pixels |
|---|---:|---|---:|---:|---:|
| `LESIONS_Segmentation_001.png` | 0 / `284.jpg` | `284_jpg.rf.3edefe4b360fc714417019081d4045fa.jpg` | IDs 1, 2 (1, 1) | 10,534 | 245 |
| `LESIONS_Segmentation_002.png` | 1 / `896.jpg` | `896_jpg.rf.d537f955bb04cc963efb97cc8146d2cf.jpg` | IDs 3–6 (3, 1) | 6,881 | 762 |

The COCO archive SHA-256 is `0e49d17501d9829a8236e203c1d75b7cfb59885edbffcf2bcb106b82ee8fced4`. The separately saved development-mask archive SHA-256 is `c054cb46cb2445399655354aa4e6b91e2b2f240ddce562ab6544750ba1837a2c`. Sample source-file SHA-256 values are respectively `3ff7c50ee6067750a1c938629a925fdc43a4a16bb27177a02cb56c7ce02f03da` and `dfa88187e2037aa7cc9074dcef499912effab56ee1a303857f9e0d89254a74de`.

Both decoded source images and demo images are pixel-identical, RGB, 1024×512 (width×height), with no EXIF orientation. No scaling, padding, crop, or spatial transform was applied to create the demo images. Their source IDs, filenames, split, annotation IDs, category names, dimensions, and hashes were cross-checked. Ground-truth masks were rebuilt exactly using the original notebook operation: zero-initialized `(height,width)` uint8 array, category ID 2 only, then `cv2.fillPoly` with rounded polygon coordinates (`np.rint(...).astype(np.int32)`). The saved binary masks match these reconstructed pixels exactly. Their PNG byte encoding is checked against the saved-mask manifest; pixel comparisons avoid mistaking equivalent PNG re-encoding for mask-content changes.

## Original inference audit and parity

The original notebooks were inspected from the project Drive artifacts:

- [Aishah — U-Net ResNet18 notebook](https://drive.google.com/open?id=1IqtaHCxvbmZ9oA7W1BdvP9oDlYNb6BqW)
- [Jana — FCN ResNet50 notebook](https://drive.google.com/open?id=1opht6w2qaeZNxU0lRbNFIrgMdHS6NDPG)
- [Luluah — DeepLabV3 MobileNetV3 Large notebook](https://drive.google.com/open?id=1KfA2olMrhk446uYpGKEcZFuy8BXASVG0)

All three original pipelines use full RGB images at 1024×512 with ImageNet mean/std normalization and no resize or padding. They set evaluation mode, produce a single foreground logit channel, apply sigmoid followed by a 0.5 threshold, and decode category 2 as lesion foreground. U-Net is the original custom ResNet18 encoder/decoder with a one-channel head. FCN replaces the ResNet50 classifier with one output channel and disables its auxiliary head. DeepLabV3 uses MobileNetV3-Large with one output channel and no auxiliary head. Inference does not resize the model mask after prediction.

For each of the six sample/model pairs, this audit independently instantiated the notebook architecture, loaded the same original checkpoint on CPU, and compared raw logits to the unified backend model output. Each exact saved checkpoint hash was verified. **Maximum absolute logit delta was 0.0 for all six pairs; binary masks matched pixel-for-pixel.** Both paths therefore agree on model definition, checkpoint, normalization, eval mode, logit extraction, sigmoid threshold, and mask dimensions.

| Model ID | Checkpoint SHA-256 | Sample 1 parity | Sample 2 parity |
|---|---|---|---|
| `a2_u_net_resnet18` | `883eff4cbdabcc8e47641906bb83300911e2026d1bc40d91354bcfdc5f11f45d` | PASS, logits delta 0.0 | PASS, logits delta 0.0 |
| `a2_fcn_resnet50` | `bb3b0594e9944008105fc6d2e6d46ba5214ffdf260d07eda7b89f453e28ed1ee` | PASS, logits delta 0.0 | PASS, logits delta 0.0 |
| `a2_deeplabv3_mobilenetv3_large` | `8bd5cca4e71a310c877043961497e7a2f529dfdecbcd089de64fca199a2a87e6` | PASS, logits delta 0.0 | PASS, logits delta 0.0 |

Backend output masks and overlays both remain 1024×512. Overlays preserve every source pixel outside the decoded binary mask, confirming spatial alignment and expected compositing. Streamlit's existing `AppTest` segmentation rendering test passed; no browser pixel capture was available in this environment, so this confirms app integration and backend overlay data, not a screenshot-level browser comparison.

## Corrected metrics and before/after

The Phase 1 estimate used all-category masks (10,565 foreground pixels on sample 1, 7,616 on sample 2). The verified source target is lesion category only (245 and 762 pixels respectively). Model outputs are unchanged. Corrected counts below use `TP`, `FP`, and `FN` against lesion-only masks.

| Sample | Model | Old all-category IoU | GT pixels before → after | Predicted pixels | TP / FP / FN | Correct IoU | Correct Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| 001 | U-Net ResNet18 | 0.0000 | 10,565 → 245 | 0 | 0 / 0 / 245 | 0.0000 | 0.0000 |
| 001 | FCN ResNet50 | 0.0000 | 10,565 → 245 | 0 | 0 / 0 / 245 | 0.0000 | 0.0000 |
| 001 | DeepLabV3 MobileNetV3-Large | 0.0000 | 10,565 → 245 | 3 | 0 / 3 / 245 | 0.0000 | 0.0000 |
| 002 | U-Net ResNet18 | 0.0511 | 7,616 → 762 | 553 | 403 / 150 / 359 | 0.4419 | 0.6129 |
| 002 | FCN ResNet50 | 0.0000 | 7,616 → 762 | 0 | 0 / 0 / 762 | 0.0000 | 0.0000 |
| 002 | DeepLabV3 MobileNetV3-Large | 0.0509 | 7,616 → 762 | 710 | 407 / 303 / 355 | 0.3822 | 0.5530 |

The gains in sample 2's IoU come from correcting the reference label mask, not changing predictions. Sample 1 remains missed by all models at their original 0.5 threshold. This is a descriptive check on two development images only, not a model-quality estimate.

## Root cause assessment

| Candidate cause | Result |
|---|---|
| Image/annotation mismatch | Ruled out: source IDs, names, split, image hashes, COCO IDs and annotation IDs match. |
| Incorrect GT mask class | **Confirmed prior-report error:** crowns (category 1) were included; original target is lesion category 2 only. |
| Width/height reversal or orientation | Ruled out: source/model/mask are consistently 1024×512; RGB source pixels match, EXIF orientation absent. |
| Preprocessing, checkpoint, model mode or output decode | Ruled out for these cases by exact original-style logit parity and matching binary masks. |
| Mask resizing/interpolation or overlay shift | Ruled out: model output is native size, API dimensions match, and overlay leaves pixels outside mask unchanged. |
| Genuine prediction misses | Confirmed on the checked examples: sample 1 all predict empty/nearly empty; FCN predicts empty on sample 2 as well. No output was modified to improve overlap. |

## Diagnostic figures and reproducibility

Six four-panel figures (original image, lesion-only GT, model prediction, TP/FP/FN overlay) and the raw JSON audit result are in `/tmp/segmentation_phase2_diagnostics/` on the working machine. They are kept outside the repository because they contain radiographs. Each PNG was opened and validated as a readable image. The figure files are:

- `LESIONS_Segmentation_001_a2_u_net_resnet18.png`
- `LESIONS_Segmentation_001_a2_fcn_resnet50.png`
- `LESIONS_Segmentation_001_a2_deeplabv3_mobilenetv3_large.png`
- `LESIONS_Segmentation_002_a2_u_net_resnet18.png`
- `LESIONS_Segmentation_002_a2_fcn_resnet50.png`
- `LESIONS_Segmentation_002_a2_deeplabv3_mobilenetv3_large.png`

Re-run, if the audited archives and checkpoints are locally available:

```bash
DENTAL_XRAY_ARTIFACT_ROOT=.venv/artifacts ./.venv/bin/python \
  scripts/segmentation_phase2_audit.py \
  --dataset-archive /tmp/segmentation.zip \
  --mask-archive /tmp/development_semantic_masks_v2.zip \
  --samples-dir /home/jana/CPCS432/demo_samples \
  --artifact-root .venv/artifacts \
  --output-dir /tmp/segmentation_phase2_diagnostics
```

The audit is read-only with respect to original artifacts and only writes its report/figures to the selected output directory. `tests/test_segmentation_phase2_audit.py` protects lesion-only class selection and empty masks.

## Regression tests and limitations

- Segmentation audit regression tests: **2 passed**.
- Checkpoint-enabled Streamlit `AppTest`: **11 passed**, including real HANOI crop inference, UI comparison, segmentation rendering, task switching and validation messages.
- Full default unittest discovery: **22 tests, 11 passed and 11 skipped**. The skips are opt-in checkpoint/reference tests that require external artifacts/configuration; no failures.
- All app/backend Python source remained unchanged in this phase. Classification, E2/E3, R3, detection and model checkpoints were not modified. No GPU test was run; parity and IoUs are CPU results.
- The two radiographs are both from the development `valid` split, not held-out `test`. No final held-out set was used.
- Playwright/browser screenshot validation was unavailable; app rendering checks used Streamlit `AppTest`.
- Low overlap on these selected samples should be interpreted as observed per-sample behavior, not a general performance conclusion.

## Files and change control

Added `scripts/segmentation_phase2_audit.py`, `tests/test_segmentation_phase2_audit.py`, and this report. Corrected the outdated segmentation rows and follow-up note in `docs/STREAMLIT_PHASE1_VALIDATION.md`. No inference implementation, UI, weights, training outputs, or dataset files were changed. The audit results JSON and figures remain in `/tmp/segmentation_phase2_diagnostics/` and are not committed.
