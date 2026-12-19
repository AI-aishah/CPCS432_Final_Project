
# Model Artifact Setup

## Artifact Verification

The artifact archive is verified using SHA-256 before extraction.

**Archive:** `CPCS432_All_Model_Artifacts.zip`

**SHA-256:**
```text
70d3e271c14ca9fe2842a85f3e07ec4215719b9f8fb769f28ea3c2fbe8fcf527
```

The verification and extraction process is implemented in `dental_xray/artifact_setup.py`.

## Cache Location

Verified artifacts are stored at:

```text
~/.cache/cpcs432/v1.0.0-models
```

The setup utility reuses a valid existing cache.

## Artifact Structure

Artifact paths must match those defined in `dental_xray/models.json`.

Some configurations require additional files alongside their checkpoints, such as:

- ORB visual vocabularies.
- Feature scalers and transformers.
- Pretrained backbone weights.
- Ensemble and feature-fusion parameters.

These supporting files are necessary for reproducing the original inference pipelines.

## Troubleshooting

- **Missing artifact:** Confirm that the required file exists at its registered relative path.
- **Download failure:** Check internet access and GitHub Release availability.
- **Checksum mismatch:** Remove the incomplete archive and retry.
- **Model loading failure:** Check library compatibility and supporting dependencies.

Successful artifact verification confirms file integrity, not model accuracy or clinical validity.
