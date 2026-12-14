# Model artifact setup

The machine-readable registry is `dental_xray/models.json`. Each model lists its dataset, task, input kind, ordered classes, preprocessing, decoding, dependencies, source references, and Drive-relative asset paths. Keep the Drive folder layout beneath one local root and set `DENTAL_XRAY_ARTIFACT_ROOT` to that root.

`ModelRegistry.resolve(model_id)` checks required listed assets before loading. Some adapters also consume supporting artifacts (for example the HANOI ORB visual vocabulary, DENTEX scalers, and the ResNet ImageNet base); keep those in the audited locations described by the source implementation. The API reports artifact availability dynamically, and the verification matrix is separate from availability: a present file is not proof of successful loading or inference.

Never commit datasets, checkpoints, credentials, patient images, temporary caches, or generated inference samples. The required Drive `02_Unified_Program/` destination is external to this Git repository.
