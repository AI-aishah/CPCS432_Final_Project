# Operational timing observations

Measured 2026-12-14 on CPU in the local container. Python 3.12.13, PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu, NumPy 2.1.3, Pillow 13.0.0, scikit-learn 1.6.1. GPU was not used.

Cold checkpoint load timed separately with lazy dependency loading; a separate fresh service measured cold first request and warm request. End-to-end requests include validation, preprocessing, model execution and output packaging. Isolated preprocessing measured only for the three A2 CNNs; other adapters integrate transform execution in their forward wrappers. Single samples, not benchmarks.
Times are milliseconds, one sample per model. They are operational observations, not performance benchmarks. Cold-load and request measurements were made in separate fresh service instances, so wall-clock variation and filesystem cache effects can make cold-load longer than a first request.

| Model | Input size (W×H) | Cold load | Cold first request total | Warm request total | Isolated preprocessing |
|---|---:|---:|---:|---:|---:|
| `a1_hanoi_lbp_ann` | 67×48 | 109.60 | 265.22 | 3.05 | — |
| `a1_dentex4_lbp_ann` | 211×316 | 10139.34 | 138.25 | 22.29 | — |
| `a1_dentex3_hog_ann` | 211×316 | 263.36 | 166.83 | 31.48 | — |
| `a2_mobilenetv2` | 67×48 | 351.01 | 416.51 | 32.71 | 1.97 |
| `a2_resnet50` | 67×48 | 1541.46 | 1231.01 | 99.92 | 2.10 |
| `a2_efficientnet_b0` | 67×48 | 485.55 | 341.69 | 43.73 | 1.96 |
| `final_e2` | 67×48 | 1543.79 | 2116.79 | 175.96 | — |
| `final_e3` | 67×48 | 1685.25 | 2207.26 | 168.22 | — |
| `final_r3` | 67×48 | 1712.20 | 2044.95 | 192.57 | — |
| `a2_yolov8n` | 1024×512 | 331.61 | 547.01 | 414.68 | — |
| `a2_retinanet` | 1024×512 | 5472.65 | 6179.16 | 3621.95 | — |
| `a2_ssdlite320` | 1024×512 | 590.37 | 719.11 | 452.84 | — |
| `a2_fcos` | 1024×512 | 2630.15 | 3254.69 | 1568.84 | — |
| `a2_u_net_resnet18` | 1024×512 | 900.71 | 1463.09 | 1164.84 | — |
| `a2_fcn_resnet50` | 1024×512 | 4932.04 | 2816.39 | 1494.64 | — |
| `a2_deeplabv3_mobilenetv3_large` | 1024×512 | 868.92 | 1074.50 | 603.59 | — |

Isolated preprocessing is shown for the three pretrained A2 CNN adapters. Detection, segmentation and A1 adapters execute their original preprocessing inside their inference path; the report gives end-to-end request totals for those paths rather than an artificial standalone timing. No patient identifiers or generated images are included.
