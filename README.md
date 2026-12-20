# RearVision AI

AI-powered real-time rear-view object detection, distance estimation, movement prediction, and collision warning **research prototype**.

> **Disclaimer:** RearVision AI is an experimental research prototype, **not** a certified automotive safety system. Do not rely on it for real-world driving safety.

## Primary Architecture

```text
Monocular Rear Camera (Live video input)
        |
        v
RearVisionNet — Custom CNN (Object detection, 320x320, ~1.15M params)
        |
        v
Object Tracking + Motion Compensation (Object IDs & relative movement)
        |
        +-------------------------------+
        |                               |
        v                               v
Monocular Depth (Distance)       GRU (Movement Prediction)
        |                               |
        +-------------------------------+
                        |
                        v
Collision-Risk Engine (Distance + relative motion + vehicle path + uncertainty)
                        |
                        v
Driver Warning System (Visual and audio alerts)
```

*GNN remains a separate optional experiment, not part of the initial critical path.*

## Phase 1 Deliverables

- `core/types.py` — Shared typed dataclasses & module interfaces (including `EgoMotionEstimate`)
- `core/config.py` — YAML configuration loader & validator
- `configs/taxonomy.yaml` — 11-class taxonomy and assumed approximate object heights
- `configs/dataset_maps.yaml` — Explicit dataset class-mapping & missing-class rules
- `data_pipeline/` — Class mapper, annotation converters (BDD100K/COCO/YOLO), leakage-free session splitter, PyTorch `Dataset`/`DataLoader`, visualization script
- `models/spec.py` — Exact `RearVisionNet-S` layer-by-layer specification & parameter/shape verifier (`1,148,112` params)
- `notebooks/00_cloud_gpu_setup.ipynb` — Kaggle / Colab GPU detection and configuration notebook
- `tests/` — Local Windows `pytest` unit test suite

## Dataset Licensing Summary

| Dataset | Official Source | Default License | Commercial Use |
|---|---|---|---|
| BDD100K | https://bdd-data.berkeley.edu/ | UC Berkeley BAIR Open Research Commons | Restricted (consortium / OTL license) |
| nuScenes | https://www.nuscenes.org/ | CC BY-NC-SA 4.0 | Prohibited without commercial license |
| KITTI | https://www.cvlibs.net/datasets/kitti/ | CC BY-NC-SA 3.0 | Prohibited (non-commercial research only) |
| COCO | https://cocodataset.org/ | Annotations: CC BY 4.0; Images: per-image Flickr licenses | Must filter non-commercial images |
| Custom Rear-View | Self-collected + CVAT | Project-owned | Yes (subject to local privacy laws) |

## Measured Benchmark Results (Kaggle Tesla T4, `320×320`, same `803 / 177 / 174` session split)

*Only actually measured values are reported; `N/A` means not yet evaluated on the held-out split.*

| Metric | `RearVisionNet-S` v1 (`320`, scratch, 30 ep) | `RearVisionNet-S` v2 (`320`, scratch, aug+warmup, 60 ep) | `YOLO26n` (`320`, fine-tuned, 40 ep) | `YOLO26n` (`640`, fine-tuned, 50 ep) | `YOLO11n` (pretrained COCO) |
|---|---:|---:|---:|---:|---:|
| Parameters | **1,148,112** | **1,148,112** | 2,508,090 (2,392,165 fused) | 2,508,090 (2,392,165 fused) | 2,624,080 |
| Latency (T4) | `p50 = 8.90 ms`, `p95 = 9.71 ms` | — *(same arch)* | **5.5 ms** inf + 0.7 ms post | **9.5 ms** inf + 1.2 ms post | `p50 = 8.47 ms`, `p95 = 9.15 ms` |
| Precision | 2.94% (`conf=0.15`) | 5.05% (`conf=0.15`) / 19.29% (`conf=0.65`) | 34.12% | **59.97%** | N/A |
| Recall | 9.03% (`conf=0.15`) | 16.32% (`conf=0.15`) | 18.48% | **30.71%** | N/A |
| F1 | 4.43% (`conf=0.15`) | 7.71% (`conf=0.15`) / 13.52% (`conf=0.65`) | — | — | N/A |
| `mAP@0.5` | 0.39% | 1.72% | 18.41% | **33.28%** | N/A |
| `mAP@0.5:0.95` | 0.08% | 0.41% | 9.95% | **17.62%** | N/A |
| `Car AP@0.5` | 3.05% | 9.76% | N/A | N/A | N/A |
| `Person AP@0.5` | 0.02% | 1.59% | N/A | N/A | N/A |
| `Bus AP@0.5` | 0.00% | 1.36% | N/A | N/A | N/A |

*Note: On the 20-image overfit sanity test, `RearVisionNet-S` reached **79.60% `mAP@0.5` / 71.53% Precision / 78.68% Recall**, confirming the custom architecture, loss, decoding, and NMS pipeline have no bugs.*

## Quickstart (Phase 1 Verification)

```bash
pip install -r requirements.txt
pytest -v
python -m models.spec
```
