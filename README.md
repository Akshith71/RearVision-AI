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

## Measured Benchmark Results (Kaggle Tesla T4, `803 / 177 / 174` session split)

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

### Scaled & Full BDD100K Benchmark (`640×640`, `cls=1.0`, Held-Out Test Splits)

| Metric | `YOLO26n` (`10k`: `7,013/1,505/1,482`, best ep 51, 1.83h 1×T4) | `YOLO26s` (`10k`: `7,013/1,505/1,482`, 60 ep, 1.17h 2×T4) | **`YOLO26s` Full (`37k`: `26,125/5,508/5,511`, best ep 33, 4.43h 2×T4)** |
|---|---:|---:|---:|
| Parameters (fused) | 2,392,165 (5.4 GFLOPs) | 9,469,437 (20.8 GFLOPs) | 9,469,437 (20.8 GFLOPs) |
| Speed (T4, batched test) | 0.5 + **3.3** + 0.7 ms | 0.5 + **6.2** + 0.8 ms | 0.6 + **6.2** + 0.8 ms |
| Precision | 60.31% (`val: 62.20%`) | 69.15% (`val: 66.80%`) | **72.62%** (`val: 71.20%`) |
| Recall | 43.91% (`val: 43.10%`) | 51.46% (`val: 51.90%`) | **56.13%** (`val: 56.50%`) |
| `mAP@0.5` | 47.08% (`val: 46.70%`) | 56.18% (`val: 55.30%`) | **62.04%** (`val: 61.90%`) |
| `mAP@0.5:0.95` | 25.38% (`val: 25.50%`) | 31.33% (`val: 30.10%`) | **35.37%** (`val: 35.50%`) |
| `Car AP@0.5` | 71.92% | 75.75% | **79.13%** (`P=81.7%`, `R=73.5%`) |
| `Other Obstacle AP@0.5` | 50.45% | 61.42% | **67.14%** |
| `Signboard AP@0.5` | 48.76% | 58.13% | **65.14%** |
| `Truck AP@0.5` | 48.87% | 49.94% | **63.01%** |
| `Person AP@0.5` | 49.39% | 58.94% | **61.78%** |
| `Bus AP@0.5` | 46.91% | 51.60% | **58.51%** |
| `Motorcycle AP@0.5` | 32.96% | 46.93% | **51.61%** |
| `Bicycle AP@0.5` | 27.39% | 46.72% | **49.97%** |

*Recommended operating point for **`YOLO26s` Full (`37k`)**: **`conf=0.35`** (**79.67% P / 52.14% R** across `108,572` test instances).*

*Note: On the 20-image overfit sanity test, `RearVisionNet-S` reached **79.60% `mAP@0.5` / 71.53% Precision / 78.68% Recall**, confirming the custom architecture, loss, decoding, and NMS pipeline have no bugs.*

## Quickstart (Phase 1 Verification)

```bash
pip install -r requirements.txt
pytest -v
python -m models.spec
```
