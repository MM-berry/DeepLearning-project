# UAV small-object detection: YOLOv8n + P3-CBAM

This repository implements the report's Chapters 3–4 as a reproducible two-factor ablation:

| Group | Target-preserving crop + scale perturbation | CBAM after P3 fusion |
| --- | --- | --- |
| E0 | no | no |
| E1 | yes | no |
| E2 | no | yes |
| E3 | yes | yes |

`P3AttentionWrapper` preserves the YOLO graph's original layer index and attaches CBAM immediately after the P3 fusion output. It does not alter class count, detection-head format, confidence threshold, NMS IoU, or maximum detections. The expected standard YOLOv8 P3 fusion index is 15, but always verify it when changing the base model.

## 1. Install

```bash
git clone <your-repository-url>
cd uav-small-object-detection
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The first `yolov8n.pt` use downloads pretrained weights from Ultralytics. If the lab network is restricted, put the file locally and set `model.weights` in `configs/experiment.yaml` to its path.

## 2. Prepare VisDrone2019-DET

Download the official `VisDrone2019-DET-train` and `VisDrone2019-DET-val` folders, then convert labels. Category 0 and score-0 regions are excluded from YOLO training labels, but their untouched rows are retained under `ignored_regions/` for audit; invalid boxes are clipped/discarded and counted in `conversion_report.json`.

```bash
python scripts/prepare_visdrone.py --visdrone-root /path/to/VisDrone2019-DET --output data/visdrone
```

Set `data.baseline_yaml: data/visdrone/visdrone_yolo.yaml` in `configs/experiment.yaml`. Then generate deterministic target-aware derivatives for E1/E3:

```bash
python scripts/prepare_target_aware.py --config configs/experiment.yaml
```

All adjustables are in one YAML file: seed, image size, crop visibility, small-object area, crop-scale range, CBAM reduction ratio, baseline augmentation, training parameters, evaluation threshold and timing protocol.

## 3. Verify before training

```bash
pytest -q
python scripts/inspect_model.py --weights yolov8n.pt
```

For standard YOLOv8 detection this prints layer 15 as the P3 fusion `C2f`. If your version/config differs, change `model.p3_layer_index` before training.

## 4. Run the four ablations

```bash
python scripts/train.py --experiment E0
python scripts/train.py --experiment E1
python scripts/train.py --experiment E2
python scripts/train.py --experiment E3
```

Each run saves the complete resolved configuration, factors, package versions, CUDA version, git revision and parameter count in `runs/visdrone_yolov8n_cbam/<group>/run_metadata.json`. Use the same seed, data split, pretrained source and baseline augmentation for every group. The base Mosaic probability is explicit in the configuration rather than treated as the incremental augmentation.

## 5. Evaluate and time each best checkpoint

```bash
python scripts/evaluate.py --weights runs/visdrone_yolov8n_cbam/E3/weights/best.pt --output runs/visdrone_yolov8n_cbam/E3/evaluation
python scripts/benchmark.py --weights runs/visdrone_yolov8n_cbam/E3/weights/best.pt --image data/visdrone/images/val/0000001_02999_d_0000005.jpg --output runs/visdrone_yolov8n_cbam/E3/benchmark.json
```

`evaluate.py` writes normal mAP@0.5 and mAP@0.5:0.95 plus COCO-style small-object AP (area at most `small_area_max`, default 32² px) in original-image coordinates. `benchmark.py` reports model-only and end-to-end mean/p50/p95 latency after warm-up, together with parameters and CUDA peak memory where available.

## Repository layout

```text
configs/experiment.yaml    # all experiment controls
scripts/                   # data conversion, augmentation, training, evaluation, timing
src/uavdet/cbam.py         # CBAM implementation
src/uavdet/modeling.py     # P3 attachment without changing detector output format
tests/                     # shape/gradient smoke test
```

Dataset files, checkpoints and generated results are ignored by Git. Before pushing, replace `<your-repository-url>` with your own GitHub repository URL; GitHub does not receive code through email.

