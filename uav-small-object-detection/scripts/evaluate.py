#!/usr/bin/env python
"""Run standard Ultralytics validation plus COCO-style small-object AP."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uavdet.config import load_config


def yolo_labels(path: Path, width: int, height: int):
    if not path.exists():
        return []
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, cx, cy, bw, bh = map(float, line.split())
        x, y = (cx - bw / 2) * width, (cy - bh / 2) * height
        items.append((int(cls), [x, y, bw * width, bh * height]))
    return items


def small_object_map(model: YOLO, data_yaml: Path, cfg: dict, output: Path) -> dict:
    with data_yaml.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    root = Path(data["path"])
    split = cfg["evaluation"]["split"]
    images = sorted((root / data[split]).glob("*"))
    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    coco = {"images": [], "annotations": [], "categories": [{"id": int(i) + 1, "name": n} for i, n in names.items()]}
    annotation_id = 1
    image_ids: dict[Path, int] = {}
    small_limit = cfg["evaluation"]["small_area_max"]
    for image_id, image_path in enumerate(images, start=1):
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]
        image_ids[image_path] = image_id
        coco["images"].append({"id": image_id, "file_name": image_path.name, "width": w, "height": h})
        label = root / "labels" / split / f"{image_path.stem}.txt"
        for cls, bbox in yolo_labels(label, w, h):
            area = bbox[2] * bbox[3]
            coco["annotations"].append({"id": annotation_id, "image_id": image_id, "category_id": cls + 1, "bbox": bbox, "area": area, "iscrowd": 0})
            annotation_id += 1
    predictions = model.predict([str(p) for p in image_ids], imgsz=cfg["train"]["imgsz"], conf=cfg["evaluation"]["conf"], iou=cfg["evaluation"]["iou"], max_det=cfg["evaluation"]["max_det"], device=cfg["evaluation"]["device"], verbose=False)
    results = []
    for image_path, pred in zip(image_ids, predictions):
        if pred.boxes is None:
            continue
        for xyxy, conf, cls in zip(pred.boxes.xyxy.cpu().numpy(), pred.boxes.conf.cpu().numpy(), pred.boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = xyxy.tolist()
            results.append({"image_id": image_ids[image_path], "category_id": int(cls) + 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(conf)})
    gt_path, result_path = output / "ground_truth.json", output / "detections.json"
    gt_path.write_text(json.dumps(coco), encoding="utf-8")
    result_path.write_text(json.dumps(results), encoding="utf-8")
    if not results or not coco["annotations"]:
        return {"small_map50": None, "small_map50_95": None, "reason": "No predictions or labels."}
    coco_gt, coco_dt = COCO(str(gt_path)), COCO(str(result_path))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.areaRng = [[0, small_limit]]
    evaluator.params.areaRngLbl = ["small"]
    evaluator.params.maxDets = [cfg["evaluation"]["max_det"]]
    evaluator.evaluate(); evaluator.accumulate()
    precision = evaluator.eval["precision"][:, :, :, 0, 0]  # IoU, recall, class; -1 means unavailable
    def mean_valid(values):
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else None
    return {"small_map50": mean_valid(precision[0]), "small_map50_95": mean_valid(precision), "small_area_max": small_limit, "images": len(image_ids), "annotations": len(coco["annotations"])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    data = args.data or Path(cfg["data"]["baseline_yaml"])
    model = YOLO(args.weights)
    standard = model.val(data=str(data), split=cfg["evaluation"]["split"], imgsz=cfg["train"]["imgsz"], conf=cfg["evaluation"]["conf"], iou=cfg["evaluation"]["iou"], max_det=cfg["evaluation"]["max_det"], device=cfg["evaluation"]["device"])
    report = {"map50": float(standard.box.map50), "map50_95": float(standard.box.map), "small_object": small_object_map(model, data, cfg, args.output)}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

