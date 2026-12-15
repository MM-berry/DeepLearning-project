#!/usr/bin/env python
"""Create deterministic target-preserving crop derivatives for the training set."""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from uavdet.config import load_config


def read_labels(path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        cls, cx, cy, bw, bh = line.split()
        boxes.append((int(cls), float(cx) * width, float(cy) * height, float(bw) * width, float(bh) * height))
    return boxes


def crop_window(width: int, height: int, box: tuple[int, float, float, float, float], scale_range: list[float], rng: random.Random) -> tuple[int, int, int, int]:
    _, cx, cy, bw, bh = box
    scale = rng.uniform(*scale_range)
    aspect = width / height
    crop_h = max(int(height * scale), int(bh / 0.8) + 2)
    crop_w = max(int(crop_h * aspect), int(bw / 0.8) + 2)
    crop_w, crop_h = min(width, crop_w), min(height, crop_h)
    left = int(max(0, min(width - crop_w, cx - crop_w / 2 + rng.uniform(-0.15, 0.15) * crop_w)))
    top = int(max(0, min(height - crop_h, cy - crop_h / 2 + rng.uniform(-0.15, 0.15) * crop_h)))
    return left, top, left + crop_w, top + crop_h


def transform_boxes(boxes, crop, output_size: int, min_visibility: float):
    x1, y1, x2, y2 = crop
    crop_w, crop_h = x2 - x1, y2 - y1
    records = []
    for cls, cx, cy, bw, bh in boxes:
        bx1, by1, bx2, by2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        ix1, iy1, ix2, iy2 = max(bx1, x1), max(by1, y1), min(bx2, x2), min(by2, y2)
        visible = max(0, ix2 - ix1) * max(0, iy2 - iy1) / max(1, bw * bh)
        if visible < min_visibility or ix2 <= ix1 or iy2 <= iy1:
            continue
        ncx, ncy = ((ix1 + ix2) / 2 - x1) / crop_w, ((iy1 + iy2) / 2 - y1) / crop_h
        nbw, nbh = (ix2 - ix1) / crop_w, (iy2 - iy1) / crop_h
        records.append(f"{cls} {ncx:.8f} {ncy:.8f} {nbw:.8f} {nbh:.8f}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--force", action="store_true", help="Replace existing derivatives.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    aug = cfg["target_aware_augmentation"]
    source_yaml = Path(cfg["data"]["baseline_yaml"])
    with source_yaml.open(encoding="utf-8") as f:
        dataset = yaml.safe_load(f)
    dataset_root = Path(dataset["path"])
    output = Path(aug["output_dir"])
    if output.exists() and args.force:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(cfg["seed"])
    image_paths = sorted((dataset_root / dataset["train"]).glob("*"))
    list_entries = [str(p.resolve()) for p in image_paths]
    for image_path in image_paths:
        if rng.random() > aug["probability"]:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        label_path = dataset_root / "labels" / "train" / f"{image_path.stem}.txt"
        boxes = read_labels(label_path, w, h)
        candidates = [b for b in boxes if b[3] * b[4] <= aug["small_area_px"]] or boxes
        if not candidates:
            continue
        for copy_idx in range(aug["copies_per_image"]):
            crop = crop_window(w, h, rng.choice(candidates), aug["crop_scale"], rng)
            labels = transform_boxes(boxes, crop, aug["output_size"], aug["min_visibility"])
            if not labels:
                continue
            x1, y1, x2, y2 = crop
            derivative = cv2.resize(image[y1:y2, x1:x2], (aug["output_size"], aug["output_size"]), interpolation=cv2.INTER_LINEAR)
            out_image = output / "images" / f"{image_path.stem}_ta{copy_idx}.jpg"
            out_label = output / "labels" / f"{image_path.stem}_ta{copy_idx}.txt"
            out_image.parent.mkdir(parents=True, exist_ok=True)
            out_label.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_image), derivative)
            out_label.write_text("\n".join(labels) + "\n", encoding="utf-8")
            list_entries.append(str(out_image.resolve()))
    train_list = output / "train.txt"
    train_list.write_text("\n".join(list_entries) + "\n", encoding="utf-8")
    augmented_yaml = {"path": str(dataset_root.resolve()), "train": str(train_list.resolve()), "val": dataset["val"], "names": dataset["names"]}
    destination = Path(cfg["data"]["augmented_yaml"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as f:
        yaml.safe_dump(augmented_yaml, f, sort_keys=False, allow_unicode=True)
    print(f"Wrote {len(list_entries) - len(image_paths)} derivatives and {destination}")


if __name__ == "__main__":
    main()

