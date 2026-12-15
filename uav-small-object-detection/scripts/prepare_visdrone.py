#!/usr/bin/env python
"""Convert VisDrone2019-DET annotations to YOLO labels with an audit report."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

CLASS_NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert_one(annotation: Path, image: Path, label: Path, ignored_label: Path, counters: Counter) -> None:
    frame = cv2.imread(str(image))
    if frame is None:
        counters["unreadable_images"] += 1
        return
    height, width = frame.shape[:2]
    records: list[str] = []
    ignored_records: list[str] = []
    for line in annotation.read_text(encoding="utf-8").splitlines():
        values = [int(float(v)) for v in line.split(",")]
        if len(values) < 8:
            counters["malformed_annotations"] += 1
            continue
        x, y, w, h, score, category = values[:6]
        if category not in range(1, 11) or score == 0:
            ignored_records.append(line)
            counters["ignored_annotations"] += 1
            continue
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 <= x1 or y2 <= y1:
            counters["invalid_or_outside_boxes"] += 1
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        records.append(f"{category - 1} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
        counters[f"class_{category - 1}"] += 1
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text("\n".join(records) + ("\n" if records else ""), encoding="utf-8")
    # YOLO labels cannot encode VisDrone's ignored regions. Keep the untouched
    # source rows for audit/reuse instead of silently converting them to background.
    ignored_label.parent.mkdir(parents=True, exist_ok=True)
    ignored_label.write_text("\n".join(ignored_records) + ("\n" if ignored_records else ""), encoding="utf-8")
    counters["images"] += 1
    counters["boxes"] += len(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visdrone-root", type=Path, required=True, help="Directory containing VisDrone2019-DET-train/val.")
    parser.add_argument("--output", type=Path, required=True, help="Output YOLO dataset directory.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test-dev"])
    args = parser.parse_args()
    counters: Counter = Counter()
    split_map = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val", "test-dev": "VisDrone2019-DET-test-dev"}
    for split in args.splits:
        source = args.visdrone_root / split_map[split]
        image_dir, annotation_dir = source / "images", source / "annotations"
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing {image_dir}")
        for image in sorted(image_dir.glob("*")):
            target_image = args.output / "images" / split / image.name
            target_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, target_image)
            if annotation_dir.exists():
                convert_one(
                    annotation_dir / f"{image.stem}.txt", image,
                    args.output / "labels" / split / f"{image.stem}.txt",
                    args.output / "ignored_regions" / split / f"{image.stem}.txt", counters,
                )
    data_yaml = {"path": str(args.output.resolve()), "train": "images/train", "val": "images/val", "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    with (args.output / "visdrone_yolo.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)
    (args.output / "conversion_report.json").write_text(json.dumps(counters, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {counters['images']} images and {counters['boxes']} valid boxes to {args.output}")


if __name__ == "__main__":
    main()

