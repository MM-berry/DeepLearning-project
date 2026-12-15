#!/usr/bin/env python
"""Print the Ultralytics layer graph before selecting a P3 layer index."""
from __future__ import annotations

import argparse
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolov8n.pt")
    args = parser.parse_args()
    yolo = YOLO(args.weights)
    for idx, module in enumerate(yolo.model.model):
        channels = getattr(module, "c2", None)
        print(f"{idx:>2}: {module.__class__.__name__:<24} output_channels={channels}")
    print("For standard YOLOv8 detection, P3 fusion is layer 15. Verify this before changing the base model.")


if __name__ == "__main__":
    main()

