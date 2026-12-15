#!/usr/bin/env python
"""Measure model-only and end-to-end latency under a fixed protocol."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uavdet.config import load_config


def sync(device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize(samples: list[float]) -> dict[str, float]:
    return {"mean_ms": statistics.mean(samples) * 1000, "p50_ms": statistics.median(samples) * 1000, "p95_ms": np.percentile(samples, 95) * 1000}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True, help="One representative validation image for end-to-end timing.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    bench = cfg["benchmark"]
    device = bench["device"] or ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(args.weights)
    tensor_device = torch.device("cuda:0" if device != "cpu" and torch.cuda.is_available() else "cpu")
    network = model.model.to(tensor_device).eval()
    dummy = torch.zeros((bench["batch"], 3, bench["imgsz"], bench["imgsz"]), device=tensor_device)
    with torch.inference_mode():
        for _ in range(bench["warmup"]):
            network(dummy)
        sync(device)
        model_only = []
        for _ in range(bench["iterations"]):
            sync(device); start = time.perf_counter(); network(dummy); sync(device)
            model_only.append(time.perf_counter() - start)
        end_to_end = []
        for _ in range(bench["warmup"]):
            model.predict(str(args.image), imgsz=bench["imgsz"], device=device, verbose=False)
        for _ in range(bench["iterations"]):
            sync(device); start = time.perf_counter()
            model.predict(str(args.image), imgsz=bench["imgsz"], device=device, verbose=False)
            sync(device); end_to_end.append(time.perf_counter() - start)
    report = {"device": device, "batch": bench["batch"], "imgsz": bench["imgsz"], "warmup": bench["warmup"], "iterations": bench["iterations"], "parameters": sum(p.numel() for p in network.parameters()), "model_only": summarize(model_only), "end_to_end": summarize(end_to_end)}
    if tensor_device.type == "cuda":
        report["peak_memory_mb"] = torch.cuda.max_memory_allocated(tensor_device) / 1024**2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

