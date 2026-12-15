#!/usr/bin/env python
"""Train one planned ablation group (E0, E1, E2 or E3)."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uavdet.config import config_for_experiment, load_config
from uavdet.modeling import add_p3_cbam


def git_revision() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["E0", "E1", "E2", "E3"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = config_for_experiment(load_config(args.config), args.experiment)
    factors, train = cfg["active_factors"], cfg["train"]
    data_yaml = cfg["data"]["augmented_yaml"] if factors["target_aware"] else cfg["data"]["baseline_yaml"]
    if factors["target_aware"] and not Path(data_yaml).exists():
        raise FileNotFoundError("E1/E3 needs augmented_yaml. Run scripts/prepare_target_aware.py first.")
    run_dir = Path(cfg["project"]) / args.experiment
    run_dir.mkdir(parents=True, exist_ok=True)
    yolo = YOLO(cfg["model"]["weights"])
    if factors["cbam"]:
        cbam = cfg["model"]["cbam"]
        add_p3_cbam(yolo, cfg["model"]["p3_layer_index"], cbam["reduction"], cbam["spatial_kernel"])
    meta = {
        "experiment": args.experiment, "factors": factors, "config": cfg,
        "python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "cuda": torch.version.cuda, "git_revision": git_revision(),
        "parameter_count": sum(p.numel() for p in yolo.model.parameters()),
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    result = yolo.train(
        data=data_yaml, project=str(Path(cfg["project"])), name=args.experiment, exist_ok=True,
        seed=cfg["seed"], deterministic=True, resume=args.resume,
        **train,
    )
    print(result)


if __name__ == "__main__":
    main()

