from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML and resolve data/project paths relative to its location."""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = path.parent.parent
    for key in ("baseline_yaml", "augmented_yaml"):
        value = Path(cfg["data"][key])
        if not value.is_absolute():
            cfg["data"][key] = str((root / value).resolve())
    for section, key in (("target_aware_augmentation", "output_dir"), ("project", None)):
        if key:
            value = Path(cfg[section][key])
            if not value.is_absolute():
                cfg[section][key] = str((root / value).resolve())
        else:
            value = Path(cfg[section])
            if not value.is_absolute():
                cfg[section] = str((root / value).resolve())
    return cfg


def config_for_experiment(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in cfg["experiments"]:
        raise KeyError(f"Unknown experiment '{name}'. Available: {list(cfg['experiments'])}")
    result = deepcopy(cfg)
    result["active_experiment"] = name
    result["active_factors"] = deepcopy(cfg["experiments"][name])
    return result

