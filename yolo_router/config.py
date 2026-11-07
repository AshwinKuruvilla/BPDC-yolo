"""Loads per-machine settings from configs/<name>.yaml. Nothing machine-specific is hard-coded:
costs, thresholds and budgets differ between the Mac and the Pi (quantised .hef models shift
confidences), so they all live in the config."""

from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(name_or_path="mac"):
    """load_config("mac") reads configs/mac.yaml; a path to any .yaml file also works."""
    p = Path(name_or_path)
    if p.suffix not in (".yaml", ".yml"):
        p = CONFIG_DIR / f"{name_or_path}.yaml"
    with open(p) as f:
        return yaml.safe_load(f)
