"""YAML configuration loading and validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass(frozen=True)
class ClassSpec:
    """Taxonomy metadata for a single RearVision object class."""

    class_id: int
    name: str
    approx_height_m: float
    height_uncertainty_m: float
    vulnerable_road_user: bool


@dataclass(frozen=True)
class TaxonomyConfig:
    """Validated RearVision taxonomy configuration."""

    num_classes: int
    classes: dict[int, ClassSpec]

    @property
    def id_to_name(self) -> dict[int, str]:
        return {cid: spec.name for cid, spec in self.classes.items()}

    @property
    def name_to_id(self) -> dict[str, int]:
        return {spec.name: cid for cid, spec in self.classes.items()}


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its top-level mapping."""
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level YAML mapping in {yaml_path}, got {type(data).__name__}")
    return data


def load_taxonomy(path: str | Path | None = None) -> TaxonomyConfig:
    """Load and validate the RearVision class taxonomy."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_DIR / "taxonomy.yaml"
    raw = load_yaml(cfg_path)
    num_classes = int(raw["num_classes"])
    raw_classes = raw["classes"]
    if not isinstance(raw_classes, dict) or len(raw_classes) != num_classes:
        raise ValueError(
            f"Taxonomy mismatch: num_classes={num_classes} but got {len(raw_classes)} entries."
        )

    classes: dict[int, ClassSpec] = {}
    for raw_id, entry in raw_classes.items():
        cid = int(raw_id)
        if not (0 <= cid < num_classes):
            raise ValueError(f"Class ID {cid} out of range [0, {num_classes - 1}].")
        classes[cid] = ClassSpec(
            class_id=cid,
            name=str(entry["name"]),
            approx_height_m=float(entry["approx_height_m"]),
            height_uncertainty_m=float(entry["height_uncertainty_m"]),
            vulnerable_road_user=bool(entry["vulnerable_road_user"]),
        )

    return TaxonomyConfig(num_classes=num_classes, classes=classes)


def load_dataset_maps(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load dataset-to-taxonomy class mapping definitions."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_DIR / "dataset_maps.yaml"
    raw = load_yaml(cfg_path)
    datasets = raw.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError(f"No 'datasets' mapping found in {cfg_path}")
    return datasets
