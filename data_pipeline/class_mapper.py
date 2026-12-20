"""Dataset-to-RearVision class mapping with explicit missing-class masks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from core.config import TaxonomyConfig, load_dataset_maps, load_taxonomy


@dataclass(frozen=True)
class DatasetClassMap:
    """Validated mapping between one external/custom dataset and RearVision taxonomy."""

    dataset_name: str
    license: str
    commercial_use_allowed: bool
    num_classes: int
    label_to_id: dict[str, int]
    present_classes: tuple[int, ...]
    missing_classes: tuple[int, ...]

    def map_label(self, source_label: str) -> Optional[int]:
        """Map a source dataset label to a RearVision class ID, or None if unmapped."""
        if source_label in self.label_to_id:
            return self.label_to_id[source_label]
        return self.label_to_id.get(source_label.strip().lower())

    def loss_mask(self) -> np.ndarray:
        """Return a float32 binary mask of shape (num_classes,): 1=present, 0=missing.

        Training loss multiplies classification loss by this mask so unannotated
        categories in partial-taxonomy datasets are never treated as negatives.
        """
        mask = np.zeros(self.num_classes, dtype=np.float32)
        for cid in self.present_classes:
            mask[cid] = 1.0
        return mask


class ClassMapper:
    """Registry managing class mappings across all configured datasets."""

    def __init__(
        self,
        taxonomy: Optional[TaxonomyConfig] = None,
        dataset_maps_path: str | Path | None = None,
    ) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        raw_maps = load_dataset_maps(dataset_maps_path)
        self._maps: dict[str, DatasetClassMap] = {}

        for ds_name, entry in raw_maps.items():
            mapping_raw = entry.get("mapping", {})
            if not isinstance(mapping_raw, dict):
                raise ValueError(f"Invalid mapping for dataset '{ds_name}'")
            label_to_id: dict[str, int] = {}
            present_set: set[int] = set()
            for src_label, target_id in mapping_raw.items():
                cid = int(target_id)
                if not (0 <= cid < self.taxonomy.num_classes):
                    raise ValueError(
                        f"Dataset '{ds_name}' label '{src_label}' maps to invalid class ID {cid}"
                    )
                label_to_id[str(src_label)] = cid
                label_to_id[str(src_label).strip().lower()] = cid
                present_set.add(cid)

            present = tuple(sorted(present_set))
            missing = tuple(
                cid for cid in range(self.taxonomy.num_classes) if cid not in present_set
            )
            self._maps[ds_name] = DatasetClassMap(
                dataset_name=ds_name,
                license=str(entry.get("license", "UNKNOWN")),
                commercial_use_allowed=bool(entry.get("commercial_use_allowed", False)),
                num_classes=self.taxonomy.num_classes,
                label_to_id=label_to_id,
                present_classes=present,
                missing_classes=missing,
            )

    @property
    def dataset_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._maps.keys()))

    def get(self, dataset_name: str) -> DatasetClassMap:
        if dataset_name not in self._maps:
            available = ", ".join(self.dataset_names)
            raise KeyError(
                f"Unknown dataset '{dataset_name}'. Available datasets: {available}"
            )
        return self._maps[dataset_name]

    def class_name(self, class_id: int) -> str:
        return self.taxonomy.classes[class_id].name

    def summary(self, dataset_name: str) -> dict[str, object]:
        ds_map = self.get(dataset_name)
        return {
            "dataset": ds_map.dataset_name,
            "license": ds_map.license,
            "commercial_use_allowed": ds_map.commercial_use_allowed,
            "present_classes": [
                f"{cid}:{self.class_name(cid)}" for cid in ds_map.present_classes
            ],
            "missing_classes": [
                f"{cid}:{self.class_name(cid)}" for cid in ds_map.missing_classes
            ],
        }
