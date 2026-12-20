"""Export RearVision session-split manifests to Ultralytics YOLO format.

Ensures YOLO11n / YOLO26n benchmarks train and evaluate on the 100% identical,
leakage-free session split as RearVisionNet-S.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Sequence

import yaml

from core.config import TaxonomyConfig, load_taxonomy
from core.types import DatasetSampleRecord


def _xyxy_to_yolo_line(
    bbox_xyxy: tuple[float, float, float, float],
    class_id: int,
    img_w: int,
    img_h: int,
) -> str | None:
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(0.0, min(x2, float(img_w)) - max(x1, 0.0))
    bh = max(0.0, min(y2, float(img_h)) - max(y1, 0.0))
    if bw < 1.0 or bh < 1.0 or img_w <= 0 or img_h <= 0:
        return None
    cx = (max(x1, 0.0) + min(x2, float(img_w))) * 0.5 / float(img_w)
    cy = (max(y1, 0.0) + min(y2, float(img_h))) * 0.5 / float(img_h)
    nw = bw / float(img_w)
    nh = bh / float(img_h)
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)


def export_split_to_yolo(
    train_records: Sequence[DatasetSampleRecord],
    val_records: Sequence[DatasetSampleRecord],
    output_dir: str | Path,
    test_records: Sequence[DatasetSampleRecord] = (),
    taxonomy: TaxonomyConfig | None = None,
) -> Path:
    """Write YOLO `images/`, `labels/`, and `data.yaml`; return path to `data.yaml`."""
    tax = taxonomy if taxonomy is not None else load_taxonomy()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    split_map = {"train": train_records, "val": val_records}
    if test_records:
        split_map["test"] = test_records

    for split_name, records in split_map.items():
        img_dir = out / "images" / split_name
        lbl_dir = out / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for rec in records:
            src = Path(rec.image_path)
            if not src.exists():
                continue
            dst_img = img_dir / src.name
            _link_or_copy(src, dst_img)

            lines: list[str] = []
            for box in rec.boxes:
                line = _xyxy_to_yolo_line(box.bbox_xyxy, box.class_id, rec.width, rec.height)
                if line is not None:
                    lines.append(line)
            lbl_path = lbl_dir / f"{src.stem}.txt"
            lbl_path.write_text("\n".join(lines), encoding="utf-8")

    data_cfg: dict[str, object] = {
        "path": str(out.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": tax.num_classes,
        "names": tax.id_to_name,
    }
    if test_records:
        data_cfg["test"] = "images/test"

    yaml_path = out / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_cfg, handle, sort_keys=False)
    return yaml_path
