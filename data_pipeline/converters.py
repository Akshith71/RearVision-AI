"""Annotation converters normalizing BDD100K, COCO, and YOLO labels to RearVision format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from core.types import AnnotationBox, DatasetSampleRecord
from data_pipeline.class_mapper import ClassMapper


def _clip_box_xyxy(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> Optional[tuple[float, float, float, float]]:
    """Clip a bounding box to image bounds and discard degenerate boxes."""
    cx1 = max(0.0, min(float(x1), float(width)))
    cy1 = max(0.0, min(float(y1), float(height)))
    cx2 = max(0.0, min(float(x2), float(width)))
    cy2 = max(0.0, min(float(y2), float(height)))
    if cx2 - cx1 < 1.0 or cy2 - cy1 < 1.0:
        return None
    return (cx1, cy1, cx2, cy2)


def convert_bdd100k_json(
    labels_json: str | Path,
    images_root: str | Path,
    mapper: ClassMapper,
    default_size: tuple[int, int] = (1280, 720),
) -> list[DatasetSampleRecord]:
    """Convert BDD100K detection JSON labels to DatasetSampleRecord objects.

    BDD100K image filenames contain a session-like prefix (or `videoName` when
    provided). We preserve `videoName` if present; otherwise stem prefix.
    """
    path = Path(labels_json)
    img_root = Path(images_root)
    ds_map = mapper.get("bdd100k")
    with path.open("r", encoding="utf-8") as handle:
        items = json.load(handle)

    records: list[DatasetSampleRecord] = []
    for item in items:
        name = str(item["name"])
        width = int(item.get("width", default_size[0]))
        height = int(item.get("height", default_size[1]))
        session_id = str(item.get("videoName") or Path(name).stem.split("-")[0])

        boxes: list[AnnotationBox] = []
        for lbl in item.get("labels", []):
            box2d = lbl.get("box2d")
            if box2d is None:
                continue
            category = str(lbl.get("category", ""))
            cid = ds_map.map_label(category)
            if cid is None:
                continue
            clipped = _clip_box_xyxy(
                box2d["x1"], box2d["y1"], box2d["x2"], box2d["y2"], width, height
            )
            if clipped is None:
                continue
            attrs = lbl.get("attributes", {}) or {}
            boxes.append(
                AnnotationBox(
                    bbox_xyxy=clipped,
                    class_id=cid,
                    class_name=mapper.class_name(cid),
                    source_label=category,
                    is_truncated=bool(attrs.get("truncated", False)),
                    is_occluded=bool(attrs.get("occluded", False)),
                )
            )

        records.append(
            DatasetSampleRecord(
                image_id=Path(name).stem,
                image_path=str(img_root / name),
                width=width,
                height=height,
                session_id=session_id,
                dataset_name="bdd100k",
                boxes=boxes,
                present_classes=ds_map.present_classes,
                missing_classes=ds_map.missing_classes,
                metadata={"source_file": str(path)},
            )
        )
    return records


def convert_coco_json(
    annotations_json: str | Path,
    images_root: str | Path,
    mapper: ClassMapper,
    dataset_name: str = "coco",
    allow_non_commercial_licenses: bool = True,
    commercial_license_ids: set[int] | None = None,
) -> list[DatasetSampleRecord]:
    """Convert COCO-format JSON annotations to DatasetSampleRecord objects.

    Supports optional Flickr license filtering for commercial compliance.
    """
    path = Path(annotations_json)
    img_root = Path(images_root)
    ds_map = mapper.get(dataset_name)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    allowed_ids = commercial_license_ids if commercial_license_ids is not None else {4, 5, 6, 7, 8}
    records: list[DatasetSampleRecord] = []

    for img in data.get("images", []):
        if not allow_non_commercial_licenses:
            lic_id = img.get("license")
            if lic_id not in allowed_ids:
                continue

        img_id = int(img["id"])
        file_name = str(img["file_name"])
        width = int(img["width"])
        height = int(img["height"])
        # Prefer explicit session_id if supplied (e.g., CVAT video exports)
        session_id = str(img.get("session_id") or Path(file_name).parent.name or Path(file_name).stem)

        boxes: list[AnnotationBox] = []
        for ann in anns_by_image.get(img_id, []):
            if ann.get("iscrowd", 0):
                continue
            cat_name = cat_id_to_name.get(int(ann["category_id"]), "")
            cid = ds_map.map_label(cat_name)
            if cid is None:
                continue
            bx, by, bw, bh = ann["bbox"]
            clipped = _clip_box_xyxy(bx, by, bx + bw, by + bh, width, height)
            if clipped is None:
                continue
            boxes.append(
                AnnotationBox(
                    bbox_xyxy=clipped,
                    class_id=cid,
                    class_name=mapper.class_name(cid),
                    source_label=cat_name,
                )
            )

        records.append(
            DatasetSampleRecord(
                image_id=str(img_id),
                image_path=str(img_root / file_name),
                width=width,
                height=height,
                session_id=session_id,
                dataset_name=dataset_name,
                boxes=boxes,
                present_classes=ds_map.present_classes,
                missing_classes=ds_map.missing_classes,
                metadata={"license_id": str(img.get("license", "unknown"))},
            )
        )
    return records


def save_manifest(records: list[DatasetSampleRecord], output_path: str | Path) -> Path:
    """Serialize DatasetSampleRecord list to a reproducible JSON manifest."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "image_id": r.image_id,
            "image_path": r.image_path,
            "width": r.width,
            "height": r.height,
            "session_id": r.session_id,
            "dataset_name": r.dataset_name,
            "present_classes": list(r.present_classes),
            "missing_classes": list(r.missing_classes),
            "metadata": r.metadata,
            "boxes": [
                {
                    "bbox_xyxy": list(b.bbox_xyxy),
                    "class_id": b.class_id,
                    "class_name": b.class_name,
                    "source_label": b.source_label,
                    "is_truncated": b.is_truncated,
                    "is_occluded": b.is_occluded,
                }
                for b in r.boxes
            ],
        }
        for r in records
    ]
    with out.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return out


def load_manifest(manifest_path: str | Path) -> list[DatasetSampleRecord]:
    """Load DatasetSampleRecord list from a JSON manifest."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    records: list[DatasetSampleRecord] = []
    for item in raw:
        boxes = [
            AnnotationBox(
                bbox_xyxy=tuple(float(v) for v in b["bbox_xyxy"]),
                class_id=int(b["class_id"]),
                class_name=str(b["class_name"]),
                source_label=str(b["source_label"]),
                is_truncated=bool(b.get("is_truncated", False)),
                is_occluded=bool(b.get("is_occluded", False)),
            )
            for b in item.get("boxes", [])
        ]
        records.append(
            DatasetSampleRecord(
                image_id=str(item["image_id"]),
                image_path=str(item["image_path"]),
                width=int(item["width"]),
                height=int(item["height"]),
                session_id=str(item["session_id"]),
                dataset_name=str(item["dataset_name"]),
                boxes=boxes,
                present_classes=tuple(int(c) for c in item["present_classes"]),
                missing_classes=tuple(int(c) for c in item["missing_classes"]),
                metadata={str(k): str(v) for k, v in item.get("metadata", {}).items()},
            )
        )
    return records
