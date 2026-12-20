"""Visualization helpers for inspecting annotated RearVision samples."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.types import DatasetSampleRecord

_PALETTE: list[tuple[int, int, int]] = [
    (0, 200, 255),   # 0 Person
    (0, 255, 0),     # 1 Car
    (255, 140, 0),   # 2 Motorcycle
    (255, 255, 0),   # 3 Bicycle
    (0, 128, 255),   # 4 Bus
    (128, 0, 255),   # 5 Truck
    (255, 0, 200),   # 6 Dog
    (200, 100, 255), # 7 Other Animal
    (180, 180, 180), # 8 Pole
    (0, 255, 180),   # 9 Signboard
    (0, 0, 255),     # 10 Other Obstacle
]


def draw_sample_annotations(
    record: DatasetSampleRecord,
    image_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Render ground-truth boxes and class labels onto a sample image."""
    if image_bgr is None:
        loaded = cv2.imread(record.image_path)
        if loaded is None:
            raise FileNotFoundError(f"Failed to load image for visualization: {record.image_path}")
        canvas = loaded.copy()
    else:
        canvas = image_bgr.copy()

    for box in record.boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in box.bbox_xyxy)
        color = _PALETTE[box.class_id % len(_PALETTE)]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{box.class_id}:{box.class_name}"
        cv2.putText(
            canvas,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    header = f"id={record.image_id} | session={record.session_id} | boxes={len(record.boxes)}"
    cv2.putText(
        canvas,
        header,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return canvas


def save_sample_visualization(
    record: DatasetSampleRecord,
    output_path: str | Path,
) -> Path:
    """Render and save an annotated sample image to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rendered = draw_sample_annotations(record)
    ok = cv2.imwrite(str(out), rendered)
    if not ok:
        raise IOError(f"Could not write visualization image to {out}")
    return out
