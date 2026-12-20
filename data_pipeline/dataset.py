"""PyTorch Dataset and collate utilities for RearVision AI."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from core.types import DatasetSampleRecord
from perception.preprocessing import bgr_to_tensor_array, letterbox, scale_boxes_to_letterbox


class RearVisionDataset(Dataset):
    """Loads images, letterboxed bboxes, class IDs, and missing-class loss masks."""

    def __init__(
        self,
        records: Sequence[DatasetSampleRecord],
        num_classes: int = 11,
        image_size: tuple[int, int] = (320, 320),
    ) -> None:
        self.records = list(records)
        self.num_classes = num_classes
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        rec = self.records[index]
        img_bgr = cv2.imread(rec.image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to load image: {rec.image_path}")

        lb = letterbox(img_bgr, target_size=self.image_size)
        img_tensor = torch.from_numpy(bgr_to_tensor_array(lb.image))

        if rec.boxes:
            raw_boxes = np.array([b.bbox_xyxy for b in rec.boxes], dtype=np.float32)
            scaled_boxes = scale_boxes_to_letterbox(raw_boxes, lb)
            labels = np.array([b.class_id for b in rec.boxes], dtype=np.int64)
        else:
            scaled_boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        class_mask = np.zeros(self.num_classes, dtype=np.float32)
        for cid in rec.present_classes:
            class_mask[cid] = 1.0

        return {
            "image": img_tensor,
            "boxes": torch.from_numpy(scaled_boxes),
            "labels": torch.from_numpy(labels),
            "class_mask": torch.from_numpy(class_mask),
            "image_id": rec.image_id,
            "session_id": rec.session_id,
            "dataset_name": rec.dataset_name,
        }


def rearvision_collate_fn(batch: list[dict[str, object]]) -> dict[str, object]:
    """Collate variable-length object annotations into a single batch dict."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    class_masks = torch.stack([item["class_mask"] for item in batch], dim=0)
    return {
        "images": images,
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "class_masks": class_masks,
        "image_ids": [item["image_id"] for item in batch],
        "session_ids": [item["session_id"] for item in batch],
        "dataset_names": [item["dataset_name"] for item in batch],
    }
