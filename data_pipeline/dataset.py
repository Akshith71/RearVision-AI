"""PyTorch Dataset and collate utilities for RearVision AI."""

from __future__ import annotations

import random
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from core.types import DatasetSampleRecord
from perception.preprocessing import bgr_to_tensor_array, letterbox, scale_boxes_to_letterbox


def _augment_image_and_boxes(
    img_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply driving-safe augmentations (no vertical flip)."""
    out_img = img_bgr
    out_boxes = boxes_xyxy.copy()
    h, w = out_img.shape[:2]

    # 1. Random horizontal flip (p=0.5)
    if random.random() < 0.5:
        out_img = cv2.flip(out_img, 1)
        if out_boxes.size > 0:
            x1 = out_boxes[:, 0].copy()
            x2 = out_boxes[:, 2].copy()
            out_boxes[:, 0] = float(w) - x2
            out_boxes[:, 2] = float(w) - x1

    # 2. Random brightness & contrast jitter (helps night/glare generalization)
    if random.random() < 0.8:
        alpha = random.uniform(0.75, 1.25)
        beta = random.uniform(-25.0, 25.0)
        out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. Random HSV hue/saturation jitter
    if random.random() < 0.5:
        hsv = cv2.cvtColor(out_img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-8.0, 8.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 255)
        out_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out_img, out_boxes


class RearVisionDataset(Dataset):
    """Loads images, letterboxed bboxes, class IDs, and missing-class loss masks."""

    def __init__(
        self,
        records: Sequence[DatasetSampleRecord],
        num_classes: int = 11,
        image_size: tuple[int, int] = (320, 320),
        augment: bool = False,
    ) -> None:
        self.records = list(records)
        self.num_classes = num_classes
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        rec = self.records[index]
        img_bgr = cv2.imread(rec.image_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to load image: {rec.image_path}")

        if rec.boxes:
            raw_boxes = np.array([b.bbox_xyxy for b in rec.boxes], dtype=np.float32)
            labels = np.array([b.class_id for b in rec.boxes], dtype=np.int64)
        else:
            raw_boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        if self.augment:
            img_bgr, raw_boxes = _augment_image_and_boxes(img_bgr, raw_boxes)

        lb = letterbox(img_bgr, target_size=self.image_size)
        img_tensor = torch.from_numpy(bgr_to_tensor_array(lb.image))
        scaled_boxes = scale_boxes_to_letterbox(raw_boxes, lb) if raw_boxes.size > 0 else raw_boxes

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
