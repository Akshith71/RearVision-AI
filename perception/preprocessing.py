"""Shared image preprocessing utilities (letterbox resize + normalization)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LetterboxResult:
    """Letterboxed image plus metadata to map boxes back to original coords."""

    image: np.ndarray  # target_h x target_w x 3 uint8
    scale: float
    pad_left: int
    pad_top: int
    orig_width: int
    orig_height: int


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int] = (320, 320),
    pad_value: int = 114,
) -> LetterboxResult:
    """Aspect-ratio-preserving resize with constant padding."""
    orig_h, orig_w = image.shape[:2]
    target_w, target_h = target_size

    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2

    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    return LetterboxResult(
        image=canvas,
        scale=scale,
        pad_left=pad_left,
        pad_top=pad_top,
        orig_width=orig_w,
        orig_height=orig_h,
    )


def scale_boxes_to_letterbox(boxes_xyxy: np.ndarray, lb: LetterboxResult) -> np.ndarray:
    """Transform Nx4 xyxy boxes from original image coords to letterbox coords."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = out[:, [0, 2]] * lb.scale + lb.pad_left
    out[:, [1, 3]] = out[:, [1, 3]] * lb.scale + lb.pad_top
    return out


def unscale_boxes_from_letterbox(boxes_xyxy: np.ndarray, lb: LetterboxResult) -> np.ndarray:
    """Transform Nx4 xyxy boxes from letterbox coords back to original image coords."""
    if boxes_xyxy.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - lb.pad_left) / lb.scale, 0.0, lb.orig_width)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - lb.pad_top) / lb.scale, 0.0, lb.orig_height)
    return out


def bgr_to_tensor_array(image_bgr: np.ndarray) -> np.ndarray:
    """Convert HxWx3 uint8 BGR image to CxHxW float32 RGB normalized in [0, 1]."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
