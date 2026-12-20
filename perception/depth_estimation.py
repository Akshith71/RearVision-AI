"""Monocular depth calibration wrapper (guards relative vs. metric depth).

Never treat a raw relative-depth network output as metres without fitting and
validating a metric calibration mapping against ground-truth distances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class DepthScaleCalibration:
    """Affine calibration mapping relative depth -> approximate metric depth (m)."""

    scale: float
    shift: float
    is_validated: bool = False

    def apply(self, relative_depth: np.ndarray | float) -> np.ndarray | float:
        return self.scale * relative_depth + self.shift


def fit_affine_depth_calibration(
    relative_samples: np.ndarray,
    gt_metric_distances_m: np.ndarray,
) -> DepthScaleCalibration:
    """Fit least-squares affine transform: Z_m = scale * rel_depth + shift."""
    rel = np.asarray(relative_samples, dtype=np.float64).reshape(-1)
    gt = np.asarray(gt_metric_distances_m, dtype=np.float64).reshape(-1)
    if rel.size != gt.size or rel.size < 2:
        raise ValueError("Need at least 2 paired (relative_depth, gt_distance_m) samples.")

    design = np.stack([rel, np.ones_like(rel)], axis=1)
    sol, _, _, _ = np.linalg.lstsq(design, gt, rcond=None)
    scale, shift = float(sol[0]), float(sol[1])
    return DepthScaleCalibration(scale=scale, shift=shift, is_validated=False)


def extract_bbox_median_depth(
    depth_map: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    calibration: Optional[DepthScaleCalibration] = None,
) -> tuple[Optional[float], bool]:
    """Return (depth_value, is_metric) using the median over the central bbox crop."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    # Sample inner 50% crop to reduce background bleed
    ix1 = max(0, int(round(x1 + 0.25 * bw)))
    iy1 = max(0, int(round(y1 + 0.25 * bh)))
    ix2 = min(w, int(round(x2 - 0.25 * bw)))
    iy2 = min(h, int(round(y2 - 0.25 * bh)))
    if ix2 <= ix1 or iy2 <= iy1:
        return None, False

    patch = depth_map[iy1:iy2, ix1:ix2]
    finite = patch[np.isfinite(patch)]
    if finite.size == 0:
        return None, False

    med = float(np.median(finite))
    if calibration is not None:
        return float(calibration.apply(med)), calibration.is_validated
    return med, False
