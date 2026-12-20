"""Geometric monocular distance estimation with propagated uncertainty (Branch A).

Uses the pinhole approximation:
    Z = (f_y * H) / h

IMPORTANT: This estimate is an approximation based on class height priors and
MUST NOT be presented as ground-truth metric depth without calibration validation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from core.config import TaxonomyConfig, load_taxonomy
from core.types import BaseDistanceEstimator, DistanceEstimate, FramePacket, TrackState
from perception.calibration import CameraCalibration, default_pinhole_calibration


@dataclass(frozen=True)
class DistanceErrorMetrics:
    count: int
    mae_m: float
    rmse_m: float
    mean_abs_rel_error: float
    bucket_mae_m: dict[str, Optional[float]]


class GeometricDistanceEstimator(BaseDistanceEstimator):
    """Estimates approximate distance + uncertainty per track using pinhole geometry."""

    def __init__(
        self,
        calibration: Optional[CameraCalibration] = None,
        taxonomy: Optional[TaxonomyConfig] = None,
        bbox_height_sigma_px: float = 4.0,
        min_bbox_height_px: float = 8.0,
        max_distance_m: float = 80.0,
        is_metric_validated: bool = False,
    ) -> None:
        self.calibration = calibration if calibration is not None else default_pinhole_calibration()
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        self.bbox_height_sigma_px = bbox_height_sigma_px
        self.min_bbox_height_px = min_bbox_height_px
        self.max_distance_m = max_distance_m
        self.is_metric_validated = is_metric_validated

    def estimate_single(
        self,
        track: TrackState,
        frame_width: int,
        frame_height: int,
    ) -> DistanceEstimate:
        spec = self.taxonomy.classes.get(track.class_id)
        x1, y1, x2, y2 = track.bbox_xyxy
        h_px = y2 - y1

        if spec is None or h_px < self.min_bbox_height_px:
            return DistanceEstimate(
                track_id=track.track_id,
                distance_m=None,
                uncertainty_m=None,
                method="unavailable",
                is_metric_validated=False,
            )

        # Account for potential scaling between frame size and calibration resolution
        scale_y = frame_height / max(self.calibration.height, 1)
        fy_eff = self.calibration.fy * scale_y

        distance_m = (fy_eff * spec.approx_height_m) / h_px
        distance_m = float(min(max(distance_m, 0.3), self.max_distance_m))

        # Relative uncertainty propagation: sqrt((sigma_H/H)^2 + (sigma_h/h)^2)
        rel_h_prior = spec.height_uncertainty_m / max(spec.approx_height_m, 1e-3)
        rel_bbox = self.bbox_height_sigma_px / max(h_px, 1.0)

        # Inflate uncertainty if box touches frame boundary (likely truncated/partially occluded)
        border_margin = 4.0
        is_truncated = (
            x1 <= border_margin
            or y1 <= border_margin
            or x2 >= frame_width - border_margin
            or y2 >= frame_height - border_margin
        )
        trunc_factor = 1.5 if is_truncated else 1.0
        conf_factor = 1.0 + max(0.0, 1.0 - track.confidence) * 0.5

        rel_unc = math.sqrt(rel_h_prior ** 2 + rel_bbox ** 2) * trunc_factor * conf_factor
        uncertainty_m = float(distance_m * rel_unc)

        return DistanceEstimate(
            track_id=track.track_id,
            distance_m=distance_m,
            uncertainty_m=uncertainty_m,
            method="geometric",
            is_metric_validated=self.is_metric_validated and self.calibration.is_calibrated,
        )

    def estimate(
        self,
        frame: FramePacket,
        tracks: Sequence[TrackState],
    ) -> dict[int, DistanceEstimate]:
        h, w = frame.image_bgr.shape[:2]
        return {trk.track_id: self.estimate_single(trk, w, h) for trk in tracks}


def evaluate_distance_errors(
    pred_distances_m: Sequence[float],
    gt_distances_m: Sequence[float],
) -> DistanceErrorMetrics:
    """Compute MAE, RMSE, mean absolute relative error, and range-bucket MAE."""
    if len(pred_distances_m) != len(gt_distances_m) or len(pred_distances_m) == 0:
        raise ValueError("pred_distances_m and gt_distances_m must be non-empty and equal length.")

    preds = np.asarray(pred_distances_m, dtype=np.float64)
    gts = np.asarray(gt_distances_m, dtype=np.float64)
    abs_err = np.abs(preds - gts)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((preds - gts) ** 2)))
    rel_err = float(np.mean(abs_err / np.clip(gts, 1e-3, None)))

    buckets: dict[str, Optional[float]] = {}
    for label, lo, hi in (("0-5m", 0.0, 5.0), ("5-15m", 5.0, 15.0), ("15m+", 15.0, float("inf"))):
        mask = (gts >= lo) & (gts < hi)
        buckets[label] = float(np.mean(abs_err[mask])) if np.any(mask) else None

    return DistanceErrorMetrics(
        count=int(len(gts)),
        mae_m=mae,
        rmse_m=rmse,
        mean_abs_rel_error=rel_err,
        bucket_mae_m=buckets,
    )
