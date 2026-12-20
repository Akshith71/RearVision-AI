"""IoU computation and Hungarian detection-to-track association."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_xyxy(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
) -> np.ndarray:
    """Pairwise IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]

    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0.0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0.0, None
    )
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0.0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0.0, None
    )
    union = np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-6, None)
    return (inter / union).astype(np.float32)


@dataclass(frozen=True)
class AssociationResult:
    matches: list[tuple[int, int]]  # (track_idx, det_idx)
    unmatched_tracks: list[int]
    unmatched_detections: list[int]


def associate_detections_to_tracks(
    track_boxes: Sequence[tuple[float, float, float, float]],
    track_classes: Sequence[int],
    det_boxes: Sequence[tuple[float, float, float, float]],
    det_classes: Sequence[int],
    iou_threshold: float = 0.25,
    match_same_class_only: bool = True,
) -> AssociationResult:
    """Match predicted track boxes to current detections using Hungarian assignment."""
    n_tracks = len(track_boxes)
    n_dets = len(det_boxes)

    if n_tracks == 0:
        return AssociationResult([], [], list(range(n_dets)))
    if n_dets == 0:
        return AssociationResult([], list(range(n_tracks)), [])

    t_arr = np.asarray(track_boxes, dtype=np.float32)
    d_arr = np.asarray(det_boxes, dtype=np.float32)
    iou_mat = compute_iou_xyxy(t_arr, d_arr)

    if match_same_class_only:
        for ti in range(n_tracks):
            for di in range(n_dets):
                if track_classes[ti] != det_classes[di]:
                    iou_mat[ti, di] = 0.0

    cost = 1.0 - iou_mat
    row_ind, col_ind = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_t: set[int] = set()
    matched_d: set[int] = set()

    for ti, di in zip(row_ind.tolist(), col_ind.tolist()):
        if iou_mat[ti, di] >= iou_threshold:
            matches.append((ti, di))
            matched_t.add(ti)
            matched_d.add(di)

    unmatched_tracks = [i for i in range(n_tracks) if i not in matched_t]
    unmatched_dets = [i for i in range(n_dets) if i not in matched_d]
    return AssociationResult(matches, unmatched_tracks, unmatched_dets)
