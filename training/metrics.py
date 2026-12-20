"""Detection evaluation metrics: Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix between (N, 4) and (M, 4) xyxy arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0.0, None) * np.clip(boxes_a[:, 3] - boxes_a[:, 1], 0.0, None)
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0.0, None) * np.clip(boxes_b[:, 3] - boxes_b[:, 1], 0.0, None)
    union = np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-6, None)
    return (inter / union).astype(np.float32)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute exact continuous (VOC2010+) area under the precision envelope."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


@dataclass(frozen=True)
class DetectionMetrics:
    precision: float
    recall: float
    f1: float
    map50: float
    map50_95: float
    per_class_ap50: dict[int, float]


def evaluate_detections(
    predictions: list[dict[str, np.ndarray]],
    ground_truths: list[dict[str, np.ndarray]],
    num_classes: int = 11,
) -> DetectionMetrics:
    """Evaluate predictions against ground truths across IoU thresholds [0.50:0.95].

    Each element in `predictions` has keys: 'boxes' (N,4), 'scores' (N,), 'class_ids' (N,).
    Each element in `ground_truths` has keys: 'boxes' (M,4), 'class_ids' (M,).
    """
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    per_class_ap50: dict[int, float] = {}
    all_aps_by_thresh: list[list[float]] = [[] for _ in iou_thresholds]

    tp50_total = 0
    fp50_total = 0
    gt_total = 0

    for cid in range(num_classes):
        preds_c: list[tuple[int, float, np.ndarray]] = []
        gt_by_img: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((0, 4), dtype=np.float32))
        n_gt_c = 0

        for img_idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
            gt_mask = gt["class_ids"] == cid
            gt_boxes = gt["boxes"][gt_mask]
            gt_by_img[img_idx] = gt_boxes
            n_gt_c += int(gt_boxes.shape[0])

            p_mask = pred["class_ids"] == cid
            for box, score in zip(pred["boxes"][p_mask], pred["scores"][p_mask]):
                preds_c.append((img_idx, float(score), box))

        if n_gt_c == 0:
            continue
        gt_total += n_gt_c
        preds_c.sort(key=lambda item: item[1], reverse=True)

        for t_idx, iou_thr in enumerate(iou_thresholds):
            matched: dict[int, np.ndarray] = {
                img_idx: np.zeros(boxes.shape[0], dtype=bool)
                for img_idx, boxes in gt_by_img.items()
            }
            tp = np.zeros(len(preds_c), dtype=np.float32)
            fp = np.zeros(len(preds_c), dtype=np.float32)

            for p_idx, (img_idx, _, p_box) in enumerate(preds_c):
                gts = gt_by_img[img_idx]
                if gts.shape[0] == 0:
                    fp[p_idx] = 1.0
                    continue
                ious = compute_iou_matrix(p_box[None, :], gts).squeeze(0)
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thr and not matched[img_idx][best_j]:
                    tp[p_idx] = 1.0
                    matched[img_idx][best_j] = True
                else:
                    fp[p_idx] = 1.0

            if len(preds_c) == 0:
                ap = 0.0
            else:
                tp_cum = np.cumsum(tp)
                fp_cum = np.cumsum(fp)
                rec = tp_cum / max(n_gt_c, 1)
                prec = tp_cum / np.clip(tp_cum + fp_cum, 1e-6, None)
                ap = _compute_ap(rec, prec)

            all_aps_by_thresh[t_idx].append(ap)
            if t_idx == 0:
                per_class_ap50[cid] = ap
                tp50_total += int(tp.sum())
                fp50_total += int(fp.sum())

    precision = tp50_total / max(tp50_total + fp50_total, 1)
    recall = tp50_total / max(gt_total, 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map50 = float(np.mean(all_aps_by_thresh[0])) if all_aps_by_thresh[0] else 0.0
    per_thr_maps = [float(np.mean(aps)) for aps in all_aps_by_thresh if aps]
    map50_95 = float(np.mean(per_thr_maps)) if per_thr_maps else 0.0

    return DetectionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        map50=map50,
        map50_95=map50_95,
        per_class_ap50=per_class_ap50,
    )
