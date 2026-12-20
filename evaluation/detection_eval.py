"""Step 5 — Confidence threshold sweep & precision/recall diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.rearvision_net import RearVisionNet
from training.metrics import DetectionMetrics, evaluate_detections

DEFAULT_CONF_THRESHOLDS: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50, 0.65, 0.75)


@dataclass(frozen=True)
class ThresholdEvalRow:
    conf_threshold: float
    total_preds: int
    metrics: DetectionMetrics


@torch.no_grad()
def sweep_confidence_thresholds(
    model: RearVisionNet,
    loader: DataLoader,
    device: torch.device,
    thresholds: Sequence[float] = DEFAULT_CONF_THRESHOLDS,
    num_classes: int = 11,
    iou_threshold: float = 0.45,
) -> list[ThresholdEvalRow]:
    """Evaluate a model once at the lowest threshold, then filter for each cutoff."""
    model.eval()
    min_thr = float(min(thresholds))
    raw_preds: list[dict[str, np.ndarray]] = []
    gts_all: list[dict[str, np.ndarray]] = []

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        outputs = model.predict(images, conf_threshold=min_thr, iou_threshold=iou_threshold)
        for pred, gt_boxes, gt_labels in zip(outputs, batch["boxes"], batch["labels"]):
            raw_preds.append(
                {
                    "boxes": pred["boxes"].cpu().numpy(),
                    "scores": pred["scores"].cpu().numpy(),
                    "class_ids": pred["class_ids"].cpu().numpy(),
                }
            )
            gts_all.append(
                {
                    "boxes": gt_boxes.cpu().numpy(),
                    "class_ids": gt_labels.cpu().numpy(),
                }
            )

    rows: list[ThresholdEvalRow] = []
    for thr in sorted(thresholds):
        filtered_preds: list[dict[str, np.ndarray]] = []
        total_preds = 0
        for p in raw_preds:
            mask = p["scores"] >= thr
            total_preds += int(mask.sum())
            filtered_preds.append(
                {
                    "boxes": p["boxes"][mask],
                    "scores": p["scores"][mask],
                    "class_ids": p["class_ids"][mask],
                }
            )
        metrics = evaluate_detections(filtered_preds, gts_all, num_classes=num_classes)
        rows.append(ThresholdEvalRow(conf_threshold=float(thr), total_preds=total_preds, metrics=metrics))
    return rows


def format_threshold_sweep(rows: Sequence[ThresholdEvalRow]) -> str:
    """Format confidence threshold sweep as a clean Markdown/console table."""
    lines = [
        f"{'Conf':>6} | {'Preds':>7} | {'Precision':>9} | {'Recall':>8} | {'F1':>8} | {'mAP@0.5':>8} | {'mAP@.5:.95':>10}",
        "-" * 74,
    ]
    for r in rows:
        m = r.metrics
        note = "  (recall collapsed)" if (m.precision >= 0.50 and m.recall < 0.05) else ""
        lines.append(
            f"{r.conf_threshold:6.2f} | {r.total_preds:7d} | "
            f"{m.precision * 100:8.2f}% | {m.recall * 100:7.2f}% | "
            f"{m.f1 * 100:7.2f}% | {m.map50 * 100:7.2f}% | {m.map50_95 * 100:9.2f}%{note}"
        )
    return "\n".join(lines)
