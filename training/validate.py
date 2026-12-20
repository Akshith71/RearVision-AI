"""Validation runner computing detection metrics for RearVisionNet checkpoints."""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from core.config import load_yaml
from data_pipeline.converters import load_manifest
from data_pipeline.dataset import RearVisionDataset, rearvision_collate_fn
from models.rearvision_net import RearVisionNet
from training.metrics import DetectionMetrics, evaluate_detections
from training.train import load_checkpoint


@torch.no_grad()
def run_validation(
    model: RearVisionNet,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 11,
    conf_threshold: float = 0.01,
    iou_threshold: float = 0.45,
) -> DetectionMetrics:
    model.eval()
    preds_all: list[dict[str, np.ndarray]] = []
    gts_all: list[dict[str, np.ndarray]] = []
    max_score = 0.0
    total_preds = 0

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        outputs = model.predict(images, conf_threshold=conf_threshold, iou_threshold=iou_threshold)
        for pred, gt_boxes, gt_labels in zip(outputs, batch["boxes"], batch["labels"]):
            scores_np = pred["scores"].cpu().numpy()
            if scores_np.size > 0:
                max_score = max(max_score, float(scores_np.max()))
                total_preds += int(scores_np.size)
            preds_all.append(
                {
                    "boxes": pred["boxes"].cpu().numpy(),
                    "scores": scores_np,
                    "class_ids": pred["class_ids"].cpu().numpy(),
                }
            )
            gts_all.append(
                {
                    "boxes": gt_boxes.cpu().numpy(),
                    "class_ids": gt_labels.cpu().numpy(),
                }
            )

    print(f"Val diagnostics: total_preds={total_preds} | max_pred_score={max_score:.4f} (conf_thr={conf_threshold})")
    return evaluate_detections(preds_all, gts_all, num_classes=num_classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a RearVisionNet checkpoint.")
    parser.add_argument("--config", type=str, default="configs/train_baseline.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_sz = int(cfg.get("img_size", 320))
    num_classes = int(cfg.get("num_classes", 11))

    val_records = load_manifest(cfg["val_manifest"])
    val_ds = RearVisionDataset(val_records, num_classes=num_classes, image_size=(img_sz, img_sz))
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 2)),
        collate_fn=rearvision_collate_fn,
    )

    model = RearVisionNet(num_classes=num_classes, fpn_channels=int(cfg.get("fpn_channels", 96))).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    metrics = run_validation(model, val_loader, device, num_classes=num_classes)
    print(
        f"Precision={metrics.precision:.4f} | Recall={metrics.recall:.4f} | "
        f"F1={metrics.f1:.4f} | mAP@0.5={metrics.map50:.4f} | mAP@0.5:0.95={metrics.map50_95:.4f}"
    )


if __name__ == "__main__":
    main()
