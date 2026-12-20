"""Anchor-free detection loss with CIoU, objectness BCE, and masked class BCE."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def ciou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Element-wise Complete IoU (CIoU) loss for aligned Nx4 xyxy tensors."""
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(-1)

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    tw = (tx2 - tx1).clamp(min=eps)
    th = (ty2 - ty1).clamp(min=eps)

    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    iw = (ix2 - ix1).clamp(min=0.0)
    ih = (iy2 - iy1).clamp(min=0.0)
    inter = iw * ih

    area_p = pw * ph
    area_t = tw * th
    union = (area_p + area_t - inter).clamp(min=eps)
    iou = inter / union

    # Center distance squared
    pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    tcx, tcy = (tx1 + tx2) * 0.5, (ty1 + ty2) * 0.5
    rho2 = (pcx - tcx) ** 2 + (pcy - tcy) ** 2

    # Enclosing box diagonal squared
    ex1 = torch.minimum(px1, tx1)
    ey1 = torch.minimum(py1, ty1)
    ex2 = torch.maximum(px2, tx2)
    ey2 = torch.maximum(py2, ty2)
    c2 = ((ex2 - ex1) ** 2 + (ey2 - ey1) ** 2).clamp(min=eps)

    # Aspect ratio consistency
    v = (4.0 / (math.pi ** 2)) * (torch.atan(tw / th) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)

    ciou = iou - (rho2 / c2) - alpha * v
    return (1.0 - ciou).clamp(min=0.0, max=2.0)


class RearVisionLoss(nn.Module):
    """Multi-scale anchor-free detection loss with missing-class loss masking.

    Assigns each ground-truth box to the scale best matching its max(w, h)
    and sets the center cell as positive. Missing classes (where `class_mask==0`)
    are strictly masked out of the classification loss.
    """

    STRIDES: tuple[int, int, int] = (8, 16, 32)
    # Approximate max(w, h) thresholds in pixels at 320x320 input
    SCALE_RANGES: tuple[tuple[float, float], ...] = (
        (0.0, 48.0),
        (48.0, 112.0),
        (112.0, float("inf")),
    )

    def __init__(
        self,
        num_classes: int = 11,
        box_weight: float = 5.0,
        obj_weight: float = 1.0,
        cls_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.box_weight = box_weight
        self.obj_weight = obj_weight
        self.cls_weight = cls_weight

    def _pick_scale(self, max_side: float) -> int:
        for idx, (lo, hi) in enumerate(self.SCALE_RANGES):
            if lo <= max_side < hi:
                return idx
        return len(self.STRIDES) - 1

    def forward(
        self,
        outputs: list[tuple[torch.Tensor, torch.Tensor]],
        target_boxes: list[torch.Tensor],
        target_labels: list[torch.Tensor],
        class_masks: torch.Tensor,
        img_size: tuple[int, int] = (320, 320),
    ) -> dict[str, torch.Tensor]:
        """Compute total and component losses.

        Args:
            outputs: List of (box_obj, cls_logits) per FPN scale.
            target_boxes: Length-B list of (M_i, 4) xyxy tensors in input pixel coords.
            target_labels: Length-B list of (M_i,) int64 class ID tensors.
            class_masks: (B, num_classes) float32 binary mask (1=present, 0=missing).
            img_size: (W, H) of the network input image.
        """
        device = outputs[0][0].device
        bsz = outputs[0][0].shape[0]
        img_w, img_h = img_size

        total_box = torch.zeros((), device=device)
        total_obj_pos = torch.zeros((), device=device)
        total_obj_neg = torch.zeros((), device=device)
        total_cls = torch.zeros((), device=device)
        num_pos = 0
        num_obj_pos_scales = 0
        num_scales = len(self.STRIDES)

        for s_idx, ((box_obj, cls_logits), stride) in enumerate(zip(outputs, self.STRIDES)):
            _, _, gh, gw = box_obj.shape
            obj_target = torch.zeros((bsz, gh, gw), device=device, dtype=box_obj.dtype)
            pos_mask = torch.zeros((bsz, gh, gw), device=device, dtype=torch.bool)
            gt_xyxy_grid = torch.zeros((bsz, gh, gw, 4), device=device, dtype=box_obj.dtype)
            cls_target = torch.zeros((bsz, gh, gw, self.num_classes), device=device, dtype=cls_logits.dtype)

            for b in range(bsz):
                boxes = target_boxes[b].to(device=device, dtype=box_obj.dtype)
                labels = target_labels[b].to(device=device, dtype=torch.long)
                for box, label in zip(boxes, labels):
                    x1, y1, x2, y2 = box.tolist()
                    bw = max(1.0, x2 - x1)
                    bh = max(1.0, y2 - y1)
                    if self._pick_scale(max(bw, bh)) != s_idx:
                        continue
                    cx = 0.5 * (x1 + x2)
                    cy = 0.5 * (y1 + y2)
                    gcx = int(min(max(cx / stride, 0.0), gw - 1))
                    gcy = int(min(max(cy / stride, 0.0), gh - 1))
                    # Assign center cell (plus 3x3 neighborhood when box is >= 2 strides wide/tall)
                    rx = 1 if bw >= 2.0 * stride else 0
                    ry = 1 if bh >= 2.0 * stride else 0
                    gt_t = torch.tensor([x1, y1, x2, y2], device=device, dtype=box_obj.dtype)
                    for gy in range(max(0, gcy - ry), min(gh, gcy + ry + 1)):
                        for gx in range(max(0, gcx - rx), min(gw, gcx + rx + 1)):
                            obj_target[b, gy, gx] = 1.0
                            pos_mask[b, gy, gx] = True
                            gt_xyxy_grid[b, gy, gx] = gt_t
                            cls_target[b, gy, gx, label] = 1.0

            # Balanced objectness BCE (bounded ~0..5, prevents FP16 GradScaler overflow)
            obj_logits = box_obj[:, 4]  # (B, H, W)
            neg_mask = ~pos_mask
            if pos_mask.any():
                total_obj_pos = total_obj_pos + F.binary_cross_entropy_with_logits(
                    obj_logits[pos_mask], obj_target[pos_mask], reduction="mean"
                )
                num_obj_pos_scales += 1
            if neg_mask.any():
                total_obj_neg = total_obj_neg + F.binary_cross_entropy_with_logits(
                    obj_logits[neg_mask], obj_target[neg_mask], reduction="mean"
                )

            # Box & classification losses on positive cells only
            if pos_mask.any():
                b_idx, y_idx, x_idx = pos_mask.nonzero(as_tuple=True)
                pred_bo = box_obj[b_idx, :, y_idx, x_idx]  # (P, 5)
                fx = x_idx.to(pred_bo.dtype)
                fy = y_idx.to(pred_bo.dtype)
                pcx = (fx + torch.sigmoid(pred_bo[:, 0])) * stride
                pcy = (fy + torch.sigmoid(pred_bo[:, 1])) * stride
                # Do NOT clamp pred_xyxy inside the loss (clamping kills gradients at 0/img_size!)
                raw_tw = pred_bo[:, 2].clamp(-4.0, 4.0)
                raw_th = pred_bo[:, 3].clamp(-4.0, 4.0)
                pbw = torch.exp(raw_tw) * stride
                pbh = torch.exp(raw_th) * stride
                pred_xyxy = torch.stack(
                    [
                        pcx - 0.5 * pbw,
                        pcy - 0.5 * pbh,
                        pcx + 0.5 * pbw,
                        pcy + 0.5 * pbh,
                    ],
                    dim=-1,
                )
                tgt_xyxy = gt_xyxy_grid[b_idx, y_idx, x_idx]
                tgt_w = (tgt_xyxy[:, 2] - tgt_xyxy[:, 0]).clamp(min=1.0)
                tgt_h = (tgt_xyxy[:, 3] - tgt_xyxy[:, 1]).clamp(min=1.0)
                tgt_tw = torch.log((tgt_w / stride).clamp(min=1e-2)).clamp(-4.0, 4.0)
                tgt_th = torch.log((tgt_h / stride).clamp(min=1e-2)).clamp(-4.0, 4.0)
                wh_l1 = F.smooth_l1_loss(raw_tw, tgt_tw, reduction="sum") + F.smooth_l1_loss(
                    raw_th, tgt_th, reduction="sum"
                )
                total_box = total_box + ciou_loss(pred_xyxy, tgt_xyxy).sum() + 0.25 * wh_l1

                pred_cls = cls_logits[b_idx, :, y_idx, x_idx]  # (P, C)
                tgt_cls = cls_target[b_idx, y_idx, x_idx]      # (P, C)
                sample_mask = class_masks[b_idx].to(device=device, dtype=pred_cls.dtype)  # (P, C)
                bce_cls = F.binary_cross_entropy_with_logits(pred_cls, tgt_cls, reduction="none")
                masked_cls = bce_cls * sample_mask
                denom = sample_mask.sum().clamp(min=1.0)
                total_cls = total_cls + (masked_cls.sum() / denom) * pred_cls.shape[0]

                num_pos += int(b_idx.numel())

        norm = float(max(num_pos, 1))
        box_loss = total_box / norm
        obj_pos = total_obj_pos / float(max(num_obj_pos_scales, 1))
        obj_neg = total_obj_neg / float(max(num_scales, 1))
        # Strongly penalize background false positives (neg cells vastly outnumber pos cells)
        obj_loss = obj_pos + 12.0 * obj_neg
        cls_loss = total_cls / norm

        loss = self.box_weight * box_loss + self.obj_weight * obj_loss + self.cls_weight * cls_loss
        return {
            "loss": loss,
            "box_loss": box_loss.detach(),
            "obj_loss": obj_loss.detach(),
            "cls_loss": cls_loss.detach(),
            "num_pos": torch.tensor(num_pos, device=device),
        }
