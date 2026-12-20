"""Decoupled anchor-free detection head with decoding and class-aware NMS."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.backbone import DWSep3x3


class _ScaleHead(nn.Module):
    """Single FPN scale decoupled head: (box+obj) branch and (class) branch."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.box_obj_stem = DWSep3x3(in_channels, in_channels, stride=1)
        self.box_obj_pred = nn.Conv2d(in_channels, 5, kernel_size=1, stride=1, bias=True)

        self.cls_stem = DWSep3x3(in_channels, in_channels, stride=1)
        self.cls_pred = nn.Conv2d(in_channels, num_classes, kernel_size=1, stride=1, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        box_obj = self.box_obj_pred(self.box_obj_stem(x))
        cls_logits = self.cls_pred(self.cls_stem(x))
        return box_obj, cls_logits


class DecoupledAnchorFreeHead(nn.Module):
    """Three-scale decoupled anchor-free head for strides (8, 16, 32)."""

    STRIDES: tuple[int, int, int] = (8, 16, 32)

    def __init__(self, in_channels: int = 96, num_classes: int = 11) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.heads = nn.ModuleList(
            [_ScaleHead(in_channels, num_classes) for _ in range(len(self.STRIDES))]
        )
        self._init_biases()

    def _init_biases(self, prior_prob: float = 0.01) -> None:
        bias_val = -math.log((1.0 - prior_prob) / prior_prob)
        for head in self.heads:
            nn.init.constant_(head.box_obj_pred.bias[4], bias_val)
            nn.init.constant_(head.cls_pred.bias, bias_val)

    def forward(
        self,
        features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return list of (box_obj, cls_logits) per FPN scale.

        Shapes per scale i:
            box_obj:    (B, 5, H_i, W_i)  -> [tx, ty, tw, th, obj_logit]
            cls_logits: (B, num_classes, H_i, W_i)
        """
        return [head(feat) for head, feat in zip(self.heads, features)]

    def decode(
        self,
        outputs: list[tuple[torch.Tensor, torch.Tensor]],
        img_size: tuple[int, int] = (320, 320),
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode raw multi-scale head outputs to pixel xyxy boxes, obj probs, cls probs.

        Returns:
            boxes_xyxy: (B, N, 4)
            obj_probs:  (B, N)
            cls_probs:  (B, N, num_classes)
        """
        img_w, img_h = img_size
        all_boxes: list[torch.Tensor] = []
        all_obj: list[torch.Tensor] = []
        all_cls: list[torch.Tensor] = []

        for (box_obj, cls_logits), stride in zip(outputs, self.STRIDES):
            bsz, _, gh, gw = box_obj.shape
            device = box_obj.device
            dtype = box_obj.dtype

            gy, gx = torch.meshgrid(
                torch.arange(gh, device=device, dtype=dtype),
                torch.arange(gw, device=device, dtype=dtype),
                indexing="ij",
            )
            grid_x = gx.reshape(1, -1)
            grid_y = gy.reshape(1, -1)

            pred_bo = box_obj.flatten(2).transpose(1, 2)  # (B, HW, 5)
            pred_cls = cls_logits.flatten(2).transpose(1, 2)  # (B, HW, C)

            cx = (grid_x + torch.sigmoid(pred_bo[..., 0])) * stride
            cy = (grid_y + torch.sigmoid(pred_bo[..., 1])) * stride
            # Clamp tw/th to avoid exp overflow in FP16
            bw = torch.exp(pred_bo[..., 2].clamp(-4.0, 4.0)) * stride
            bh = torch.exp(pred_bo[..., 3].clamp(-4.0, 4.0)) * stride

            x1 = (cx - bw * 0.5).clamp(0.0, float(img_w))
            y1 = (cy - bh * 0.5).clamp(0.0, float(img_h))
            x2 = (cx + bw * 0.5).clamp(0.0, float(img_w))
            y2 = (cy + bh * 0.5).clamp(0.0, float(img_h))

            boxes = torch.stack([x1, y1, x2, y2], dim=-1)
            all_boxes.append(boxes)
            all_obj.append(torch.sigmoid(pred_bo[..., 4]))
            all_cls.append(torch.sigmoid(pred_cls))

        return (
            torch.cat(all_boxes, dim=1),
            torch.cat(all_obj, dim=1),
            torch.cat(all_cls, dim=1),
        )


def _pairwise_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0.0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0.0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0.0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0.0)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def nms_single_image(
    boxes_xyxy: torch.Tensor,
    scores: torch.Tensor,
    class_ids: torch.Tensor,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> torch.Tensor:
    """Class-aware greedy NMS returning kept indices (pure PyTorch, CPU/GPU safe)."""
    if boxes_xyxy.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes_xyxy.device)

    max_coord = boxes_xyxy.max().clamp(min=1.0)
    offsets = class_ids.to(boxes_xyxy.dtype) * (max_coord + 1.0)
    shifted = boxes_xyxy + offsets[:, None]

    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0 and len(keep) < max_detections:
        idx = int(order[0].item())
        keep.append(idx)
        if order.numel() == 1:
            break
        ious = _pairwise_iou(shifted[idx : idx + 1], shifted[order[1:]]).squeeze(0)
        order = order[1:][ious <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long, device=boxes_xyxy.device)


def postprocess_predictions(
    boxes_xyxy: torch.Tensor,
    obj_probs: torch.Tensor,
    cls_probs: torch.Tensor,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    max_detections: int = 100,
) -> list[dict[str, torch.Tensor]]:
    """Apply confidence filtering and class-aware NMS per image in a batch."""
    results: list[dict[str, torch.Tensor]] = []
    bsz = boxes_xyxy.shape[0]
    for b in range(bsz):
        cls_scores, cls_ids = cls_probs[b].max(dim=-1)
        scores = obj_probs[b] * cls_scores
        mask = scores >= conf_threshold
        b_boxes = boxes_xyxy[b][mask]
        b_scores = scores[mask]
        b_cls = cls_ids[mask]
        keep = nms_single_image(b_boxes, b_scores, b_cls, iou_threshold, max_detections)
        results.append(
            {
                "boxes": b_boxes[keep],
                "scores": b_scores[keep],
                "class_ids": b_cls[keep],
            }
        )
    return results
