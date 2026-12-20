"""RearVisionNet-S: Custom lightweight CNN object detector (random init only)."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.backbone import RearVisionBackbone
from models.detection_head import DecoupledAnchorFreeHead, postprocess_predictions
from models.neck import RearVisionNeck


class RearVisionNet(nn.Module):
    """Custom anchor-free multi-scale object detector (~1.15M params at 11 classes).

    Strictly initialized from random weights — never uses pretrained YOLO weights.
    """

    def __init__(self, num_classes: int = 11, fpn_channels: int = 96) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.fpn_channels = fpn_channels
        self.backbone = RearVisionBackbone()
        self.neck = RearVisionNeck(fpn_channels=fpn_channels)
        self.head = DecoupledAnchorFreeHead(in_channels=fpn_channels, num_classes=num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None and m not in (
                    head.box_obj_pred for head in self.head.heads
                ) and m not in (head.cls_pred for head in self.head.heads):
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck(c3, c4, c5)
        return self.head((p3, p4, p5))

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
    ) -> list[dict[str, torch.Tensor]]:
        """Run inference, decode multi-scale predictions, and apply class-aware NMS."""
        self.eval()
        _, _, h, w = x.shape
        raw = self.forward(x)
        boxes, obj_probs, cls_probs = self.head.decode(raw, img_size=(w, h))
        return postprocess_predictions(
            boxes,
            obj_probs,
            cls_probs,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
