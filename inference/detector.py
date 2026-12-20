"""Unified detector wrapper around RearVisionNet-S (swappable via BaseDetector)."""

from __future__ import annotations

from typing import Optional

import torch

from core.config import TaxonomyConfig, load_taxonomy
from core.types import BaseDetector, Detection, FramePacket
from models.rearvision_net import RearVisionNet
from perception.preprocessing import bgr_to_tensor_array, letterbox, unscale_boxes_from_letterbox


class RearVisionDetector(BaseDetector):
    """Runs letterbox preprocessing, RearVisionNet inference, and box unscaling."""

    def __init__(
        self,
        model: Optional[RearVisionNet] = None,
        taxonomy: Optional[TaxonomyConfig] = None,
        input_size: tuple[int, int] = (320, 320),
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        self.model = (
            model if model is not None else RearVisionNet(num_classes=self.taxonomy.num_classes)
        ).to(self.device)
        self.model.eval()
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, frame: FramePacket) -> list[Detection]:
        lb = letterbox(frame.image_bgr, target_size=self.input_size)
        arr = bgr_to_tensor_array(lb.image)
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        preds = self.model.predict(
            tensor,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )[0]

        if preds["boxes"].numel() == 0:
            return []

        boxes_orig = unscale_boxes_from_letterbox(preds["boxes"].cpu().numpy(), lb)
        scores = preds["scores"].cpu().numpy()
        class_ids = preds["class_ids"].cpu().numpy()

        detections: list[Detection] = []
        for box, score, cid_raw in zip(boxes_orig, scores, class_ids):
            cid = int(cid_raw)
            detections.append(
                Detection(
                    bbox_xyxy=tuple(float(v) for v in box),
                    class_id=cid,
                    class_name=self.taxonomy.id_to_name.get(cid, f"class_{cid}"),
                    confidence=float(score),
                )
            )
        return detections
