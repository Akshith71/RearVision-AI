"""Swappable Ultralytics detector backend (YOLO11n / YOLO26n) via BaseDetector.

Note: Ultralytics models are licensed under AGPL-3.0 by default unless a
commercial license is obtained. Use strictly for benchmarking / non-commercial
research unless appropriately licensed.
"""

from __future__ import annotations

from typing import Optional

from core.config import TaxonomyConfig, load_taxonomy
from core.types import BaseDetector, Detection, FramePacket


class UltralyticsDetector(BaseDetector):
    """Wraps an Ultralytics YOLO model (e.g. yolo26n.pt, yolo11n.pt, or custom best.pt)."""

    def __init__(
        self,
        weights: str = "yolo26n.pt",
        taxonomy: Optional[TaxonomyConfig] = None,
        imgsz: int = 320,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: str | int | None = None,
        class_id_map: Optional[dict[int, int]] = None,
        min_box_height_px: float = 0.0,
        agnostic_nms: bool = False,
        model_override: object | None = None,
    ) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.class_id_map = class_id_map
        self.min_box_height_px = min_box_height_px
        self.agnostic_nms = agnostic_nms

        if model_override is not None:
            self.model = model_override
        else:
            from ultralytics import YOLO  # lazy import keeps core deps lightweight

            self.model = YOLO(weights)

    def detect(self, frame: FramePacket) -> list[Detection]:
        kwargs: dict[str, object] = {
            "imgsz": self.imgsz,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "agnostic_nms": self.agnostic_nms,
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device

        res = self.model.predict(frame.image_bgr, **kwargs)[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        detections: list[Detection] = []
        for box, score, raw_cid in zip(xyxy, confs, clss):
            box_h = float(box[3]) - float(box[1])
            if self.min_box_height_px > 0.0 and box_h < self.min_box_height_px:
                continue
            raw_id = int(raw_cid)
            if self.class_id_map is not None:
                if raw_id not in self.class_id_map:
                    continue
                cid = self.class_id_map[raw_id]
            else:
                cid = raw_id
            detections.append(
                Detection(
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    class_id=cid,
                    class_name=self.taxonomy.id_to_name.get(cid, f"class_{cid}"),
                    confidence=float(score),
                )
            )
        return detections
