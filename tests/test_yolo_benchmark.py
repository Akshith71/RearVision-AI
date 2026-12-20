"""Tests for UltralyticsDetector wrapper and YOLO manifest exporter."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml

from core.types import AnnotationBox, DatasetSampleRecord, FramePacket
from data_pipeline.yolo_export import export_split_to_yolo
from inference.yolo_detector import UltralyticsDetector


class _FakeBoxes:
    def __init__(self) -> None:
        self.xyxy = torch.tensor([[10.0, 20.0, 110.0, 220.0], [50.0, 60.0, 150.0, 160.0]])
        self.conf = torch.tensor([0.91, 0.77])
        self.cls = torch.tensor([2, 99])  # 2 -> car (mapped), 99 -> ignored

    def __len__(self) -> int:
        return 2


class _FakeYOLO:
    def predict(self, img, **kwargs):
        return [SimpleNamespace(boxes=_FakeBoxes())]


def test_ultralytics_detector_maps_and_filters_classes():
    det = UltralyticsDetector(
        model_override=_FakeYOLO(),
        class_id_map={2: 1},  # COCO car (2) -> RearVision Car (1)
    )
    frame = FramePacket(0, 0.0, np.zeros((480, 640, 3), dtype=np.uint8), mode="driving")
    out = det.detect(frame)
    assert len(out) == 1
    assert out[0].class_id == 1
    assert out[0].class_name == "Car"
    assert abs(out[0].confidence - 0.91) < 1e-5


def test_export_split_to_yolo_writes_valid_labels_and_yaml(tmp_path: Path):
    img_path = tmp_path / "src_img.jpg"
    cv2.imwrite(str(img_path), np.zeros((200, 400, 3), dtype=np.uint8))

    rec = DatasetSampleRecord(
        image_id="src_img",
        image_path=str(img_path),
        width=400,
        height=200,
        session_id="s1",
        dataset_name="bdd100k",
        boxes=[AnnotationBox((100.0, 50.0, 300.0, 150.0), 1, "Car", "car")],
        present_classes=(1,),
        missing_classes=tuple(i for i in range(11) if i != 1),
    )

    yaml_path = export_split_to_yolo([rec], [rec], tmp_path / "yolo_ds")
    assert yaml_path.exists()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["nc"] == 11
    assert cfg["names"][1] == "Car"

    lbl = (tmp_path / "yolo_ds" / "labels" / "train" / "src_img.txt").read_text(encoding="utf-8").strip()
    parts = lbl.split()
    assert parts[0] == "1"
    # cx=200/400=0.5, cy=100/200=0.5, w=200/400=0.5, h=100/200=0.5
    assert all(abs(float(p) - 0.5) < 1e-5 for p in parts[1:])
