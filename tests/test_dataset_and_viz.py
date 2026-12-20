"""Tests for letterbox preprocessing, PyTorch Dataset/DataLoader, and visualization."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from core.types import AnnotationBox, DatasetSampleRecord
from data_pipeline.dataset import RearVisionDataset, rearvision_collate_fn
from data_pipeline.visualize import save_sample_visualization
from perception.preprocessing import letterbox, scale_boxes_to_letterbox, unscale_boxes_from_letterbox


def test_letterbox_box_roundtrip():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    lb = letterbox(img, target_size=(320, 320))
    assert lb.image.shape == (320, 320, 3)

    orig_boxes = np.array([[100.0, 200.0, 500.0, 600.0]], dtype=np.float32)
    scaled = scale_boxes_to_letterbox(orig_boxes, lb)
    recovered = unscale_boxes_from_letterbox(scaled, lb)
    assert np.allclose(orig_boxes, recovered, atol=1e-2)


def test_dataset_dataloader_and_visualization(tmp_path: Path):
    img_path = tmp_path / "sample.jpg"
    img = np.full((480, 640, 3), 40, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)

    rec = DatasetSampleRecord(
        image_id="sample_001",
        image_path=str(img_path),
        width=640,
        height=480,
        session_id="sess_01",
        dataset_name="bdd100k",
        boxes=[
            AnnotationBox((120.0, 150.0, 240.0, 420.0), 0, "Person", "pedestrian"),
            AnnotationBox((360.0, 200.0, 580.0, 390.0), 1, "Car", "car"),
        ],
        present_classes=(0, 1, 2, 3, 4, 5, 9, 10),
        missing_classes=(6, 7, 8),
    )

    ds = RearVisionDataset([rec], num_classes=11, image_size=(320, 320))
    loader = DataLoader(ds, batch_size=1, collate_fn=rearvision_collate_fn)
    batch = next(iter(loader))

    assert batch["images"].shape == (1, 3, 320, 320)
    assert batch["images"].dtype == torch.float32
    assert batch["boxes"][0].shape == (2, 4)
    assert batch["labels"][0].tolist() == [0, 1]
    assert batch["class_masks"].shape == (1, 11)
    assert batch["class_masks"][0, 6].item() == 0.0

    out_viz = save_sample_visualization(rec, tmp_path / "viz.png")
    assert out_viz.exists()
    assert out_viz.stat().st_size > 0
