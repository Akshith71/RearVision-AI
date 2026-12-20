"""Tests for Step 1 dataset audit/contact sheet and Step 5 confidence sweep."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from core.types import AnnotationBox, DatasetSampleRecord
from data_pipeline.audit import audit_records, build_contact_sheet, format_audit_report
from data_pipeline.dataset import RearVisionDataset, rearvision_collate_fn
from evaluation.detection_eval import format_threshold_sweep, sweep_confidence_thresholds
from models.rearvision_net import RearVisionNet


def test_audit_detects_issues_and_builds_contact_sheet(tmp_path: Path):
    img_path = tmp_path / "img1.jpg"
    cv2.imwrite(str(img_path), np.full((240, 320, 3), 50, dtype=np.uint8))

    rec_good = DatasetSampleRecord(
        image_id="good",
        image_path=str(img_path),
        width=320,
        height=240,
        session_id="s1",
        dataset_name="bdd100k",
        boxes=[
            AnnotationBox((20.0, 40.0, 120.0, 160.0), 1, "Car", "car"),
            AnnotationBox((0.1, 0.2, 0.5, 0.8), 0, "Person", "pedestrian"),  # suspected normalized
            AnnotationBox((200.0, 40.0, 350.0, 160.0), 1, "Car", "car"),   # out of bounds
        ],
        present_classes=(0, 1),
        missing_classes=tuple(i for i in range(2, 11)),
    )
    rec_missing = DatasetSampleRecord(
        image_id="missing",
        image_path=str(tmp_path / "does_not_exist.jpg"),
        width=640,
        height=480,
        session_id="s2",
        dataset_name="bdd100k",
        boxes=[],
        present_classes=(0, 1),
        missing_classes=tuple(i for i in range(2, 11)),
    )

    report = audit_records([rec_good, rec_missing], num_classes=11, min_class_boxes=5)
    assert report.num_records == 2
    assert report.missing_image_files == 1
    assert report.empty_images == 1
    assert report.possibly_normalized_boxes == 1
    assert report.out_of_bounds_boxes == 1
    assert 6 in report.underrepresented_classes
    text = format_audit_report(report)
    assert "UNDERREPRESENTED" in text

    sheet = build_contact_sheet([rec_good], tmp_path / "sheet.jpg", max_samples=4, cols=2)
    assert sheet.exists() and sheet.stat().st_size > 0


def test_confidence_threshold_sweep_runs_and_formats(tmp_path: Path):
    img_path = tmp_path / "val.jpg"
    cv2.imwrite(str(img_path), np.full((320, 320, 3), 90, dtype=np.uint8))
    rec = DatasetSampleRecord(
        image_id="v1",
        image_path=str(img_path),
        width=320,
        height=320,
        session_id="sv1",
        dataset_name="bdd100k",
        boxes=[AnnotationBox((60.0, 60.0, 160.0, 160.0), 1, "Car", "car")],
        present_classes=(1,),
        missing_classes=tuple(i for i in range(11) if i != 1),
    )
    ds = RearVisionDataset([rec], num_classes=11, image_size=(320, 320))
    loader = DataLoader(ds, batch_size=1, collate_fn=rearvision_collate_fn)
    model = RearVisionNet(num_classes=11)

    rows = sweep_confidence_thresholds(model, loader, torch.device("cpu"), thresholds=(0.15, 0.50, 0.75))
    assert [r.conf_threshold for r in rows] == [0.15, 0.50, 0.75]
    assert rows[0].total_preds >= rows[1].total_preds >= rows[2].total_preds
    table = format_threshold_sweep(rows)
    assert "Precision" in table and "Recall" in table
