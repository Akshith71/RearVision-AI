"""Tests for annotation conversion, manifest I/O, and leakage-free session splitting."""

import json
from pathlib import Path

import pytest

from core.types import DatasetSampleRecord
from data_pipeline.class_mapper import ClassMapper
from data_pipeline.converters import (
    convert_bdd100k_json,
    convert_coco_json,
    load_manifest,
    save_manifest,
)
from data_pipeline.splitter import split_by_session


def test_convert_bdd100k_and_manifest_roundtrip(tmp_path: Path):
    labels_file = tmp_path / "bdd_labels.json"
    payload = [
        {
            "name": "vidA-0001.jpg",
            "videoName": "vidA",
            "width": 1280,
            "height": 720,
            "labels": [
                {"category": "pedestrian", "box2d": {"x1": 100, "y1": 200, "x2": 180, "y2": 420}},
                {"category": "dog", "box2d": {"x1": 10, "y1": 10, "x2": 50, "y2": 50}},  # unmapped
            ],
        },
        {
            "name": "vidB-0001.jpg",
            "videoName": "vidB",
            "width": 1280,
            "height": 720,
            "labels": [
                {"category": "car", "box2d": {"x1": -20, "y1": 300, "x2": 400, "y2": 600}},
            ],
        },
    ]
    labels_file.write_text(json.dumps(payload), encoding="utf-8")

    mapper = ClassMapper()
    records = convert_bdd100k_json(labels_file, tmp_path / "images", mapper)
    assert len(records) == 2
    assert len(records[0].boxes) == 1
    assert records[0].boxes[0].class_id == 0
    assert records[0].session_id == "vidA"
    # Clipped negative x1 to 0.0
    assert records[1].boxes[0].bbox_xyxy[0] == 0.0

    manifest_path = save_manifest(records, tmp_path / "manifest.json")
    loaded = load_manifest(manifest_path)
    assert loaded == records


def test_convert_coco_license_filter(tmp_path: Path):
    coco_file = tmp_path / "coco.json"
    payload = {
        "categories": [{"id": 1, "name": "person"}, {"id": 18, "name": "dog"}],
        "images": [
            {"id": 1, "file_name": "s1/img1.jpg", "width": 640, "height": 480, "license": 1},  # NC
            {"id": 2, "file_name": "s2/img2.jpg", "width": 640, "height": 480, "license": 4},  # CC BY
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 100, 200], "iscrowd": 0},
            {"id": 11, "image_id": 2, "category_id": 18, "bbox": [50, 60, 80, 90], "iscrowd": 0},
        ],
    }
    coco_file.write_text(json.dumps(payload), encoding="utf-8")

    mapper = ClassMapper()
    all_recs = convert_coco_json(coco_file, tmp_path, mapper, allow_non_commercial_licenses=True)
    assert len(all_recs) == 2

    comm_recs = convert_coco_json(coco_file, tmp_path, mapper, allow_non_commercial_licenses=False)
    assert len(comm_recs) == 1
    assert comm_recs[0].image_id == "2"
    assert comm_recs[0].boxes[0].class_id == 6  # Dog


def _dummy_record(img_id: str, session_id: str) -> DatasetSampleRecord:
    return DatasetSampleRecord(
        image_id=img_id,
        image_path=f"dummy/{img_id}.jpg",
        width=640,
        height=480,
        session_id=session_id,
        dataset_name="custom_rearview",
        boxes=[],
        present_classes=tuple(range(11)),
        missing_classes=(),
    )


def test_split_by_session_no_leakage():
    records = [_dummy_record(f"s{s}_f{f}", f"session_{s}") for s in range(10) for f in range(4)]
    splits = split_by_session(records, 0.70, 0.15, 0.15, seed=42)
    splits.verify_no_leakage()
    summary = splits.summary()
    assert summary["train"]["sessions"] >= 1
    assert summary["val"]["sessions"] >= 1
    assert summary["test"]["sessions"] >= 1
    assert summary["train"]["images"] + summary["val"]["images"] + summary["test"]["images"] == 40


def test_split_by_session_rejects_fewer_than_three_sessions():
    records = [_dummy_record("a", "s1"), _dummy_record("b", "s2")]
    with pytest.raises(ValueError):
        split_by_session(records)
