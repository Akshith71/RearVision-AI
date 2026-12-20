"""Tests for core configuration loading and shared data contracts."""

import numpy as np

from core.config import load_dataset_maps, load_taxonomy
from core.types import (
    AlertEvent,
    Detection,
    DistanceEstimate,
    EgoMotionEstimate,
    FramePacket,
    RiskAssessment,
    TrackState,
    TrajectoryPrediction,
)


def test_taxonomy_has_11_classes():
    tax = load_taxonomy()
    assert tax.num_classes == 11
    assert tax.id_to_name[0] == "Person"
    assert tax.id_to_name[1] == "Car"
    assert tax.id_to_name[6] == "Dog"
    assert tax.id_to_name[8] == "Pole"
    assert tax.id_to_name[10] == "Other Obstacle"


def test_dataset_maps_loaded():
    maps = load_dataset_maps()
    for name in ("bdd100k", "nuscenes", "kitti", "coco", "custom_rearview"):
        assert name in maps


def test_data_contracts_instantiate():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = FramePacket(frame_id=1, timestamp_s=0.033, image_bgr=img, mode="reverse")
    det = Detection(bbox_xyxy=(10.0, 20.0, 80.0, 180.0), class_id=0, class_name="Person", confidence=0.92)
    ego = EgoMotionEstimate(dx_px=1.5, dy_px=-0.5, homography=np.eye(3), confidence=0.88, method="optical_flow")
    track = TrackState(
        track_id=7,
        class_id=det.class_id,
        class_name=det.class_name,
        bbox_xyxy=det.bbox_xyxy,
        prev_bbox_xyxy=None,
        confidence=det.confidence,
        velocity_px_s=(5.0, 2.0),
        compensated_velocity_px_s=(3.5, 2.5),
    )
    dist = DistanceEstimate(track_id=7, distance_m=4.2, uncertainty_m=0.8, method="geometric", is_metric_validated=False)
    traj = TrajectoryPrediction(track_id=7, future_xy_px=[(45.0, 100.0)], approaching_prob=0.85, closing_speed_mps=1.4)
    risk = RiskAssessment(track_id=7, level="WARNING", ttc_s=3.0, in_reversing_path=True, reason="Approaching", confidence_factor=0.8)
    alert = AlertEvent(timestamp_s=0.033, level="WARNING", message="Pedestrian detected behind vehicle.", track_id=7, trigger_reason="state_change")

    assert frame.mode == "reverse"
    assert ego.method == "optical_flow"
    assert track.compensated_velocity_px_s == (3.5, 2.5)
    assert dist.is_metric_validated is False
    assert traj.approaching_prob == 0.85
    assert risk.level == "WARNING"
    assert alert.track_id == 7
