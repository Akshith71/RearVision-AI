"""Phase 5 & 6 tests: calibration, geometric distance, depth wrapper, and GRU."""

from pathlib import Path

import numpy as np
import torch

from collision.distance import GeometricDistanceEstimator, evaluate_distance_errors
from collision.trajectory import (
    ConstantVelocityPredictor,
    GRUTrajectoryPredictor,
    build_track_sequence_tensor,
)
from core.types import FramePacket, TrackState
from models.temporal_gru import RearVisionGRU
from perception.calibration import CameraCalibration, default_pinhole_calibration
from perception.depth_estimation import extract_bbox_median_depth, fit_affine_depth_calibration


def _sample_track(track_id: int = 1, class_id: int = 0, bbox=(500.0, 200.0, 580.0, 400.0)) -> TrackState:
    return TrackState(
        track_id=track_id,
        class_id=class_id,
        class_name="Person",
        bbox_xyxy=bbox,
        prev_bbox_xyxy=None,
        confidence=0.9,
        velocity_px_s=(10.0, 0.0),
        compensated_velocity_px_s=(10.0, 0.0),
        history=[
            (0.0, 520.0, 300.0, 72.0, 180.0),
            (0.1, 530.0, 300.0, 76.0, 190.0),
            (0.2, 540.0, 300.0, 80.0, 200.0),
        ],
    )


def test_calibration_json_roundtrip(tmp_path: Path):
    cal = default_pinhole_calibration(1280, 720, horizontal_fov_deg=90.0)
    saved = cal.save_json(tmp_path / "cam.json")
    loaded = CameraCalibration.load_json(saved)
    assert loaded == cal
    assert loaded.is_calibrated is False


def test_geometric_distance_and_uncertainty():
    cal = default_pinhole_calibration(1280, 720, horizontal_fov_deg=90.0)
    est = GeometricDistanceEstimator(calibration=cal, is_metric_validated=False)
    frame = FramePacket(0, 0.0, np.zeros((720, 1280, 3), dtype=np.uint8), mode="reverse")

    # Person (H=1.70m), h_px=200px, fy=640px -> Z = (640 * 1.70) / 200 = 5.44m
    trk = _sample_track(bbox=(500.0, 200.0, 580.0, 400.0))
    out = est.estimate(frame, [trk])[1]
    assert out.method == "geometric"
    assert abs(out.distance_m - 5.44) < 0.05
    assert out.uncertainty_m is not None and out.uncertainty_m > 0.0
    assert out.is_metric_validated is False  # uncalibrated


def test_geometric_distance_unavailable_for_tiny_box():
    est = GeometricDistanceEstimator()
    trk = _sample_track(bbox=(10.0, 10.0, 15.0, 14.0))  # height 4px < min 8px
    out = est.estimate_single(trk, 1280, 720)
    assert out.method == "unavailable"
    assert out.distance_m is None


def test_distance_error_metrics():
    m = evaluate_distance_errors([4.0, 10.0, 22.0], [3.5, 11.0, 20.0])
    assert m.count == 3
    assert abs(m.mae_m - (0.5 + 1.0 + 2.0) / 3.0) < 1e-6
    assert m.bucket_mae_m["0-5m"] == 0.5
    assert m.bucket_mae_m["5-15m"] == 1.0
    assert m.bucket_mae_m["15m+"] == 2.0


def test_relative_vs_metric_depth_calibration():
    rel = np.array([1.0, 2.0, 4.0])
    gt = np.array([3.0, 5.0, 9.0])  # exact: Z = 2 * rel + 1
    calib = fit_affine_depth_calibration(rel, gt)
    assert abs(calib.scale - 2.0) < 1e-6
    assert abs(calib.shift - 1.0) < 1e-6
    assert calib.is_validated is False

    depth_map = np.full((100, 100), 2.0, dtype=np.float32)
    raw_val, raw_metric = extract_bbox_median_depth(depth_map, (20, 20, 80, 80), calibration=None)
    assert raw_val == 2.0 and raw_metric is False

    cal_val, cal_metric = extract_bbox_median_depth(depth_map, (20, 20, 80, 80), calibration=calib)
    assert abs(cal_val - 5.0) < 1e-5
    assert cal_metric is False


def test_gru_model_and_predictor_and_fallback():
    model = RearVisionGRU(input_dim=7, hidden_dim=64, num_layers=2, horizon=5)
    seq = torch.randn(3, 8, 7)
    offsets, logit = model(seq)
    assert offsets.shape == (3, 5, 2)
    assert logit.shape == (3, 1)

    trk_long = _sample_track(track_id=1)
    trk_short = TrackState(
        track_id=2,
        class_id=1,
        class_name="Car",
        bbox_xyxy=(100.0, 100.0, 200.0, 180.0),
        prev_bbox_xyxy=None,
        confidence=0.85,
        velocity_px_s=(5.0, 0.0),
        compensated_velocity_px_s=(5.0, 0.0),
        history=[(0.0, 150.0, 140.0, 100.0, 80.0)],
    )

    seq_np = build_track_sequence_tensor(trk_long, seq_len=8)
    assert seq_np.shape == (8, 7)
    assert np.all(np.isfinite(seq_np))

    pred = GRUTrajectoryPredictor(model=model, seq_len=8, min_history_len=3)
    out = pred.predict([trk_long, trk_short])
    assert set(out.keys()) == {1, 2}
    assert len(out[1].future_xy_px) == 5
    assert len(out[2].future_xy_px) == 5
    assert 0.0 <= out[1].approaching_prob <= 1.0

    # Constant-velocity baseline check
    cv_out = ConstantVelocityPredictor(horizon=5, step_dt_s=0.1).predict([trk_long])[1]
    assert len(cv_out.future_xy_px) == 5
    assert cv_out.future_xy_px[0][0] > 540.0  # moving right (+10 px/s * 0.1s)
