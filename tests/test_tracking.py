"""Phase 4 unit tests: motion compensation, Kalman filter, association, and tracker."""

import cv2
import numpy as np

from core.types import Detection, EgoMotionEstimate
from tracking.kalman_filter import BBoxKalmanFilter
from tracking.motion_compensation import OpticalFlowMotionCompensator
from tracking.tracker import KalmanIoUTracker


def _textured_frame(seed: int = 0, height: int = 240, width: int = 320) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 30, dtype=np.uint8)
    for _ in range(120):
        x = int(rng.integers(10, width - 10))
        y = int(rng.integers(10, height - 10))
        r = int(rng.integers(3, 8))
        color = tuple(int(c) for c in rng.integers(120, 255, size=3))
        cv2.circle(img, (x, y), r, color, -1)
    return img


def test_optical_flow_motion_compensation_recovers_shift():
    prev_img = _textured_frame(seed=7)
    dx_true, dy_true = 8.0, -3.0
    M = np.array([[1.0, 0.0, dx_true], [0.0, 1.0, dy_true]], dtype=np.float32)
    curr_img = cv2.warpAffine(prev_img, M, (prev_img.shape[1], prev_img.shape[0]))

    comp = OpticalFlowMotionCompensator()
    # First frame has no previous frame -> identity
    first = comp.estimate(None, prev_img)
    assert first.method == "identity"

    est = comp.estimate(prev_img, curr_img, exclude_boxes=[(100, 80, 180, 160)])
    assert est.method == "optical_flow"
    assert est.confidence > 0.7
    assert abs(est.dx_px - dx_true) < 1.0
    assert abs(est.dy_px - dy_true) < 1.0


def test_kalman_filter_tracks_constant_velocity():
    kf = BBoxKalmanFilter((10.0, 20.0, 50.0, 80.0))
    for step in range(1, 6):
        kf.predict(dt=0.1)
        x1 = 10.0 + step * 5.0
        box = kf.update((x1, 20.0, x1 + 40.0, 80.0))
    assert abs(box[0] - 35.0) < 4.0
    assert kf.velocity_xy[0] > 0.0


def test_tracker_persistent_ids_and_occlusion_recovery():
    tracker = KalmanIoUTracker(iou_threshold=0.25, max_age=3, min_hits=1)

    det_f0 = [Detection((100.0, 100.0, 160.0, 200.0), 0, "Person", 0.9)]
    t0 = tracker.update(det_f0, timestamp_s=0.0)
    assert len(t0) == 1
    pid = t0[0].track_id

    # Frame 1: slight movement -> same ID
    det_f1 = [Detection((104.0, 100.0, 164.0, 200.0), 0, "Person", 0.91)]
    t1 = tracker.update(det_f1, timestamp_s=0.05)
    assert len(t1) == 1 and t1[0].track_id == pid

    # Frame 2 & 3: temporary occlusion (no detections) -> track stays alive
    t2 = tracker.update([], timestamp_s=0.10)
    t3 = tracker.update([], timestamp_s=0.15)
    assert len(t2) == 1 and t2[0].track_id == pid and t2[0].time_since_update == 1
    assert len(t3) == 1 and t3[0].track_id == pid and t3[0].time_since_update == 2

    # Frame 4: reappears -> recovers SAME track ID
    det_f4 = [Detection((112.0, 100.0, 172.0, 200.0), 0, "Person", 0.88)]
    t4 = tracker.update(det_f4, timestamp_s=0.20)
    assert len(t4) == 1 and t4[0].track_id == pid and t4[0].time_since_update == 0

    # Missed for > max_age -> pruned
    for i in range(5):
        out = tracker.update([], timestamp_s=0.25 + i * 0.05)
    assert len(out) == 0


def test_tracker_ego_motion_compensation_cancels_camera_shift():
    tracker = KalmanIoUTracker(iou_threshold=0.2, max_age=3, min_hits=1)
    # Static object shifted strictly by camera ego-motion (+6 px per 0.1 s = +60 px/s)
    ego = EgoMotionEstimate(dx_px=6.0, dy_px=0.0, homography=np.eye(3), confidence=0.95, method="optical_flow")

    tracker.update([Detection((100.0, 100.0, 160.0, 180.0), 1, "Car", 0.9)], timestamp_s=0.0, ego_motion=ego)
    tracks = tracker.update([Detection((106.0, 100.0, 166.0, 180.0), 1, "Car", 0.9)], timestamp_s=0.1, ego_motion=ego)

    assert len(tracks) == 1
    raw_vx, _ = tracks[0].velocity_px_s
    comp_vx, comp_vy = tracks[0].compensated_velocity_px_s
    assert abs(raw_vx - 60.0) < 1.0
    assert abs(comp_vx) < 1.0
    assert abs(comp_vy) < 1.0
