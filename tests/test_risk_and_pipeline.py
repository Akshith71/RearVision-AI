"""Phase 8 & 9 tests: TTC, reversing corridor, uncertainty guard, alerts, and E2E pipeline."""

import numpy as np

from alerts.audio_alert import AudioAlertManager
from collision.risk_engine import DeterministicRiskEngine
from collision.ttc import compute_ttc, is_bbox_in_reversing_path
from core.types import (
    BaseDetector,
    Detection,
    DistanceEstimate,
    FramePacket,
    RiskAssessment,
    TrackState,
    TrajectoryPrediction,
)
from inference.realtime import RearVisionPipeline


class _StubDetector(BaseDetector):
    def __init__(self, detections_per_frame: list[list[Detection]]) -> None:
        self._dets = detections_per_frame

    def detect(self, frame: FramePacket) -> list[Detection]:
        if frame.frame_id < len(self._dets):
            return self._dets[frame.frame_id]
        return []


def _make_track(track_id: int = 1, bbox=(560.0, 260.0, 720.0, 680.0), conf: float = 0.92) -> TrackState:
    return TrackState(
        track_id=track_id,
        class_id=0,
        class_name="Person",
        bbox_xyxy=bbox,
        prev_bbox_xyxy=None,
        confidence=conf,
        velocity_px_s=(0.0, 0.0),
        compensated_velocity_px_s=(0.0, 0.0),
    )


def test_ttc_safety_rules():
    assert compute_ttc(10.0, 5.0) == 2.0
    assert compute_ttc(10.0, 0.2) is None   # too slow / unreliable closing speed
    assert compute_ttc(10.0, -3.0) is None  # receding
    assert compute_ttc(None, 5.0) is None
    assert compute_ttc(0.0, 5.0) is None


def test_reversing_corridor_geometry():
    # Center bottom inside path
    assert is_bbox_in_reversing_path((580.0, 300.0, 700.0, 650.0), 1280, 720) is True
    # Far top edge outside path
    assert is_bbox_in_reversing_path((580.0, 50.0, 700.0, 150.0), 1280, 720) is False
    # Far side outside path
    assert is_bbox_in_reversing_path((10.0, 400.0, 80.0, 650.0), 1280, 720) is False


def test_risk_engine_reverse_mode_and_uncertainty_guard():
    engine = DeterministicRiskEngine(frame_width=1280, frame_height=720)
    trk_reliable = _make_track(1, conf=0.90)
    trk_uncertain = _make_track(2, conf=0.90)
    trk_low_conf = _make_track(3, conf=0.40)

    distances = {
        1: DistanceEstimate(1, distance_m=1.5, uncertainty_m=0.2, method="geometric", is_metric_validated=True),
        2: DistanceEstimate(2, distance_m=1.5, uncertainty_m=0.9, method="geometric", is_metric_validated=False),  # 60% unc
        3: DistanceEstimate(3, distance_m=1.5, uncertainty_m=0.2, method="geometric", is_metric_validated=True),
    }
    trajs = {}

    results = {r.track_id: r for r in engine.assess("reverse", [trk_reliable, trk_uncertain, trk_low_conf], distances, trajs)}
    assert results[1].level == "CRITICAL"
    assert results[2].level == "WARNING" and "high_distance_uncertainty" in results[2].reason
    assert results[3].level == "WARNING" and "low_detection_confidence" in results[3].reason


def test_risk_engine_driving_mode_ttc():
    engine = DeterministicRiskEngine(frame_width=1280, frame_height=720)
    trk = _make_track(1, conf=0.90)
    dists = {1: DistanceEstimate(1, distance_m=6.0, uncertainty_m=0.5, method="geometric", is_metric_validated=True)}
    trajs = {1: TrajectoryPrediction(1, future_xy_px=[], approaching_prob=0.95, closing_speed_mps=5.0)}  # TTC = 1.2s

    res = engine.assess("driving", [trk], dists, trajs)[0]
    assert res.level == "CRITICAL"
    assert abs(res.ttc_s - 1.2) < 1e-6


def test_audio_alert_cooldown_and_escalation():
    spoken = []
    mgr = AudioAlertManager(per_track_cooldown_s=2.5, global_cooldown_s=1.2, speaker_fn=spoken.append)
    trk = _make_track(1)

    warn = [RiskAssessment(1, "WARNING", None, True, "in_path", 0.8)]
    crit = [RiskAssessment(1, "CRITICAL", None, True, "in_path", 0.9)]

    # First WARNING emits immediately
    e0 = mgr.process(0.0, [trk], warn)
    assert len(e0) == 1 and e0[0].level == "WARNING"

    # Repeated WARNING within cooldown is suppressed
    e1 = mgr.process(0.5, [trk], warn)
    assert len(e1) == 0

    # Escalation WARNING -> CRITICAL emits immediately even within cooldown
    e2 = mgr.process(0.8, [trk], crit)
    assert len(e2) == 1 and e2[0].level == "CRITICAL"
    assert "escalation" in e2[0].trigger_reason

    # After cooldown expires, reminder emits
    e3 = mgr.process(4.0, [trk], crit)
    assert len(e3) == 1 and e3[0].trigger_reason == "cooldown_reminder"
    assert len(spoken) == 3


def test_end_to_end_pipeline_integration():
    det_frames = [
        [],  # empty frame
        [Detection((560.0, 260.0, 720.0, 680.0), 0, "Person", 0.92)],
        [Detection((565.0, 250.0, 730.0, 690.0), 0, "Person", 0.94)],
    ]
    pipeline = RearVisionPipeline(detector=_StubDetector(det_frames), parallel_branches=True)
    try:
        img = np.full((720, 1280, 3), 35, dtype=np.uint8)
        out0 = pipeline.process_frame(FramePacket(0, 0.0, img, mode="reverse"))
        assert len(out0.tracks) == 0
        assert out0.annotated_bgr.shape == img.shape

        out1 = pipeline.process_frame(FramePacket(1, 0.1, img, mode="reverse"))
        assert len(out1.tracks) == 1
        tid = out1.tracks[0].track_id
        assert tid in out1.distances
        assert tid in out1.trajectories
        assert len(out1.assessments) == 1
        assert len(out1.alerts) == 1

        out2 = pipeline.process_frame(FramePacket(2, 0.2, img, mode="reverse"))
        assert len(out2.tracks) == 1 and out2.tracks[0].track_id == tid
        for k in ("detection", "tracking_motion", "parallel_depth_gru", "risk", "alerts", "total"):
            assert k in out2.latency_ms and out2.latency_ms[k] >= 0.0
    finally:
        pipeline.close()
