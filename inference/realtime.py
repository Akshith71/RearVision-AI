"""End-to-end RearVision AI pipeline orchestrator matching the primary architecture.

    Monocular Rear Camera
        -> RearVisionNet (Object Detection)
        -> Object Tracking + Motion Compensation
        -> Parallel: Monocular Depth (Distance) || GRU (Movement Prediction)
        -> Collision-Risk Engine
        -> Driver Warning System (Visual & Audio Alerts)
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np

from alerts.audio_alert import AudioAlertManager
from alerts.visual_alert import VisualAlertRenderer
from collision.distance import GeometricDistanceEstimator
from collision.risk_engine import DeterministicRiskEngine
from collision.trajectory import GRUTrajectoryPredictor
from core.types import (
    AlertEvent,
    BaseDetector,
    BaseDistanceEstimator,
    BaseMotionCompensator,
    BaseRiskEngine,
    BaseTracker,
    BaseTrajectoryPredictor,
    Detection,
    DistanceEstimate,
    EgoMotionEstimate,
    FramePacket,
    RiskAssessment,
    TrackState,
    TrajectoryPrediction,
)
from inference.detector import RearVisionDetector
from tracking.motion_compensation import OpticalFlowMotionCompensator
from tracking.tracker import KalmanIoUTracker


@dataclass(frozen=True)
class PipelineOutput:
    frame_id: int
    detections: list[Detection]
    ego_motion: EgoMotionEstimate
    tracks: list[TrackState]
    distances: dict[int, DistanceEstimate]
    trajectories: dict[int, TrajectoryPrediction]
    assessments: list[RiskAssessment]
    alerts: list[AlertEvent]
    annotated_bgr: np.ndarray
    latency_ms: dict[str, float]


class RearVisionPipeline:
    """Modular, testable pipeline with parallel Depth & GRU execution."""

    def __init__(
        self,
        detector: Optional[BaseDetector] = None,
        motion_compensator: Optional[BaseMotionCompensator] = None,
        tracker: Optional[BaseTracker] = None,
        distance_estimator: Optional[BaseDistanceEstimator] = None,
        trajectory_predictor: Optional[BaseTrajectoryPredictor] = None,
        risk_engine: Optional[BaseRiskEngine] = None,
        visual_renderer: Optional[VisualAlertRenderer] = None,
        audio_manager: Optional[AudioAlertManager] = None,
        parallel_branches: bool = True,
    ) -> None:
        self.detector = detector if detector is not None else RearVisionDetector()
        self.motion_compensator = (
            motion_compensator if motion_compensator is not None else OpticalFlowMotionCompensator()
        )
        self.tracker = tracker if tracker is not None else KalmanIoUTracker()
        self.distance_estimator = (
            distance_estimator if distance_estimator is not None else GeometricDistanceEstimator()
        )
        self.trajectory_predictor = (
            trajectory_predictor if trajectory_predictor is not None else GRUTrajectoryPredictor()
        )
        self.risk_engine = risk_engine if risk_engine is not None else DeterministicRiskEngine()
        self.visual_renderer = visual_renderer if visual_renderer is not None else VisualAlertRenderer()
        self.audio_manager = audio_manager if audio_manager is not None else AudioAlertManager()
        self.parallel_branches = parallel_branches
        self._prev_frame_bgr: Optional[np.ndarray] = None
        self._executor = ThreadPoolExecutor(max_workers=2) if parallel_branches else None

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)

    def process_frame(self, frame: FramePacket) -> PipelineOutput:
        t0 = time.perf_counter()

        # 1. Object Detection
        t_det = time.perf_counter()
        detections = self.detector.detect(frame)
        det_ms = (time.perf_counter() - t_det) * 1000.0

        # 2. Motion Compensation + Object Tracking
        t_trk = time.perf_counter()
        ego_motion = self.motion_compensator.estimate(
            self._prev_frame_bgr,
            frame.image_bgr,
            exclude_boxes=[d.bbox_xyxy for d in detections],
        )
        tracks = self.tracker.update(detections, frame.timestamp_s, ego_motion=ego_motion)
        self._prev_frame_bgr = frame.image_bgr
        trk_ms = (time.perf_counter() - t_trk) * 1000.0

        # 3. Parallel Branches: Monocular Depth (A) || GRU Movement Prediction (B)
        t_par = time.perf_counter()
        if self._executor is not None and tracks:
            fut_dist = self._executor.submit(self.distance_estimator.estimate, frame, tracks)
            fut_traj = self._executor.submit(self.trajectory_predictor.predict, tracks, ego_motion)
            distances = fut_dist.result()
            trajectories = fut_traj.result()
        else:
            distances = self.distance_estimator.estimate(frame, tracks)
            trajectories = self.trajectory_predictor.predict(tracks, ego_motion=ego_motion)
        par_ms = (time.perf_counter() - t_par) * 1000.0

        # 4. Deterministic Collision-Risk Engine
        t_risk = time.perf_counter()
        if hasattr(self.risk_engine, "frame_width") and hasattr(self.risk_engine, "frame_height"):
            h, w = frame.image_bgr.shape[:2]
            self.risk_engine.frame_width = w
            self.risk_engine.frame_height = h
        assessments = self.risk_engine.assess(frame.mode, tracks, distances, trajectories)
        risk_ms = (time.perf_counter() - t_risk) * 1000.0

        # 5. Driver Warning System (Audio + Visual)
        t_alert = time.perf_counter()
        alerts = self.audio_manager.process(frame.timestamp_s, tracks, assessments)
        total_ms = (time.perf_counter() - t0) * 1000.0
        annotated = self.visual_renderer.render(
            frame.image_bgr, frame.mode, tracks, distances, assessments, latency_ms=total_ms
        )
        alert_ms = (time.perf_counter() - t_alert) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return PipelineOutput(
            frame_id=frame.frame_id,
            detections=detections,
            ego_motion=ego_motion,
            tracks=tracks,
            distances=distances,
            trajectories=trajectories,
            assessments=assessments,
            alerts=alerts,
            annotated_bgr=annotated,
            latency_ms={
                "detection": det_ms,
                "tracking_motion": trk_ms,
                "parallel_depth_gru": par_ms,
                "risk": risk_ms,
                "alerts": alert_ms,
                "total": total_ms,
            },
        )
