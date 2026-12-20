"""Shared typed data contracts and abstract interfaces for RearVision AI.

Primary pipeline:
    Monocular Rear Camera
        -> RearVisionNet (Object Detection)
        -> Object Tracking + Motion Compensation
        -> Parallel: Monocular Depth (Distance) || GRU (Movement Prediction)
        -> Collision-Risk Engine (Distance + relative motion + vehicle path + uncertainty)
        -> Driver Warning System (Visual & Audio Alerts)

GNN remains a separate optional experiment outside the critical path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence

import numpy as np

OperatingMode = Literal["reverse", "driving"]
RiskLevel = Literal["SAFE", "CAUTION", "WARNING", "CRITICAL"]


@dataclass(frozen=True)
class FramePacket:
    """Single camera frame packet entering the perception pipeline."""

    frame_id: int
    timestamp_s: float
    image_bgr: np.ndarray  # H x W x 3 uint8
    mode: OperatingMode
    session_id: str = "live"


@dataclass(frozen=True)
class Detection:
    """Single object detection in original frame pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    class_probs: Optional[np.ndarray] = None


@dataclass(frozen=True)
class EgoMotionEstimate:
    """Estimated frame-to-frame camera ego-motion for motion compensation."""

    dx_px: float
    dy_px: float
    homography: Optional[np.ndarray]  # 3x3 float64 matrix mapping prev -> curr
    confidence: float  # [0.0, 1.0] quality of background alignment
    method: Literal["optical_flow", "orb_homography", "identity"]


@dataclass
class TrackState:
    """Tracked object state produced by Tracking + Motion Compensation."""

    track_id: int
    class_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    prev_bbox_xyxy: Optional[tuple[float, float, float, float]]
    confidence: float
    velocity_px_s: tuple[float, float]  # raw image-space velocity
    compensated_velocity_px_s: tuple[float, float]  # ego-motion-compensated relative velocity
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    history: list[tuple[float, float, float, float, float]] = field(
        default_factory=list
    )  # (timestamp_s, cx, cy, w, h)


@dataclass(frozen=True)
class DistanceEstimate:
    """Approximate monocular distance estimate with explicit uncertainty."""

    track_id: int
    distance_m: Optional[float]
    uncertainty_m: Optional[float]
    method: Literal["geometric", "monocular_depth", "hybrid", "unavailable"]
    is_metric_validated: bool


@dataclass(frozen=True)
class TrajectoryPrediction:
    """Future object movement prediction produced by the GRU branch."""

    track_id: int
    future_xy_px: list[tuple[float, float]]
    approaching_prob: float
    closing_speed_mps: Optional[float]


@dataclass(frozen=True)
class RiskAssessment:
    """Deterministic collision-risk output for a single tracked object."""

    track_id: int
    level: RiskLevel
    ttc_s: Optional[float]
    in_reversing_path: bool
    reason: str
    confidence_factor: float


@dataclass(frozen=True)
class AlertEvent:
    """Driver-facing alert emitted by the warning system."""

    timestamp_s: float
    level: RiskLevel
    message: str
    track_id: Optional[int]
    trigger_reason: str


@dataclass(frozen=True)
class AnnotationBox:
    """Ground-truth bounding box in RearVision unified annotation format."""

    bbox_xyxy: tuple[float, float, float, float]  # pixel coords
    class_id: int
    class_name: str
    source_label: str
    is_truncated: bool = False
    is_occluded: bool = False


@dataclass(frozen=True)
class DatasetSampleRecord:
    """Session-aware image annotation record used by splitter & DataLoader."""

    image_id: str
    image_path: str
    width: int
    height: int
    session_id: str
    dataset_name: str
    boxes: list[AnnotationBox]
    present_classes: tuple[int, ...]
    missing_classes: tuple[int, ...]
    metadata: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract module interfaces (swappable backends)
# ---------------------------------------------------------------------------


class BaseDetector(ABC):
    """Interface for object detectors (RearVisionNet, YOLO11n benchmark)."""

    @abstractmethod
    def detect(self, frame: FramePacket) -> list[Detection]:
        raise NotImplementedError


class BaseMotionCompensator(ABC):
    """Interface for frame-to-frame camera ego-motion estimation."""

    @abstractmethod
    def estimate(
        self,
        prev_frame: Optional[np.ndarray],
        curr_frame: np.ndarray,
        exclude_boxes: Sequence[tuple[float, float, float, float]] = (),
    ) -> EgoMotionEstimate:
        raise NotImplementedError


class BaseTracker(ABC):
    """Interface for multi-object tracking with motion compensation."""

    @abstractmethod
    def update(
        self,
        detections: Sequence[Detection],
        timestamp_s: float,
        ego_motion: Optional[EgoMotionEstimate] = None,
    ) -> list[TrackState]:
        raise NotImplementedError


class BaseDistanceEstimator(ABC):
    """Interface for Branch A: monocular distance estimation."""

    @abstractmethod
    def estimate(
        self,
        frame: FramePacket,
        tracks: Sequence[TrackState],
    ) -> dict[int, DistanceEstimate]:
        raise NotImplementedError


class BaseTrajectoryPredictor(ABC):
    """Interface for Branch B: GRU temporal movement prediction."""

    @abstractmethod
    def predict(
        self,
        tracks: Sequence[TrackState],
        ego_motion: Optional[EgoMotionEstimate] = None,
    ) -> dict[int, TrajectoryPrediction]:
        raise NotImplementedError


class BaseRiskEngine(ABC):
    """Interface for deterministic collision-risk assessment."""

    @abstractmethod
    def assess(
        self,
        mode: OperatingMode,
        tracks: Sequence[TrackState],
        distances: dict[int, DistanceEstimate],
        trajectories: dict[int, TrajectoryPrediction],
    ) -> list[RiskAssessment]:
        raise NotImplementedError
