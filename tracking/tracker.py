"""Multi-object Kalman + IoU tracker with camera ego-motion compensation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from core.types import BaseTracker, Detection, EgoMotionEstimate, TrackState
from tracking.association import associate_detections_to_tracks
from tracking.kalman_filter import BBoxKalmanFilter, xyxy_to_cxcywh


@dataclass
class _InternalTrack:
    track_id: int
    class_id: int
    class_name: str
    kf: BBoxKalmanFilter
    bbox_xyxy: tuple[float, float, float, float]
    prev_bbox_xyxy: Optional[tuple[float, float, float, float]]
    confidence: float
    velocity_px_s: tuple[float, float]
    compensated_velocity_px_s: tuple[float, float]
    age: int
    hits: int
    time_since_update: int
    history: list[tuple[float, float, float, float, float]]


class KalmanIoUTracker(BaseTracker):
    """Tracks detections across frames with persistent IDs and ego-motion compensation."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_age: int = 8,
        min_hits: int = 1,
        max_history_len: int = 30,
        match_same_class_only: bool = True,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.max_history_len = max_history_len
        self.match_same_class_only = match_same_class_only
        self._next_id = 1
        self._tracks: list[_InternalTrack] = []
        self._last_timestamp_s: Optional[float] = None

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._last_timestamp_s = None

    def _to_public_state(self, trk: _InternalTrack) -> TrackState:
        return TrackState(
            track_id=trk.track_id,
            class_id=trk.class_id,
            class_name=trk.class_name,
            bbox_xyxy=trk.bbox_xyxy,
            prev_bbox_xyxy=trk.prev_bbox_xyxy,
            confidence=trk.confidence,
            velocity_px_s=trk.velocity_px_s,
            compensated_velocity_px_s=trk.compensated_velocity_px_s,
            age=trk.age,
            hits=trk.hits,
            time_since_update=trk.time_since_update,
            history=list(trk.history),
        )

    def update(
        self,
        detections: Sequence[Detection],
        timestamp_s: float,
        ego_motion: Optional[EgoMotionEstimate] = None,
    ) -> list[TrackState]:
        if self._last_timestamp_s is None:
            dt = 1.0 / 30.0
        else:
            dt = max(1e-4, float(timestamp_s - self._last_timestamp_s))
        self._last_timestamp_s = float(timestamp_s)

        ego_vx = (ego_motion.dx_px / dt) if ego_motion is not None else 0.0
        ego_vy = (ego_motion.dy_px / dt) if ego_motion is not None else 0.0

        # 1. Predict all active tracks
        predicted_boxes: list[tuple[float, float, float, float]] = []
        predicted_classes: list[int] = []
        for trk in self._tracks:
            trk.prev_bbox_xyxy = trk.bbox_xyxy
            pred_box = trk.kf.predict(dt=dt)
            trk.bbox_xyxy = pred_box
            trk.age += 1
            trk.time_since_update += 1
            predicted_boxes.append(pred_box)
            predicted_classes.append(trk.class_id)

        # 2. Associate detections to predicted tracks
        assoc = associate_detections_to_tracks(
            predicted_boxes,
            predicted_classes,
            [d.bbox_xyxy for d in detections],
            [d.class_id for d in detections],
            iou_threshold=self.iou_threshold,
            match_same_class_only=self.match_same_class_only,
        )

        # 3. Update matched tracks
        for ti, di in assoc.matches:
            trk = self._tracks[ti]
            det = detections[di]
            updated_box = trk.kf.update(det.bbox_xyxy)
            trk.bbox_xyxy = updated_box
            trk.confidence = det.confidence
            trk.hits += 1
            trk.time_since_update = 0

            # Compute raw & ego-motion-compensated velocities from observed center displacement
            # so Kalman measurement smoothing does not introduce velocity lag vs. ego_motion.
            det_cx, det_cy, det_w, det_h = (float(v) for v in xyxy_to_cxcywh(det.bbox_xyxy))
            if trk.history:
                prev_t, prev_cx, prev_cy, _, _ = trk.history[-1]
                dt_hist = max(1e-4, float(timestamp_s - prev_t))
                raw_vx = (det_cx - prev_cx) / dt_hist
                raw_vy = (det_cy - prev_cy) / dt_hist
            else:
                raw_vx, raw_vy = trk.kf.velocity_xy

            trk.velocity_px_s = (raw_vx, raw_vy)
            trk.compensated_velocity_px_s = (raw_vx - ego_vx, raw_vy - ego_vy)
            trk.history.append((float(timestamp_s), det_cx, det_cy, det_w, det_h))
            if len(trk.history) > self.max_history_len:
                trk.history = trk.history[-self.max_history_len :]

        # 4. Initialize new tracks for unmatched detections
        for di in assoc.unmatched_detections:
            det = detections[di]
            cx, cy, w, h = (float(v) for v in xyxy_to_cxcywh(det.bbox_xyxy))
            self._tracks.append(
                _InternalTrack(
                    track_id=self._next_id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    kf=BBoxKalmanFilter(det.bbox_xyxy),
                    bbox_xyxy=det.bbox_xyxy,
                    prev_bbox_xyxy=None,
                    confidence=det.confidence,
                    velocity_px_s=(0.0, 0.0),
                    compensated_velocity_px_s=(0.0, 0.0),
                    age=1,
                    hits=1,
                    time_since_update=0,
                    history=[(float(timestamp_s), cx, cy, w, h)],
                )
            )
            self._next_id += 1

        # 5. Prune expired tracks
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]

        # 6. Return confirmed active tracks
        return [
            self._to_public_state(t)
            for t in self._tracks
            if t.hits >= self.min_hits and t.time_since_update <= self.max_age
        ]
