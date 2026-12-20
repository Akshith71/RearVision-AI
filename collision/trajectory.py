"""Trajectory prediction wrappers: Constant-Velocity baseline & GRU predictor."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from core.types import BaseTrajectoryPredictor, EgoMotionEstimate, TrackState, TrajectoryPrediction
from models.temporal_gru import RearVisionGRU


class ConstantVelocityPredictor(BaseTrajectoryPredictor):
    """Tracking-only baseline predictor using ego-motion-compensated velocity."""

    def __init__(self, horizon: int = 5, step_dt_s: float = 0.1) -> None:
        self.horizon = horizon
        self.step_dt_s = step_dt_s

    def predict(
        self,
        tracks: Sequence[TrackState],
        ego_motion: Optional[EgoMotionEstimate] = None,
    ) -> dict[int, TrajectoryPrediction]:
        results: dict[int, TrajectoryPrediction] = {}
        for trk in tracks:
            x1, y1, x2, y2 = trk.bbox_xyxy
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            vx, vy = trk.compensated_velocity_px_s
            future_xy = [
                (cx + vx * self.step_dt_s * k, cy + vy * self.step_dt_s * k)
                for k in range(1, self.horizon + 1)
            ]
            # Approximate approaching cue: growing box area across history
            approaching_prob = _estimate_approaching_from_scale(trk)
            results[trk.track_id] = TrajectoryPrediction(
                track_id=trk.track_id,
                future_xy_px=future_xy,
                approaching_prob=approaching_prob,
                closing_speed_mps=None,
            )
        return results


def _estimate_approaching_from_scale(track: TrackState) -> float:
    if len(track.history) < 2:
        return 0.0
    _, _, _, w0, h0 = track.history[0]
    _, _, _, w1, h1 = track.history[-1]
    area0 = max(1.0, w0 * h0)
    area1 = max(1.0, w1 * h1)
    growth = (area1 - area0) / area0
    # Smoothly map relative area growth into [0, 1]
    return float(np.clip(0.5 + growth * 2.0, 0.0, 1.0)) if growth > 0.02 else float(
        np.clip(0.2 + growth, 0.0, 0.4)
    )


def build_track_sequence_tensor(
    track: TrackState,
    seq_len: int = 8,
    frame_width: float = 1280.0,
    frame_height: float = 720.0,
    ego_motion: Optional[EgoMotionEstimate] = None,
) -> np.ndarray:
    """Build a (seq_len, 7) float32 feature sequence padded on the left."""
    hist = track.history[-seq_len:]
    ego_dx = ego_motion.dx_px if ego_motion is not None else 0.0
    ego_dy = ego_motion.dy_px if ego_motion is not None else 0.0

    rows: list[list[float]] = []
    for idx, (t_s, cx, cy, w, h) in enumerate(hist):
        if idx == 0:
            vx_comp, vy_comp, dt_s = 0.0, 0.0, 1.0 / 30.0
        else:
            prev_t, prev_cx, prev_cy, _, _ = hist[idx - 1]
            dt_s = max(1e-4, t_s - prev_t)
            vx_comp = (cx - prev_cx - ego_dx) / dt_s
            vy_comp = (cy - prev_cy - ego_dy) / dt_s
        rows.append(
            [
                cx / frame_width,
                cy / frame_height,
                w / frame_width,
                h / frame_height,
                vx_comp / frame_width,
                vy_comp / frame_height,
                dt_s,
            ]
        )

    seq = np.zeros((seq_len, 7), dtype=np.float32)
    if rows:
        arr = np.asarray(rows, dtype=np.float32)
        seq[-len(rows) :] = arr
        if len(rows) < seq_len:
            # Repeat earliest observation for left padding (stability)
            seq[: seq_len - len(rows)] = arr[0]
    return seq


class GRUTrajectoryPredictor(BaseTrajectoryPredictor):
    """Wraps RearVisionGRU with graceful constant-velocity fallback for short tracks."""

    def __init__(
        self,
        model: Optional[RearVisionGRU] = None,
        seq_len: int = 8,
        min_history_len: int = 3,
        frame_width: float = 1280.0,
        frame_height: float = 720.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = (model if model is not None else RearVisionGRU()).to(self.device)
        self.model.eval()
        self.seq_len = seq_len
        self.min_history_len = min_history_len
        self.frame_width = frame_width
        self.frame_height = frame_height
        self._fallback = ConstantVelocityPredictor(horizon=self.model.horizon)

    @torch.no_grad()
    def predict(
        self,
        tracks: Sequence[TrackState],
        ego_motion: Optional[EgoMotionEstimate] = None,
    ) -> dict[int, TrajectoryPrediction]:
        results: dict[int, TrajectoryPrediction] = {}
        gru_tracks: list[TrackState] = []
        short_tracks: list[TrackState] = []

        for trk in tracks:
            if len(trk.history) >= self.min_history_len:
                gru_tracks.append(trk)
            else:
                short_tracks.append(trk)

        if short_tracks:
            results.update(self._fallback.predict(short_tracks, ego_motion=ego_motion))

        if gru_tracks:
            batch_np = np.stack(
                [
                    build_track_sequence_tensor(
                        t, self.seq_len, self.frame_width, self.frame_height, ego_motion
                    )
                    for t in gru_tracks
                ],
                axis=0,
            )
            batch_t = torch.from_numpy(batch_np).to(self.device)
            offsets, approach_logits = self.model(batch_t)
            offsets_np = offsets.cpu().numpy()
            probs_np = torch.sigmoid(approach_logits).squeeze(-1).cpu().numpy()

            for trk, offs, prob in zip(gru_tracks, offsets_np, probs_np):
                x1, y1, x2, y2 = trk.bbox_xyxy
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                future_xy = [
                    (float(cx + dx * self.frame_width), float(cy + dy * self.frame_height))
                    for dx, dy in offs
                ]
                results[trk.track_id] = TrajectoryPrediction(
                    track_id=trk.track_id,
                    future_xy_px=future_xy,
                    approaching_prob=float(prob),
                    closing_speed_mps=None,
                )

        return results
