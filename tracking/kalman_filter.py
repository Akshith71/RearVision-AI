"""Constant-velocity bounding-box Kalman filter for object tracking."""

from __future__ import annotations

import numpy as np


def xyxy_to_cxcywh(bbox_xyxy: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox_xyxy
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return np.array([cx, cy, w, h], dtype=np.float64)


def cxcywh_to_xyxy(state: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, w, h = (float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3])))
    return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


class BBoxKalmanFilter:
    """8-state constant-velocity Kalman filter: [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, initial_bbox_xyxy: tuple[float, float, float, float]) -> None:
        z = xyxy_to_cxcywh(initial_bbox_xyxy)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = z

        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0])
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        self.Q = np.diag([1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 2.0, 2.0])
        self.R = np.diag([4.0, 4.0, 8.0, 8.0])

    def _transition_matrix(self, dt: float) -> np.ndarray:
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt
        return F

    def predict(self, dt: float = 1.0 / 30.0) -> tuple[float, float, float, float]:
        dt_safe = max(1e-4, float(dt))
        F = self._transition_matrix(dt_safe)
        self.x = F @ self.x
        # Keep width/height strictly positive
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        self.P = F @ self.P @ F.T + self.Q
        return cxcywh_to_xyxy(self.x[:4])

    def update(self, bbox_xyxy: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        z = xyxy_to_cxcywh(bbox_xyxy)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(1.0, self.x[2])
        self.x[3] = max(1.0, self.x[3])
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return cxcywh_to_xyxy(self.x[:4])

    @property
    def velocity_xy(self) -> tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))
