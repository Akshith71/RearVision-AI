"""OpenCV HUD visual alert renderer for RearVision AI."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from collision.ttc import reversing_corridor_polygon
from core.types import DistanceEstimate, OperatingMode, RiskAssessment, RiskLevel, TrackState

_LEVEL_COLORS: dict[RiskLevel, tuple[int, int, int]] = {
    "SAFE": (60, 200, 60),
    "CAUTION": (0, 220, 255),
    "WARNING": (0, 140, 255),
    "CRITICAL": (0, 0, 255),
}

_LEVEL_RANK: dict[RiskLevel, int] = {
    "SAFE": 0,
    "CAUTION": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}


class VisualAlertRenderer:
    """Draws bounding boxes, track IDs, distance labels, reversing path, and banner."""

    def render(
        self,
        frame_bgr: np.ndarray,
        mode: OperatingMode,
        tracks: Sequence[TrackState],
        distances: dict[int, DistanceEstimate],
        assessments: Sequence[RiskAssessment],
        latency_ms: float | None = None,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        risk_by_id = {r.track_id: r for r in assessments}

        # Dynamic font & banner scaling so HUD stays crisp from ~200px thumbnails to 1080p
        scale_unit = max(0.30, min(0.75, w / 960.0))
        box_thickness = 1 if w < 480 else 2
        text_thickness = 1 if w < 640 else 2
        label_scale = max(0.28, scale_unit * 0.80)
        banner_h = max(20, int(round(36 * max(0.55, scale_unit / 0.65))))

        if mode == "reverse":
            poly = np.array(reversing_corridor_polygon(w, h), dtype=np.int32)
            cv2.polylines(canvas, [poly], isClosed=True, color=(255, 220, 0), thickness=box_thickness)

        highest: RiskLevel = "SAFE"
        for trk in tracks:
            risk = risk_by_id.get(trk.track_id)
            level: RiskLevel = risk.level if risk is not None else "SAFE"
            if _LEVEL_RANK[level] > _LEVEL_RANK[highest]:
                highest = level
            color = _LEVEL_COLORS[level]

            x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox_xyxy)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)

            dist = distances.get(trk.track_id)
            if dist is not None and dist.distance_m is not None:
                prefix = "" if dist.is_metric_validated else "~"
                dist_txt = f" {prefix}{dist.distance_m:.1f}m"
            else:
                dist_txt = ""

            ttc_txt = f" TTC:{risk.ttc_s:.1f}s" if (risk and risk.ttc_s is not None) else ""
            label = f"#{trk.track_id} {trk.class_name}{dist_txt}{ttc_txt} [{level}]"
            cv2.putText(
                canvas,
                label,
                (x1, max(banner_h + 10, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                color,
                text_thickness,
                cv2.LINE_AA,
            )

        banner_color = _LEVEL_COLORS[highest]
        lat_txt = f" | {latency_ms:.1f}ms" if latency_ms is not None else ""
        banner = f"{mode.upper()} | {highest}{lat_txt}"
        cv2.rectangle(canvas, (0, 0), (w, banner_h), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            banner,
            (max(4, int(w * 0.01)), banner_h - max(5, banner_h // 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale_unit,
            banner_color,
            text_thickness,
            cv2.LINE_AA,
        )
        return canvas
