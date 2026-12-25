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


# High-contrast BGR colors per taxonomy class
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "Person": (200, 60, 255),          # Magenta / Pink
    "Car": (60, 220, 80),              # Vivid Green
    "Motorcycle": (0, 140, 255),       # Orange
    "Bicycle": (255, 220, 0),          # Cyan
    "Bus": (255, 110, 40),             # Blue
    "Truck": (0, 215, 255),            # Yellow / Gold
    "Dog": (120, 160, 255),            # Peach
    "Other Animal": (220, 80, 170),    # Purple
    "Pole": (190, 190, 190),           # Light Gray
    "Signboard": (50, 255, 180),       # Mint / Lime
    "Other Obstacle": (180, 180, 40),  # Teal
    "Pothole": (40, 80, 255),          # Bright Red-Orange (road hazard)
    "Traffic Cone": (0, 165, 255),     # Safety Orange
    "Barrier": (255, 160, 120),        # Sky Blue
}


class VisualAlertRenderer:
    """Draws bounding boxes, track IDs, distance labels, reversing path, and banner."""

    def __init__(
        self,
        color_by_class: bool = True,
        max_label_distance_m: float | None = 60.0,
    ) -> None:
        self.color_by_class = color_by_class
        self.max_label_distance_m = max_label_distance_m

    def _box_color(self, class_name: str, level: RiskLevel) -> tuple[int, int, int]:
        # High-priority risk alerts override class color so hazards stand out immediately
        if level in ("WARNING", "CRITICAL") or not self.color_by_class:
            return _LEVEL_COLORS[level]
        return CLASS_COLORS.get(class_name, _LEVEL_COLORS[level])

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
        label_scale = max(0.28, scale_unit * 0.56)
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
            color = self._box_color(trk.class_name, level)
            thickness = box_thickness + (1 if level in ("WARNING", "CRITICAL") else 0)

            x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox_xyxy)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            dist = distances.get(trk.track_id)
            if (
                level == "SAFE"
                and self.max_label_distance_m is not None
                and dist is not None
                and dist.distance_m is not None
                and dist.distance_m > self.max_label_distance_m
            ):
                continue

            if dist is not None and dist.distance_m is not None:
                prefix = "" if dist.is_metric_validated else "~"
                dist_txt = f" {prefix}{dist.distance_m:.1f}m"
            else:
                dist_txt = ""

            ttc_txt = f" TTC:{risk.ttc_s:.1f}s" if (risk and risk.ttc_s is not None) else ""
            level_txt = f" [{level}]" if level != "SAFE" else ""
            label = f"#{trk.track_id} {trk.class_name}{dist_txt}{ttc_txt}{level_txt}"

            # Draw dark pill background behind label for readability on sky/glare
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, label_scale, text_thickness)
            pad = max(2, int(round(3 * scale_unit)))
            lx1 = max(0, min(x1, w - tw - 2 * pad))
            ly2 = max(banner_h + th + 2 * pad, y1)
            ly1 = ly2 - th - 2 * pad
            cv2.rectangle(canvas, (lx1, ly1), (lx1 + tw + 2 * pad, ly2), color, -1)
            # Crisp dark text on bright colors, white text on dark colors
            lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
            txt_color = (15, 15, 15) if lum > 140 else (255, 255, 255)
            cv2.putText(
                canvas,
                label,
                (lx1 + pad, ly2 - pad - baseline // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_scale,
                txt_color,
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
