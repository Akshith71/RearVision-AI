"""Safe Time-to-Collision (TTC) and reversing-path corridor utilities."""

from __future__ import annotations

from typing import Optional


def compute_ttc(
    distance_m: Optional[float],
    closing_speed_mps: Optional[float],
    min_closing_speed_mps: float = 0.8,
) -> Optional[float]:
    """Compute TTC = Distance / Closing Speed only when reliably approaching.

    Returns None for stationary, receding, or unreliable closing-speed estimates.
    """
    if distance_m is None or closing_speed_mps is None:
        return None
    if distance_m <= 0.0 or closing_speed_mps < min_closing_speed_mps:
        return None
    return float(distance_m / closing_speed_mps)


def reversing_corridor_polygon(
    frame_width: int,
    frame_height: int,
    bottom_half_width_ratio: float = 0.42,
    top_half_width_ratio: float = 0.16,
    top_y_ratio: float = 0.52,
) -> list[tuple[int, int]]:
    """Return a trapezoidal projected reversing path polygon in pixel coords."""
    cx = frame_width * 0.5
    top_y = int(round(frame_height * top_y_ratio))
    bot_y = frame_height - 1
    top_hw = frame_width * top_half_width_ratio
    bot_hw = frame_width * bottom_half_width_ratio
    return [
        (int(round(cx - top_hw)), top_y),
        (int(round(cx + top_hw)), top_y),
        (int(round(cx + bot_hw)), bot_y),
        (int(round(cx - bot_hw)), bot_y),
    ]


def is_bbox_in_reversing_path(
    bbox_xyxy: tuple[float, float, float, float],
    frame_width: int,
    frame_height: int,
    bottom_half_width_ratio: float = 0.42,
    top_half_width_ratio: float = 0.16,
    top_y_ratio: float = 0.52,
) -> bool:
    """Check whether a box's bottom-center ground contact lies inside the path."""
    x1, _, x2, y2 = bbox_xyxy
    px = 0.5 * (x1 + x2)
    py = y2

    top_y = frame_height * top_y_ratio
    bot_y = float(frame_height)
    if py < top_y or py > bot_y:
        return False

    t = (py - top_y) / max(bot_y - top_y, 1e-6)
    half_w = frame_width * (top_half_width_ratio + t * (bottom_half_width_ratio - top_half_width_ratio))
    cx = frame_width * 0.5
    return abs(px - cx) <= half_w
