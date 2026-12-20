"""Camera intrinsics and calibration utilities for monocular distance estimation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera intrinsics with optional mount metadata."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    camera_height_m: float = 0.85
    pitch_deg: float = 0.0
    is_calibrated: bool = False
    dist_coeffs: Optional[tuple[float, ...]] = None

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2)
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "CameraCalibration":
        with Path(path).open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        dist = data.get("dist_coeffs")
        if dist is not None:
            dist = tuple(float(v) for v in dist)
        return cls(
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            width=int(data["width"]),
            height=int(data["height"]),
            camera_height_m=float(data.get("camera_height_m", 0.85)),
            pitch_deg=float(data.get("pitch_deg", 0.0)),
            is_calibrated=bool(data.get("is_calibrated", False)),
            dist_coeffs=dist,
        )


def default_pinhole_calibration(
    width: int = 1280,
    height: int = 720,
    horizontal_fov_deg: float = 90.0,
) -> CameraCalibration:
    """Return an approximate uncalibrated pinhole model from nominal FOV."""
    import math

    hfov_rad = math.radians(horizontal_fov_deg)
    fx = (width * 0.5) / math.tan(hfov_rad * 0.5)
    return CameraCalibration(
        fx=fx,
        fy=fx,
        cx=width * 0.5,
        cy=height * 0.5,
        width=width,
        height=height,
        is_calibrated=False,
    )
