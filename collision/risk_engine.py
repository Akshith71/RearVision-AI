"""Deterministic, uncertainty-aware 4-level collision-risk engine (Phase 8)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from collision.ttc import compute_ttc, is_bbox_in_reversing_path
from core.config import DEFAULT_CONFIG_DIR, load_yaml
from core.types import (
    BaseRiskEngine,
    DistanceEstimate,
    OperatingMode,
    RiskAssessment,
    RiskLevel,
    TrackState,
    TrajectoryPrediction,
)


class DeterministicRiskEngine(BaseRiskEngine):
    """Evaluates collision risk from distance, relative motion, path, and uncertainty.

    Safety rule: Never emit CRITICAL from unreliable distance estimates or low
    detection confidence — downgrade to WARNING with an explicit reason string.
    """

    def __init__(
        self,
        config_path: str | Path | None = None,
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> None:
        cfg_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_DIR / "risk_engine.yaml"
        self.config = load_yaml(cfg_file)
        self.frame_width = frame_width
        self.frame_height = frame_height

    def _cap_if_unreliable(
        self,
        level: RiskLevel,
        track: TrackState,
        dist: Optional[DistanceEstimate],
        min_conf: float,
        max_rel_unc: float,
    ) -> tuple[RiskLevel, float, Optional[str]]:
        rel_unc = (
            (dist.uncertainty_m / dist.distance_m)
            if (dist is not None and dist.distance_m and dist.uncertainty_m is not None)
            else 1.0
        )
        conf_factor = float(max(0.0, min(1.0, track.confidence * (1.0 - min(rel_unc, 0.9)))))

        if level == "CRITICAL":
            if track.confidence < min_conf:
                return "WARNING", conf_factor, "downgraded_low_detection_confidence"
            if rel_unc > max_rel_unc:
                return "WARNING", conf_factor, "downgraded_high_distance_uncertainty"
        return level, conf_factor, None

    def assess(
        self,
        mode: OperatingMode,
        tracks: Sequence[TrackState],
        distances: dict[int, DistanceEstimate],
        trajectories: dict[int, TrajectoryPrediction],
    ) -> list[RiskAssessment]:
        mode_cfg = self.config["modes"][mode]
        assessments: list[RiskAssessment] = []

        for trk in tracks:
            dist = distances.get(trk.track_id)
            traj = trajectories.get(trk.track_id)
            in_path = is_bbox_in_reversing_path(trk.bbox_xyxy, self.frame_width, self.frame_height)
            dist_m = dist.distance_m if dist is not None else None
            closing_mps = traj.closing_speed_mps if traj is not None else None
            ttc_s = compute_ttc(
                dist_m,
                closing_mps,
                min_closing_speed_mps=float(mode_cfg.get("min_closing_speed_mps", 0.8)),
            )

            level: RiskLevel = "SAFE"
            reason = "no_immediate_hazard"

            if mode == "reverse":
                # Reverse/parking mode: proximity + projected reversing-path intersection
                if dist_m is None:
                    if in_path:
                        level = "CAUTION"
                        reason = "in_path_distance_unavailable"
                elif in_path:
                    if dist_m <= float(mode_cfg["critical_distance_m"]):
                        level = "CRITICAL"
                        reason = f"in_path_proximity_{dist_m:.1f}m"
                    elif dist_m <= float(mode_cfg["warning_distance_m"]):
                        level = "WARNING"
                        reason = f"in_path_proximity_{dist_m:.1f}m"
                    elif dist_m <= float(mode_cfg["caution_distance_m"]):
                        level = "CAUTION"
                        reason = f"in_path_proximity_{dist_m:.1f}m"
                elif dist_m <= float(mode_cfg["warning_distance_m"]):
                    level = "CAUTION"
                    reason = f"nearby_outside_path_{dist_m:.1f}m"
            else:
                # Driving mode: TTC + approaching probability
                if ttc_s is not None:
                    if ttc_s <= float(mode_cfg["critical_ttc_s"]):
                        level = "CRITICAL"
                        reason = f"ttc_{ttc_s:.1f}s"
                    elif ttc_s <= float(mode_cfg["warning_ttc_s"]):
                        level = "WARNING"
                        reason = f"ttc_{ttc_s:.1f}s"
                    elif ttc_s <= float(mode_cfg["caution_ttc_s"]):
                        level = "CAUTION"
                        reason = f"ttc_{ttc_s:.1f}s"
                elif traj is not None and traj.approaching_prob >= 0.75 and dist_m is not None and dist_m <= 15.0:
                    level = "CAUTION"
                    reason = f"approaching_cue_{traj.approaching_prob:.2f}"

            level, conf_factor, downgrade = self._cap_if_unreliable(
                level,
                trk,
                dist,
                min_conf=float(mode_cfg["min_confidence_for_critical"]),
                max_rel_unc=float(mode_cfg["max_relative_uncertainty_for_critical"]),
            )
            if downgrade is not None:
                reason = f"{reason}|{downgrade}"

            assessments.append(
                RiskAssessment(
                    track_id=trk.track_id,
                    level=level,
                    ttc_s=ttc_s,
                    in_reversing_path=in_path,
                    reason=reason,
                    confidence_factor=conf_factor,
                )
            )

        return assessments
