"""Cooldown-based audio alert manager preventing repetitive per-frame warnings."""

from __future__ import annotations

from typing import Callable, Optional, Sequence

from core.types import AlertEvent, RiskAssessment, RiskLevel, TrackState

_LEVEL_RANK: dict[RiskLevel, int] = {
    "SAFE": 0,
    "CAUTION": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}


def _build_message(track: Optional[TrackState], level: RiskLevel) -> str:
    label = track.class_name if track is not None else "Obstacle"
    if level == "CRITICAL":
        return f"Collision risk: high. {label} very close."
    if level == "WARNING":
        return f"{label} approaching or inside vehicle path."
    if level == "CAUTION":
        return f"{label} detected nearby."
    return "Path clear."


class AudioAlertManager:
    """Emits AlertEvents on state transitions, respecting cooldowns & escalation."""

    def __init__(
        self,
        per_track_cooldown_s: float = 2.5,
        global_cooldown_s: float = 1.2,
        escalate_immediately: bool = True,
        speaker_fn: Optional[Callable[[AlertEvent], None]] = None,
    ) -> None:
        self.per_track_cooldown_s = per_track_cooldown_s
        self.global_cooldown_s = global_cooldown_s
        self.escalate_immediately = escalate_immediately
        self.speaker_fn = speaker_fn
        self._last_track_level: dict[int, RiskLevel] = {}
        self._last_track_alert_t: dict[int, float] = {}
        self._last_global_alert_t: float = -1e9
        self._last_global_level: RiskLevel = "SAFE"

    def process(
        self,
        timestamp_s: float,
        tracks: Sequence[TrackState],
        assessments: Sequence[RiskAssessment],
    ) -> list[AlertEvent]:
        track_by_id = {t.track_id: t for t in tracks}
        emitted: list[AlertEvent] = []

        # Process highest-severity hazards first
        ordered = sorted(assessments, key=lambda a: _LEVEL_RANK[a.level], reverse=True)
        for risk in ordered:
            if risk.level == "SAFE":
                self._last_track_level[risk.track_id] = "SAFE"
                continue

            prev_level = self._last_track_level.get(risk.track_id, "SAFE")
            is_escalation = _LEVEL_RANK[risk.level] > _LEVEL_RANK[prev_level]
            track_elapsed = timestamp_s - self._last_track_alert_t.get(risk.track_id, -1e9)
            global_elapsed = timestamp_s - self._last_global_alert_t

            should_emit = False
            trigger = ""
            if is_escalation and self.escalate_immediately:
                should_emit = True
                trigger = f"escalation:{prev_level}->{risk.level}"
            elif track_elapsed >= self.per_track_cooldown_s and global_elapsed >= self.global_cooldown_s:
                should_emit = True
                trigger = "cooldown_reminder"

            self._last_track_level[risk.track_id] = risk.level
            if should_emit:
                event = AlertEvent(
                    timestamp_s=timestamp_s,
                    level=risk.level,
                    message=_build_message(track_by_id.get(risk.track_id), risk.level),
                    track_id=risk.track_id,
                    trigger_reason=trigger,
                )
                emitted.append(event)
                self._last_track_alert_t[risk.track_id] = timestamp_s
                self._last_global_alert_t = timestamp_s
                self._last_global_level = risk.level
                if self.speaker_fn is not None:
                    self.speaker_fn(event)

        return emitted
