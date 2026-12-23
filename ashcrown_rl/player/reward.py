"""Python-side reward and shaping for the AshCrown player (engine profile ``none``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass
class RewardConfig:
    damage_dealt_gain: float = 1.0
    damage_dealt_div: float = 40.0
    damage_taken_gain: float = -3.0
    kill: float = 0.5
    portal: float = 10.0
    victory: float = 20.0
    death: float = -3.0
    step: float = -0.01
    shaping: float = 0.15
    shaping_clip: float = 0.5


@dataclass
class RewardState:
    goal_id: str = ""
    dist: float = 1.0
    level: int = 0
    started: bool = False


def _goal(info: Mapping[str, Any]) -> tuple[str, float]:
    compass = info.get("compass") or {}
    dist = compass.get("goal_distance_smooth", compass.get("goal_distance_cells", 0.0))
    return str(compass.get("goal_id", "")), max(float(dist or 0.0), 1.0)


def init_reward_state(info: Mapping[str, Any]) -> RewardState:
    goal_id, dist = _goal(info)
    return RewardState(goal_id, dist, int(info.get("level", 1) or 1), False)


def compute_reward(
    info: Mapping[str, Any],
    state: RewardState,
    *,
    terminated: bool = False,
    truncated: bool = False,
    config: RewardConfig | None = None,
) -> tuple[float, RewardState]:
    c = config or RewardConfig()
    ev = info.get("events") or {}
    reason = str(info.get("terminal_reason", "") or "")
    dealt = float(ev.get("damage_dealt", 0.0) or 0.0)
    total = c.step + c.damage_dealt_gain * dealt / c.damage_dealt_div
    max_hp = float(info.get("max_hp", 0.0) or 0.0)
    if max_hp > 0.0:
        total += c.damage_taken_gain * float(ev.get("damage_taken", 0.0) or 0.0) / max_hp
    total += c.kill * int(ev.get("kills", 0) or 0)
    if int(ev.get("portal_entered", 0) or 0) > 0 or reason == "level_clear":
        total += c.portal
    if reason == "victory":
        total += c.victory
    if int(ev.get("died", 0) or 0) > 0 or reason in ("death", "run_died"):
        total += c.death
    goal_id, dist = _goal(info)
    level = int(info.get("level", 1) or 1)
    same = goal_id == state.goal_id and level == state.level
    if state.started and not (terminated or truncated) and same:
        total += max(-c.shaping_clip, min(c.shaping_clip, c.shaping * (state.dist - dist)))
    return float(total), RewardState(goal_id, dist, level, True)


__all__ = ["RewardConfig", "RewardState", "compute_reward", "init_reward_state"]
