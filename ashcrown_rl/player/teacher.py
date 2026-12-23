"""Scripted teacher labels for kickstarting the PPO player (numpy only).

The teacher ports the bait / step-back / punish controller used for the elite
drill.  It never acts in the environment: :meth:`Teacher.label` only labels a
state so PPO can add an imitation loss on the valid subset.

All per-enemy-type tuning lives in :data:`ENEMY_PARAMS`; adding a new enemy
type is a single table entry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..spaces import PX_PER_CELL, Layout
from .features import action_mask


@dataclass(frozen=True)
class EnemyParams:
    """Per-enemy-type timing and spacing constants (seconds / pixels).

    The first seven fields are the original reference-controller table.  The
    optional fields let a type override the shared assumptions: an absolute
    half-width instead of a fraction of reach, a per-type reach cap, its own
    recovery window, chase-gap reference and swing-safety time.  Leaving them
    unset keeps the legacy behaviour byte-identical.
    """

    windup: float
    cooldown: float
    post_hit_remainder: float
    reach: float
    half_width: float
    bait_distance: float
    punish_distance: float
    reach_cap: float | None = None
    gap_distance: float | None = None
    recover: float = 0.45
    swing_safety: float | None = None
    half_width_is_absolute: bool = False
    width_pad: float = 22.0
    front_pad: float = 24.0
    back_pad: float = 25.0
    bait_scale: float = 1.0
    attack_offset: float = 24.0
    splits_into: tuple[str, ...] = ()


# Reference controller constants, keyed by the published enemy type id.  Values
# not listed fall back to DEFAULT_ENEMY_PARAMS.
ENEMY_PARAMS: dict[str, EnemyParams] = {
    "elite_skeleton": EnemyParams(0.50, 0.85, 0.66, 45.0, 0.45, 58.0, 34.0),
    # Lunging elite: forward reach includes the lunge, the hitbox is wide, the
    # wind-up is shorter and the recovery/cooldown pair is (0.65, 0.45).  It
    # splits into two small red slimes on death; those are fightable cleanup
    # but are not label targets.
    "elite_slime": EnemyParams(
        0.45, 0.65, 0.0, 117.0, 36.0, 52.0, 40.0,
        reach_cap=117.0, gap_distance=52.0, recover=0.45, swing_safety=0.85,
        half_width_is_absolute=True, width_pad=24.0, front_pad=24.0,
        back_pad=24.0, bait_scale=0.9, attack_offset=26.0,
        splits_into=("slime_red",),
    ),
    "demonlord": EnemyParams(0.50, 0.85, 0.66, 45.0, 0.45, 58.0, 34.0),
    "skeleton_swift": EnemyParams(0.20, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0),
    "skeleton_normal": EnemyParams(0.35, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0),
    "skeleton_armored": EnemyParams(0.35, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0),
    "slime_green": EnemyParams(0.35, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0),
    "slime_red": EnemyParams(0.35, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0),
    "slime_black": EnemyParams(0.35, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0),
}
DEFAULT_ENEMY_PARAMS = EnemyParams(0.35, 0.85, 0.66, 45.0, 0.45, 34.0, 34.0)

# Non-per-type margins from the reference controller.
NAVIGATE_DISTANCE = 170.0
VALID_DISTANCE = 260.0
CROWD_DISTANCE = 200.0
MAX_CROWD = 2
REACH_CAP = 65.0
STAGGER_LEAD = 0.25
RECOVER_REMAINDER = 0.45
INBOX_BACK = 25.0
INBOX_FRONT = 24.0
INBOX_WIDTH_PAD = 22.0
ATTACK_DISTANCE = 50.0
ATTACK_OFFSET = 24.0
STEP_PIXELS = 18.0
LOOKAHEAD = (1, 2, 3, 5)


class Teacher:
    """Label observations with the scripted elite-fighter policy."""

    def __init__(self, layout: Layout, types: tuple[str, ...] | list[str] | str = (
            "elite_skeleton",)) -> None:
        self.layout = layout
        if isinstance(types, str):
            types = tuple(part.strip() for part in types.split(",") if part.strip())
        self.types = tuple(str(t) for t in types)
        self._scale = float(layout.rel_cell_scale)
        self._dirs = np.asarray(layout.action_directions, dtype=np.float64)
        if len(self._dirs) == 9:
            self._dirs = self._dirs[1:]
        self._dirs = np.ascontiguousarray(self._dirs, dtype=np.float64)
        self._dir_list = [(float(x), float(y)) for x, y in self._dirs]

        eb = layout.block("enemies")
        self._e_off, self._e_end = eb.offset, eb.end
        self._e_width = eb.shape[1]
        self._n_slots = eb.shape[0]
        ei = {name: i for i, name in enumerate(eb.fields)}
        self._i_present = ei["present"]
        self._i_dead = ei["state_dead"]
        self._i_asleep = ei["asleep"]
        self._i_rel_x = ei["rel_x"]
        self._i_rel_y = ei["rel_y"]
        self._i_facing_cos = ei["facing_cos"]
        self._i_facing_sin = ei["facing_sin"]
        self._i_reach = ei["attack_reach"]
        self._i_live = ei["attack_hitbox_active"]
        self._i_progress = ei["state_progress"]
        self._i_windup_remain = ei["windup_remaining"]
        self._i_cooldown = ei["attack_cooldown"]
        self._i_speed = ei["move_speed"]
        self._i_elite = ei["is_elite"]
        self._i_boss = ei["is_boss"]
        self._state_cols = {
            name: ei[f"state_{name}"]
            for name in ("idle", "chase", "windup", "attack", "recover", "stagger")
        }

        self._type_names = tuple(layout.enemy_types)
        # Only the type_* fields actually published by this layout.
        self._type_cols = tuple(
            ei.get(f"type_{name}") for name in self._type_names if f"type_{name}" in ei
        )
        self._type_names_present = tuple(
            name for name in self._type_names if f"type_{name}" in ei
        )
        self._label_cols = tuple(
            ei[f"type_{name}"]
            for name in self._type_names_present
            if name in self.types and f"type_{name}" in ei
        )
        split_types: set[str] = set()
        for name in self.types:
            params = ENEMY_PARAMS.get(name)
            if params is not None:
                split_types.update(params.splits_into)
        engage_types = set(self.types) | split_types
        self._allowed_cols = tuple(
            ei[f"type_{name}"]
            for name in self._type_names_present
            if name in engage_types and f"type_{name}" in ei
        )
        # (n_types + 1, 17): rows follow layout.enemy_types, last is default.
        # Missing optional values use inf (no cap) / nan (legacy fallback).
        def param_row(p: EnemyParams) -> tuple[float, ...]:
            return (
                p.windup, p.cooldown, p.post_hit_remainder, p.reach,
                p.half_width, p.bait_distance, p.punish_distance,
                math.inf if p.reach_cap is None else p.reach_cap,
                math.nan if p.gap_distance is None else p.gap_distance,
                p.recover,
                math.nan if p.swing_safety is None else p.swing_safety,
                1.0 if p.half_width_is_absolute else 0.0,
                p.width_pad, p.front_pad, p.back_pad, p.bait_scale,
                p.attack_offset,
            )

        param_rows = [
            param_row(ENEMY_PARAMS.get(name, DEFAULT_ENEMY_PARAMS))
            for name in self._type_names_present
        ]
        param_rows.append(param_row(DEFAULT_ENEMY_PARAMS))
        self._param_table = np.asarray(param_rows, dtype=np.float64)
        self._default_tid = len(param_rows) - 1

        pb = layout.block("player")
        pi = {name: i for i, name in enumerate(pb.fields)}
        self._i_player_attack = pb.offset + pi["state_attack"]

        if layout.has_block("compass"):
            cb = layout.block("compass")
            ci = {name: i for i, name in enumerate(cb.fields)}
            self._i_goal_x = cb.offset + ci["goal_dir_x"]
            self._i_goal_y = cb.offset + ci["goal_dir_y"]
        else:
            self._i_goal_x = self._i_goal_y = None

    def _nav(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if self._i_goal_x is None:
            return 0
        goal = np.array([obs[self._i_goal_x], obs[self._i_goal_y]], dtype=np.float64)
        allowed = np.where(mask[1:9], self._dirs @ goal, -9.0)
        return 1 + int(np.argmax(allowed))

    def _valid(self, mask: np.ndarray, move: int, attack: int, crowd_ok: bool,
               player_attack: bool, target_ok: bool) -> bool:
        return bool(target_ok and crowd_ok and not player_attack
                    and bool(mask[move]) and bool(mask[9 + attack]))

    def _combat_single(self, row: np.ndarray, px: float, py: float, dist: float,
                       m: np.ndarray, crowd_ok: bool,
                       target_ok: bool = True) -> tuple[int, int, bool]:
        """Scalar fast path for the common one-enemy-in-perception case."""
        tid = self._default_tid
        for j, col in enumerate(self._type_cols):
            if row[col] > 0.5:
                tid = j
                break
        pp = self._param_table[tid]
        windup_lead = float(pp[0])
        cooldown_lead = float(pp[1])
        attack_remainder = float(pp[2])
        reach = max(float(row[self._i_reach]) * 200.0, float(pp[3]))
        reach_cap = float(pp[7])
        if math.isfinite(reach_cap):
            reach = min(reach, reach_cap)
        half_width = float(pp[4])
        bait = float(pp[5])
        punish = float(pp[6])
        gap_distance = float(pp[8])
        recover = float(pp[9])
        swing_safety = float(pp[10])
        half_abs = bool(pp[11] > 0.5)
        width_pad = float(pp[12])
        front_pad = float(pp[13])
        back_pad = float(pp[14])
        bait_scale = float(pp[15])
        attack_offset = float(pp[16])
        fx, fy = float(row[self._i_facing_cos]), float(row[self._i_facing_sin])
        state = {name: bool(row[col] > 0.5) for name, col in self._state_cols.items()}
        live = bool(row[self._i_live] > 0.5)
        progress = float(row[self._i_progress])
        winding = float(row[self._i_windup_remain]) * 3.0
        cooldown = float(row[self._i_cooldown]) * 5.0
        speed = max(float(row[self._i_speed]) * 500.0, 30.0)
        elite = bool(row[self._i_elite] > 0.5 or row[self._i_boss] > 0.5)
        gap_base = (gap_distance if math.isfinite(gap_distance)
                    else min(reach, REACH_CAP))
        gap = max(dist - gap_base, 0.0) / speed
        ttl = 9.0
        if state["chase"] or state["idle"]:
            ttl = max(cooldown, gap) + windup_lead
        if state["windup"]:
            ttl = winding
        if state["attack"]:
            ttl = 0.0 if live else (
                (1.0 - progress) * attack_remainder
                + max(cooldown_lead, recover) + windup_lead)
        if state["recover"]:
            ttl = max(cooldown, (1.0 - progress) * recover) + windup_lead
        if state["stagger"]:
            ttl = STAGGER_LEAD + windup_lead
        commit = state["windup"] or (state["attack"] and live)
        front = reach + front_pad
        width = (half_width + width_pad if half_abs
                 else reach * half_width + width_pad)

        def inbox(qx: float, qy: float, pad: float = 0.0) -> bool:
            vx, vy = qx - px, qy - py
            fw = vx * fx + vy * fy
            lateral = abs(vx * fy - vy * fx)
            if commit:
                return (fw > -back_pad - pad and fw < front + pad
                        and lateral < width + pad)
            return math.hypot(vx, vy) < front + pad

        inv = 1.0 / max(dist, 1.0)
        ux, uy = px * inv, py * inv
        best_dot, aim_i = -1e9, 0
        for j, (dx, dy) in enumerate(self._dir_list):
            dot = dx * ux + dy * uy
            if dot > best_dot:
                best_dot, aim_i = dot, j
        aim = 1 + aim_i
        offset = dist * math.sqrt(max(0.0, 1.0 - best_dot * best_dot))
        in_box = inbox(0.0, 0.0)
        need = (swing_safety if math.isfinite(swing_safety)
                else (cooldown_lead if elite else 0.30))
        if dist < ATTACK_DISTANCE and offset < attack_offset and not (
                in_box and ttl < need):
            return aim, 1, self._valid(m, aim, 1, crowd_ok, False, target_ok)
        threat = commit and ttl < 0.45
        safety = (swing_safety if math.isfinite(swing_safety) else cooldown_lead)
        want = (min(bait * bait_scale, 62.0)
                if ttl < safety + max(0.0, dist - 45.0) / 220.0 else punish)
        threat_in_box = threat and inbox(0.0, 0.0, 6.0)
        best, best_score = 0, -1e9
        for action in range(9):
            if not m[action]:
                continue
            if action == 0:
                sx = sy = 0.0
            else:
                dx, dy = self._dir_list[action - 1]
                sx, sy = dx * STEP_PIXELS, dy * STEP_PIXELS
            score = 0.0
            for k in LOOKAHEAD:
                if (inbox(sx * k, sy * k) and commit
                        and ttl - 0.083 * k < 0.12):
                    score -= 6.0 / (k ** 0.5)
            dq = math.hypot(sx * 2.0 - px, sy * 2.0 - py)
            if threat_in_box:
                score += 0.3 * min(dq, 130.0) / 130.0
            else:
                score -= abs(dq - want) / 60.0
            if score > best_score:
                best, best_score = action, score
        return best, 0, self._valid(m, best, 0, crowd_ok, False, target_ok)

    def label(
        self, obs_row: np.ndarray, mask: np.ndarray | None = None
    ) -> tuple[int, int, bool]:
        """Return ``(move, attack, valid)`` for one raw observation row."""
        obs = np.asarray(obs_row, dtype=np.float32)
        if obs.ndim == 2:
            obs = obs[0]
        m = (action_mask(obs[None, :], self.layout)[0] if mask is None
             else np.asarray(mask, dtype=bool).reshape(11))
        nav = self._nav(obs, m)

        e = obs[self._e_off:self._e_end].reshape(self._n_slots, self._e_width)
        alive = (e[:, self._i_present] > 0.5) & (e[:, self._i_dead] < 0.5)
        if not alive.any():
            return nav, 0, False
        awake = alive & (e[:, self._i_asleep] < 0.5)
        allowed = np.zeros(self._n_slots, dtype=bool)
        for col in self._allowed_cols:
            allowed |= e[:, col] > 0.5
        candidates = awake & allowed
        if not candidates.any():
            return nav, 0, False

        rx = e[:, self._i_rel_x].astype(np.float64) * self._scale
        ry = e[:, self._i_rel_y].astype(np.float64) * self._scale
        px = (rx - ry) * PX_PER_CELL
        py = (rx + ry) * (0.5 * PX_PER_CELL)
        d_all = np.hypot(px, py)
        near_type = candidates & (d_all <= VALID_DISTANCE)
        if not near_type.any():
            return nav, 0, False
        label_allowed = np.zeros(self._n_slots, dtype=bool)
        for col in self._label_cols:
            label_allowed |= e[:, col] > 0.5
        label_near = awake & label_allowed & (d_all <= VALID_DISTANCE)
        target_ok = bool(label_near.any())
        target_pool = label_near if target_ok else near_type
        target = int(np.argmin(np.where(target_pool, d_all, np.inf)))
        other_awake = awake.copy()
        other_awake[target] = False
        crowd_ok = int(np.count_nonzero(other_awake & (d_all <= CROWD_DISTANCE))) <= MAX_CROWD
        player_attack = bool(obs[self._i_player_attack] > 0.5)

        ea = e[alive]
        n = int(ea.shape[0])
        dist = d_all[alive]
        if dist.min() > NAVIGATE_DISTANCE:
            move, attack = nav, 0
            return move, attack, self._valid(
                m, move, attack, crowd_ok, player_attack, target_ok)
        if player_attack:
            return 0, 0, False
        if n == 1:
            return self._combat_single(ea[0], float(px[alive][0]), float(py[alive][0]),
                                       float(dist[0]), m, crowd_ok, target_ok)

        p = np.stack((px[alive], py[alive]), axis=1)
        face = np.stack((ea[:, self._i_facing_cos], ea[:, self._i_facing_sin]), axis=1)
        s = {name: ea[:, col] > 0.5 for name, col in self._state_cols.items()}
        live = ea[:, self._i_live] > 0.5
        progress = ea[:, self._i_progress]
        winding = ea[:, self._i_windup_remain] * 3.0
        cooldown = ea[:, self._i_cooldown] * 5.0
        speed = ea[:, self._i_speed] * 500.0
        elite = (ea[:, self._i_elite] > 0.5) | (ea[:, self._i_boss] > 0.5)

        if self._type_names_present:
            tmat = ea[:, list(self._type_cols)] > 0.5
            tid = np.where(tmat.any(axis=1), tmat.argmax(axis=1), self._default_tid)
        else:
            tid = np.full(n, self._default_tid, dtype=np.int64)
        pp = self._param_table[tid]
        windup_lead = pp[:, 0]
        cooldown_lead = pp[:, 1]
        attack_remainder = pp[:, 2]
        reach = np.maximum(ea[:, self._i_reach] * 200.0, pp[:, 3])
        reach_cap = pp[:, 7]
        reach = np.where(np.isfinite(reach_cap),
                         np.minimum(reach, reach_cap), reach)
        half_width = pp[:, 4]
        bait_distance = pp[:, 5]
        punish_distance = pp[:, 6]
        gap_distance = pp[:, 8]
        recover = pp[:, 9]
        swing_safety = pp[:, 10]
        half_abs = pp[:, 11] > 0.5
        width_pad = pp[:, 12]
        front_pad = pp[:, 13]
        back_pad = pp[:, 14]
        bait_scale = pp[:, 15]
        attack_offset = pp[:, 16]

        reach_gap = np.where(np.isfinite(gap_distance), gap_distance,
                             np.minimum(reach, REACH_CAP))
        gap = np.maximum(dist - reach_gap, 0.0) / np.maximum(speed, 30.0)
        # Seconds until each enemy could next have a live hitbox.
        ttl = np.full(n, 9.0)
        ttl = np.where(s["chase"] | s["idle"],
                       np.maximum(cooldown, gap) + windup_lead, ttl)
        ttl = np.where(s["windup"], winding, ttl)
        ttl = np.where(s["attack"] & live, 0.0, ttl)
        ttl = np.where(s["attack"] & ~live,
                       (1.0 - progress) * attack_remainder
                       + np.maximum(cooldown_lead, recover) + windup_lead, ttl)
        ttl = np.where(s["recover"],
                       np.maximum(cooldown, (1.0 - progress) * recover)
                       + windup_lead, ttl)
        ttl = np.where(s["stagger"], STAGGER_LEAD + windup_lead, ttl)
        commit = s["windup"] | (s["attack"] & live)
        front_limit = reach + front_pad
        width_limit = np.where(half_abs, half_width + width_pad,
                               reach * half_width + width_pad)

        def inbox(q: np.ndarray, pad: float = 0.0) -> np.ndarray:
            v = q - p
            fw = (v * face).sum(axis=1)
            lateral = np.abs(v[:, 0] * face[:, 1] - v[:, 1] * face[:, 0])
            d = np.hypot(v[:, 0], v[:, 1])
            box = ((fw > -back_pad - pad) & (fw < front_limit + pad)
                   & (lateral < width_limit + pad))
            return np.where(commit, box, d < front_limit + pad)

        zero = np.zeros(2, dtype=np.float64)
        near = int(np.argmin(dist + np.where(elite, 15.0, 0.0)))
        aim_dots = self._dirs @ (p[near] / max(dist[near], 1.0))
        aim = 1 + int(np.argmax(aim_dots))
        offset = dist[near] * np.sqrt(max(0.0, 1.0 - float(aim_dots.max()) ** 2))
        in_box = inbox(zero)
        need = np.where(elite, cooldown_lead, 0.60)
        need[near] = cooldown_lead[near] if elite[near] else 0.30
        has_safety = np.isfinite(swing_safety)
        if has_safety.any():
            need = np.where(has_safety, swing_safety, need)
        if dist[near] < ATTACK_DISTANCE and offset < attack_offset[near] and not (
                in_box & (ttl < need)).any():
            return aim, 1, self._valid(m, aim, 1, crowd_ok, player_attack, target_ok)

        threat = commit & (ttl < 0.45)
        safety = np.where(has_safety, swing_safety, cooldown_lead)
        punish = ttl[near] >= safety[near] + max(0.0, dist[near] - 45.0) / 220.0
        want = (punish_distance[near] if punish
                else min(float(bait_distance[near] * bait_scale[near]), 62.0))
        # Vectorised over the 9 candidate actions: shape (9, 2), then (9, n).
        steps = np.zeros((9, 2), dtype=np.float64)
        steps[1:] = self._dirs * STEP_PIXELS
        scores = np.zeros(9, dtype=np.float64)
        for k in LOOKAHEAD:
            q = steps * k
            vx = q[:, None, 0] - p[None, :, 0]
            vy = q[:, None, 1] - p[None, :, 1]
            fw = vx * face[None, :, 0] + vy * face[None, :, 1]
            lateral = np.abs(vx * face[None, :, 1] - vy * face[None, :, 0])
            d = np.hypot(vx, vy)
            box = ((fw > -back_pad[None, :]) & (fw < front_limit[None, :])
                   & (lateral < width_limit[None, :]))
            hits = np.where(commit[None, :], box,
                            d < front_limit[None, :]) & (
                commit & (ttl - 0.083 * k < 0.12))[None, :]
            scores -= 6.0 * hits.sum(axis=1) / (k ** 0.5)
        q2 = steps * 2.0
        dq = np.hypot(q2[:, None, 0] - p[None, :, 0],
                      q2[:, None, 1] - p[None, :, 1])
        if threat.any() and (inbox(zero, 6.0)[threat]).any():
            scores += 0.3 * np.minimum(dq[:, threat].min(axis=1), 130.0) / 130.0
        else:
            scores -= np.abs(dq[:, near] - want) / 60.0
            if n > 1:
                others = np.delete(np.arange(n), near)
                scores -= 0.5 * (
                    np.clip(85.0 - dq[:, others], 0.0, 85.0) / 85.0).sum(axis=1)
        allowed = np.flatnonzero(m[:9])
        if allowed.size == 0:
            best = 0
        else:
            best = int(allowed[int(np.argmax(scores[allowed]))])
        return best, 0, self._valid(m, best, 0, crowd_ok, player_attack, target_ok)


__all__ = ["DEFAULT_ENEMY_PARAMS", "ENEMY_PARAMS", "EnemyParams", "Teacher"]
