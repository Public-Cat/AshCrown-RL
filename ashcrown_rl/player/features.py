"""Batched numpy features for the AshCrown PPO player (obs_grid=false, compass=true)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..spaces import (
    COMPASS,
    DENOMINATORS,
    ENEMIES,
    GLOBAL,
    HAZARDS,
    MERCHANT,
    PICKUPS,
    PLAYER,
    PX_PER_CELL,
    Layout,
    fixture_path,
)

FEATURE_VERSION = "ashcrown-player-feat-v2"
ATTACK_MASK_PX = 200.0
GLOBAL_N, PLAYER_N, COMPASS_N, MERCHANT_N = 31, 24, 25, 5
N_ENEMIES, ENEMY_RAW_N, N_HAZARDS, HAZARD_RAW_N = 8, 39, 4, 8
N_PICKUPS, PICKUP_RAW_N, ENEMY_DERIVED_N, HAZARD_DERIVED_N = 2, 9, 10, 3
MEMORY_MOVES, MEMORY_ATTACKS = 4, 4
GLOBAL_START = 0
PLAYER_START = GLOBAL_START + GLOBAL_N
COMPASS_START = PLAYER_START + PLAYER_N
MERCHANT_START = COMPASS_START + COMPASS_N
ENEMY_RAW_START = MERCHANT_START + MERCHANT_N
HAZARD_RAW_START = ENEMY_RAW_START + N_ENEMIES * ENEMY_RAW_N
PICKUP_RAW_START = HAZARD_RAW_START + N_HAZARDS * HAZARD_RAW_N
ENEMY_DERIVED_START = PICKUP_RAW_START + N_PICKUPS * PICKUP_RAW_N
HAZARD_DERIVED_START = ENEMY_DERIVED_START + N_ENEMIES * ENEMY_DERIVED_N
PORTAL_START = HAZARD_DERIVED_START + N_HAZARDS * HAZARD_DERIVED_N
MERCHANT_DERIVED_START = PORTAL_START + 2
MEMORY_MOVES_START = MERCHANT_DERIVED_START + 2
MEMORY_ATTACKS_START = MEMORY_MOVES_START + MEMORY_MOVES * 9
FEATURE_LEN = MEMORY_ATTACKS_START + MEMORY_ATTACKS
ZERO_GLOBAL_FIELDS = frozenset(
    {"tick", "game_seconds", "mode_level", "mode_run", "gold", "kills", "enemies_spawned"}
)
COMPASS_FIELDS = (
    "goal_enemy", "goal_portal", "goal_none", "goal_dir_x", "goal_dir_y", "goal_distance",
    "goal_line_clear", "move_clear_1", "move_clear_2", "move_clear_3", "move_clear_4",
    "move_clear_5", "move_clear_6", "move_clear_7", "move_clear_8", "move_progress_1",
    "move_progress_2", "move_progress_3", "move_progress_4", "move_progress_5",
    "move_progress_6", "move_progress_7", "move_progress_8", "cell_offset_x", "cell_offset_y",
)


def default_player_layout() -> Layout:
    data: dict[str, Any] = json.loads(fixture_path().read_text(encoding="utf-8"))
    blocks = [b for b in data["blocks"] if b["name"] not in ("grid", "compass")]
    for block in blocks:
        block.pop("offset", None)
    blocks.append({"name": "compass", "size": len(COMPASS_FIELDS), "fields": list(COMPASS_FIELDS)})
    data["blocks"] = blocks
    data["obs_len"] = sum(int(b["size"]) for b in blocks)
    config = dict(data.get("observation_config") or {})
    config.update({"obs_grid": False, "obs_compass": True})
    data["observation_config"] = config
    data["layout_hash"] = ""
    return Layout.from_layout_dict(data)


def _screen_px(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (x - y) * PX_PER_CELL, ((x + y) * 0.5) * PX_PER_CELL


def _rel_px(rows: np.ndarray, index: dict[str, int], scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Screen-pixel offset of ``rows`` from their relative grid-cell features."""
    return _screen_px(rows[:, :, index["rel_x"]] * scale, rows[:, :, index["rel_y"]] * scale)


class FeatureBuilder:
    """``(N, obs_len) -> (N, FEATURE_LEN)`` numpy feature extractor."""

    def __init__(self, layout: Layout) -> None:
        self.layout = layout
        expected = {GLOBAL: GLOBAL_N, PLAYER: PLAYER_N, COMPASS: COMPASS_N,
                    MERCHANT: MERCHANT_N, HAZARDS: 4 * HAZARD_RAW_N}
        for name, size in expected.items():
            if not layout.has_block(name) or layout.block(name).size != size:
                raise ValueError(f"layout block {name!r} is missing or has the wrong size")
        if (layout.block(ENEMIES).shape != (12, ENEMY_RAW_N)
                or layout.block(PICKUPS).shape != (4, PICKUP_RAW_N)):
            raise ValueError("unexpected slot shape")
        self._idx = {b.name: {f: i for i, f in enumerate(b.fields)} for b in layout.blocks}
        self._scale = float(layout.rel_cell_scale)

    def _block(self, obs: np.ndarray, name: str) -> np.ndarray:
        b = self.layout.block(name)
        return obs[:, b.offset : b.end]

    def build(self, obs: np.ndarray, last_moves: np.ndarray | None = None,
              last_attacks: np.ndarray | None = None) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim == 1:
            obs = obs[None, :]
        n = obs.shape[0]
        out = np.zeros((n, FEATURE_LEN), dtype=np.float32)
        if n == 0:
            return out
        gi = self._idx[GLOBAL]
        g = self._block(obs, GLOBAL).copy()
        for name in ZERO_GLOBAL_FIELDS:
            if name in gi:
                g[:, gi[name]] = 0.0
        out[:, GLOBAL_START:GLOBAL_START + GLOBAL_N] = g
        out[:, PLAYER_START:PLAYER_START + PLAYER_N] = self._block(obs, PLAYER)
        out[:, COMPASS_START:COMPASS_START + COMPASS_N] = self._block(obs, COMPASS)
        out[:, MERCHANT_START:MERCHANT_START + MERCHANT_N] = self._block(obs, MERCHANT)
        eb = self.layout.block(ENEMIES)
        erows = obs[:, eb.offset:eb.end].reshape(n, eb.shape[0], ENEMY_RAW_N)[:, :N_ENEMIES]
        out[:, ENEMY_RAW_START:ENEMY_RAW_START + N_ENEMIES * ENEMY_RAW_N] = erows.reshape(
            n, N_ENEMIES * ENEMY_RAW_N)
        hb = self.layout.block(HAZARDS)
        hrows = obs[:, hb.offset:hb.end].reshape(n, 4, HAZARD_RAW_N)
        out[:, HAZARD_RAW_START:HAZARD_RAW_START + N_HAZARDS * HAZARD_RAW_N] = hrows.reshape(
            n, N_HAZARDS * HAZARD_RAW_N)
        pb = self.layout.block(PICKUPS)
        prows = obs[:, pb.offset:pb.end].reshape(n, 4, PICKUP_RAW_N)[:, :N_PICKUPS]
        out[:, PICKUP_RAW_START:PICKUP_RAW_START + N_PICKUPS * PICKUP_RAW_N] = prows.reshape(
            n, N_PICKUPS * PICKUP_RAW_N)
        pi, ei, hi, mi = (self._idx[x] for x in (PLAYER, ENEMIES, HAZARDS, MERCHANT))
        p = self._block(obs, PLAYER)
        pfx, pfy = p[:, pi["facing_cos"]][:, None], p[:, pi["facing_sin"]][:, None]
        scale = self._scale
        present = erows[:, :, ei["present"]] >= 0.5
        dx, dy = _rel_px(erows, ei, scale)
        dist = np.hypot(dx, dy)
        clip = np.clip
        d150 = clip(np.stack([dx / 150.0, dy / 150.0], axis=-1), -1.0, 1.0)
        d600 = clip(np.stack([dx / 600.0, dy / 600.0], axis=-1), -1.0, 1.0)
        efx, efy = erows[:, :, ei["facing_cos"]], erows[:, :, ei["facing_sin"]]
        vx, vy = -dx, -dy
        derived = np.stack([
            d150[:, :, 0], d150[:, :, 1], d600[:, :, 0], d600[:, :, 1],
            clip(dist / 150.0, -1.0, 1.0), clip(dist / 600.0, -1.0, 1.0),
            (pfx * dx + pfy * dy) / 150.0, (pfx * dy - pfy * dx) / 150.0,
            (efx * vx + efy * vy) / 150.0, (efx * vy - efy * vx) / 150.0,
        ], axis=-1) * present[:, :, None]
        out[:, ENEMY_DERIVED_START:HAZARD_DERIVED_START] = derived.reshape(
            n, N_ENEMIES * ENEMY_DERIVED_N)
        hpres = hrows[:, :, hi["present"]] >= 0.5
        hdx, hdy = _screen_px(hrows[:, :, hi["rel_x"]] * scale, hrows[:, :, hi["rel_y"]] * scale)
        radius = hrows[:, :, hi["radius"]] * DENOMINATORS[HAZARDS]["radius"]
        hder = np.stack([
            clip(hdx / 300.0, -1.0, 1.0), clip(hdy / 300.0, -1.0, 1.0),
            clip((radius - np.hypot(hdx, hdy)) / 200.0, -1.0, 1.0),
        ], axis=-1) * hpres[:, :, None]
        out[:, HAZARD_DERIVED_START:PORTAL_START] = hder.reshape(
            n, N_HAZARDS * HAZARD_DERIVED_N)
        pgi = gi
        pdx, pdy = _screen_px(g[:, pgi["portal_rel_x"]] * scale, g[:, pgi["portal_rel_y"]] * scale)
        out[:, PORTAL_START:PORTAL_START + 2] = clip(
            np.stack([pdx, pdy], axis=-1) / 600.0, -1.0, 1.0)
        mraw = self._block(obs, MERCHANT)
        mdx, mdy = _screen_px(mraw[:, mi["rel_x"]] * scale, mraw[:, mi["rel_y"]] * scale)
        mpresent = (mraw[:, mi["present"]] >= 0.5)[:, None]
        out[:, MERCHANT_DERIVED_START:MERCHANT_DERIVED_START + 2] = (
            clip(np.stack([mdx, mdy], axis=-1) / 600.0, -1.0, 1.0) * mpresent)
        moves = (np.zeros((n, MEMORY_MOVES), dtype=np.int64) if last_moves is None
                 else np.asarray(last_moves, dtype=np.int64).reshape(n, MEMORY_MOVES))
        attacks = (np.zeros((n, MEMORY_ATTACKS), dtype=np.float32) if last_attacks is None
                   else np.asarray(last_attacks, dtype=np.float32).reshape(n, MEMORY_ATTACKS))
        mem = np.zeros((n, MEMORY_MOVES, 9), dtype=np.float32)
        mem[np.arange(n)[:, None], np.arange(MEMORY_MOVES)[None, :], np.clip(moves, 0, 8)] = 1.0
        out[:, MEMORY_MOVES_START:MEMORY_ATTACKS_START] = mem.reshape(n, MEMORY_MOVES * 9)
        out[:, MEMORY_ATTACKS_START:FEATURE_LEN] = (attacks > 0.5).astype(np.float32)
        return out


def action_mask(obs: np.ndarray, layout: Layout | None = None) -> np.ndarray:
    """``(N, 11)`` bool mask: moves, no-attack (always allowed), attack (enemy in range)."""
    if layout is None:
        layout = default_player_layout()
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim == 1:
        obs = obs[None, :]
    n = obs.shape[0]
    mask = np.zeros((n, 11), dtype=bool)
    mask[:, 0] = True
    cb = layout.block(COMPASS)
    ci = {name: i for i, name in enumerate(cb.fields)}
    comp = obs[:, cb.offset:cb.end]
    for move in range(1, 9):
        mask[:, move] = comp[:, ci[f"move_clear_{move}"]] >= 0.5
    mask[:, 9] = True
    eb = layout.block(ENEMIES)
    ei = {name: i for i, name in enumerate(eb.fields)}
    erows = obs[:, eb.offset:eb.end].reshape(n, eb.shape[0], ENEMY_RAW_N)[:, :N_ENEMIES]
    present = erows[:, :, ei["present"]] >= 0.5
    dx, dy = _rel_px(erows, ei, float(layout.rel_cell_scale))
    in_range = present & (np.hypot(dx, dy) <= ATTACK_MASK_PX)
    mask[:, 10] = np.any(in_range, axis=1)
    return mask
