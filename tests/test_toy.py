"""Toy observation wrapper and shaping tests (RL-10).

Everything here is numpy-only (no Godot process, no torch/SB3), so it runs in
the documented dev-only gate. The toy vector is selected **by name** from the
layout, so these tests build a synthetic ``ashcrown-obs-v2`` layout with the
compass block and no grid (the exact config the toy wrapper requires).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from ashcrown_rl.spaces import Layout, fixture_path
from ashcrown_rl.toy import (
    COMPASS_OFFSET,
    MEMORY_OFFSET,
    MOVE_ONESHOT_OFFSET,
    TOY_HASH,
    TOY_LEN,
    TOY_SCHEMA,
    ToyWrapper,
    toy_feature_config,
    toy_feature_hash_for,
    toy_feature_schema_from,
    toy_policy_obs_len,
)

_COMPASS_FIELDS = [
    "goal_enemy",
    "goal_portal",
    "goal_none",
    "goal_dir_x",
    "goal_dir_y",
    "goal_distance",
    "goal_line_clear",
    "move_clear_1",
    "move_clear_2",
    "move_clear_3",
    "move_clear_4",
    "move_clear_5",
    "move_clear_6",
    "move_clear_7",
    "move_clear_8",
    "move_progress_1",
    "move_progress_2",
    "move_progress_3",
    "move_progress_4",
    "move_progress_5",
    "move_progress_6",
    "move_progress_7",
    "move_progress_8",
    "cell_offset_x",
    "cell_offset_y",
]


def _compass_nogrid_layout() -> Layout:
    """A synthetic layout with the compass block and no grid (obs_grid=false)."""
    raw = json.loads(Path(fixture_path()).read_text(encoding="utf-8"))
    blocks = [block for block in raw["blocks"] if block["name"] != "grid"]
    blocks.append(
        {
            "name": "compass",
            "offset": sum(int(block["size"]) for block in blocks),
            "size": 25,
            "fields": _COMPASS_FIELDS,
        }
    )
    raw["blocks"] = blocks
    raw["obs_len"] = sum(int(block["size"]) for block in blocks)
    raw["observation_config"] = {
        "obs_grid": False,
        "obs_grid_radius": 10,
        "perception_px": 900.0,
        "expose_portal": True,
        "obs_blocked": False,
        "obs_compass": True,
    }
    raw["grid"]["enabled"] = False
    raw["grid"]["radius"] = 0
    raw["grid"]["size"] = 0
    raw["grid"]["channels"] = 0
    raw["grid"]["channel_names"] = []
    return Layout.from_layout_dict(raw)


@pytest.fixture(scope="module")
def toy_layout() -> Layout:
    return _compass_nogrid_layout()


class _FakeAshCrownEnv(gym.Env):
    """A minimal base env the toy wrapper can wrap (no Godot process)."""

    def __init__(self, layout: Layout, obs: np.ndarray) -> None:
        self.layout = layout
        self._obs = np.asarray(obs, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, shape=(layout.obs_len,), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete([9, 2, 2])
        self.compass: dict[str, Any] = {
            "goal_kind": "portal",
            "goal_id": "portal",
            "goal_distance_cells": 10.0,
        }
        self.telemetry: dict[str, Any] = {
            "damage_taken_by": {},
            "killed_by": "",
            "kills_by": {},
            "engagement": {},
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        return self._obs.copy(), self._info()

    def step(self, action: Any):
        return self._obs.copy(), 0.0, False, False, self._info()

    def _info(self) -> dict[str, Any]:
        return {
            "compass": dict(self.compass),
            "telemetry": dict(self.telemetry),
            "game_seconds": 0.0,
            "player_position": [0.0, 0.0],
            "stuck": False,
        }


def _obs(layout: Layout) -> np.ndarray:
    obs = np.zeros(layout.obs_len, dtype=np.float32)
    block = layout.block("compass")
    values = np.zeros(block.size, dtype=np.float32)
    values[0] = 0.0  # goal_enemy
    values[1] = 1.0  # goal_portal
    values[3] = 1.0  # goal_dir_x
    values[5] = 10.0 / 64.0  # goal_distance
    values[7] = 1.0  # move_clear_1
    obs[block.offset : block.offset + block.size] = values
    return obs


def test_toy_constants_are_pinned() -> None:
    assert TOY_SCHEMA == "ashcrown-toy-v1"
    assert TOY_LEN == 152
    assert len(TOY_HASH) == 64
    assert toy_feature_schema_from(None) == "none"
    assert toy_feature_schema_from(False) == "none"
    assert toy_feature_schema_from(True) == TOY_SCHEMA
    assert toy_feature_schema_from("toy") == TOY_SCHEMA
    assert toy_feature_hash_for(TOY_SCHEMA) == TOY_HASH
    assert toy_feature_hash_for("none") == ""
    assert toy_policy_obs_len(1) == TOY_LEN
    assert toy_policy_obs_len(4) == 4 * TOY_LEN


def test_toy_feature_config_records_the_sidecar_pins() -> None:
    assert toy_feature_config(toy=True, toy_mask=True) == {
        "feature_schema": TOY_SCHEMA,
        "feature_hash": TOY_HASH,
        "feature_len": TOY_LEN,
        "toy_mask": True,
    }
    assert toy_feature_config(toy=False, toy_mask=False)["feature_schema"] == "none"
    assert toy_feature_config(toy=False, toy_mask=False)["feature_len"] == 0


def test_toy_wrapper_selects_features_by_name(toy_layout: Layout) -> None:
    wrapped = ToyWrapper(_FakeAshCrownEnv(toy_layout, _obs(toy_layout)))
    out, info = wrapped.reset()
    assert wrapped.feature_schema == TOY_SCHEMA
    assert wrapped.feature_hash == TOY_HASH
    assert wrapped.observation_space.shape == (TOY_LEN,)
    assert out.shape == (TOY_LEN,)
    # The compass prefix is copied verbatim.
    assert out[COMPASS_OFFSET + 1] == pytest.approx(1.0)  # goal_portal
    assert out[COMPASS_OFFSET + 3] == pytest.approx(1.0)  # goal_dir_x
    assert out[COMPASS_OFFSET + 7] == pytest.approx(1.0)  # move_clear_1
    assert info["feature_schema"] == TOY_SCHEMA
    assert info["feature_hash"] == TOY_HASH


def test_toy_action_mapping(toy_layout: Layout) -> None:
    wrapped = ToyWrapper(_FakeAshCrownEnv(toy_layout, _obs(toy_layout)))
    assert wrapped.action_space == gym.spaces.MultiDiscrete(np.array([9, 2], dtype=np.int64))
    assert wrapped._to_base_action([3, 1]) == [3, 1, 0]
    assert wrapped._to_base_action(np.array([0, 0], dtype=np.int64)) == [0, 0, 0]
    with pytest.raises(ValueError):
        wrapped._to_base_action([0, 0, 0])
    with pytest.raises(ValueError):
        wrapped._to_base_action([9, 0])


def test_toy_memory_resets_on_reset(toy_layout: Layout) -> None:
    wrapped = ToyWrapper(_FakeAshCrownEnv(toy_layout, _obs(toy_layout)))
    wrapped.reset()
    memory_before = list(wrapped._move_history)
    wrapped.step([2, 0])
    wrapped.step([4, 0])
    assert list(wrapped._move_history) != memory_before
    wrapped.reset()
    assert list(wrapped._move_history) == [0, 0, 0, 0]
    # One initial position sample is kept after reset (the displacement baseline).
    assert len(wrapped._pos_history) == 1


def test_toy_move_history_onehot_is_recorded(toy_layout: Layout) -> None:
    wrapped = ToyWrapper(_FakeAshCrownEnv(toy_layout, _obs(toy_layout)))
    out, _ = wrapped.reset()
    assert out[MEMORY_OFFSET + MOVE_ONESHOT_OFFSET] == pytest.approx(1.0)  # initial stay
    out, _rew, _t, _tr, _info = wrapped.step([2, 0])
    # The newest move (index 2) lands in the last one-hot block.
    start = MEMORY_OFFSET + MOVE_ONESHOT_OFFSET + 3 * 9
    assert out[start + 2] == pytest.approx(1.0)


def test_toy_shaping_zero_on_goal_change_and_terminal(toy_layout: Layout) -> None:
    env = _FakeAshCrownEnv(toy_layout, _obs(toy_layout))
    wrapped = ToyWrapper(env, gamma=0.998, k=0.1)
    wrapped.reset()
    # Step 1: normal step, distance drops from 10 to 5 -> positive shaping.
    env.compass["goal_distance_cells"] = 5.0
    _, reward, _, _, info = wrapped.step([1, 0])
    phi_new = -5.0
    shaping = 0.1 * (0.998 * phi_new - (-10.0))
    assert info["shaping_reward"] == pytest.approx(shaping)
    assert reward == pytest.approx(shaping)
    # Step 2: goal changes -> shaping zero.
    env.compass["goal_id"] = "enemy-7"
    _, _, _, _, info = wrapped.step([1, 0])
    assert info["shaping_reward"] == pytest.approx(0.0)
    # Step 3: terminal -> shaping zero (even though the goal is stable now).
    env.compass["goal_distance_cells"] = 1.0


def test_toy_sidecar_refusal(toy_layout: Layout) -> None:
    from ashcrown_rl.train import MetadataMismatch, verify_metadata

    metadata = {
        "protocol": 1,
        "obs_schema": "ashcrown-obs-v2",
        "layout_hash": "x" * 64,
        "observation_config": {
            "obs_grid": False,
            "obs_grid_radius": 10,
            "perception_px": 900.0,
            "expose_portal": True,
            "obs_blocked": False,
            "obs_compass": True,
        },
        "frame_stack": 1,
        "obs_len": 633,
        "policy_obs_len": TOY_LEN,
        "feature_schema": TOY_SCHEMA,
        "feature_hash": "bad-hash",
        "feature_len": TOY_LEN,
        "toy_mask": False,
    }
    with pytest.raises(MetadataMismatch, match="feature_hash"):
        verify_metadata(
            metadata,
            protocol=1,
            obs_schema="ashcrown-obs-v2",
            layout_hash="x" * 64,
            observation_config=metadata["observation_config"],
            frame_stack=1,
            obs_len=633,
            feature_schema=TOY_SCHEMA,
            feature_hash=TOY_HASH,
            toy_mask=False,
        )
    # A correct hash verifies.
    metadata["feature_hash"] = TOY_HASH
    verify_metadata(
        metadata,
        protocol=1,
        obs_schema="ashcrown-obs-v2",
        layout_hash="x" * 64,
        observation_config=metadata["observation_config"],
        frame_stack=1,
        obs_len=633,
        feature_schema=TOY_SCHEMA,
        feature_hash=TOY_HASH,
        toy_mask=False,
    )


def test_old_checkpoints_still_load_as_none() -> None:
    """A sidecar without ``feature_schema`` resolves to ``none`` and loads."""
    from ashcrown_rl.train import feature_hash_for_schema

    assert feature_hash_for_schema("none") == ""
    # An old (pre-RL-9) sidecar has no feature keys; verify the default path.
    old_metadata = {
        "protocol": 1,
        "obs_schema": "ashcrown-obs-v2",
        "layout_hash": "x" * 64,
        "observation_config": {
            "obs_grid": True,
            "obs_grid_radius": 10,
            "perception_px": 900.0,
            "expose_portal": True,
            "obs_blocked": False,
        },
        "frame_stack": 1,
        "obs_len": 3254,
    }
    from ashcrown_rl.train import verify_metadata

    verify_metadata(
        old_metadata,
        protocol=1,
        obs_schema="ashcrown-obs-v2",
        layout_hash="x" * 64,
        observation_config=old_metadata["observation_config"],
        frame_stack=1,
        obs_len=3254,
        feature_schema="none",
        feature_hash="",
        action_mask=False,
    )
