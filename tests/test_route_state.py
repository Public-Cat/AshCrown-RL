"""Route-state feature wrapper and action-mask tests (RL-9).

Everything here except the mask-logic test is numpy-only (no Godot process, no
torch/SB3), so it runs in the documented dev-only gate. The mask-logic test
skips cleanly without the ``train`` extra, following the existing pattern in
``tests/test_train_ppo.py``. Tests that need a live Godot process are marked
``integration`` and skip through the shared ``needs_godot`` guard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from ashcrown_rl.baseline import HeuristicPolicy, heuristic_action
from ashcrown_rl.navmap import NavMemory
from ashcrown_rl.route_state import (
    FEATURE_HASH,
    FEATURE_LEN,
    FEATURE_SCHEMA,
    GOAL_BEARING_OFFSET,
    MOVE_LEGAL_OFFSET,
    MOVE_LEGAL_SIZE,
    PORTAL_KNOWN_OFFSET,
    ROUTE_MOVE_OFFSET,
    RouteStateWrapper,
    feature_config,
    feature_schema_from,
    move_legal_vector,
    route_obs_len,
    route_policy_obs_len,
)
from ashcrown_rl.spaces import Layout, step_is_free


class _FakeAshCrownEnv(gym.Env):
    """A minimal base env the route-state wrapper can wrap (no Godot process)."""

    def __init__(self, layout: Layout, obs: np.ndarray) -> None:
        self.layout = layout
        self._obs = np.asarray(obs, dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -1.0, 1.0, shape=(layout.obs_len,), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete([9, 2, 2])
        self.info: dict[str, Any] = {"player_cell_offset": [0.0, 0.0]}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        return self._obs.copy(), dict(self.info)

    def step(self, action: Any):
        return self._obs.copy(), 0.0, False, False, dict(self.info)


def _features(out: np.ndarray, obs_len: int) -> np.ndarray:
    return out[obs_len:]


def test_feature_constants_are_pinned() -> None:
    assert FEATURE_SCHEMA == "ashcrown-route-v1"
    assert FEATURE_LEN == 22
    assert len(FEATURE_HASH) == 64
    # The offsets cover a contiguous 22-float block.
    assert MOVE_LEGAL_OFFSET == 12
    assert PORTAL_KNOWN_OFFSET + 1 == FEATURE_LEN
    assert route_obs_len(3254) == 3276
    assert route_policy_obs_len(3254, 4) == 13104
    assert route_policy_obs_len(3254, 1) == 3276


def test_feature_schema_from_maps_flags_and_roundtrips() -> None:
    assert feature_schema_from(None) == "none"
    assert feature_schema_from(False) == "none"
    assert feature_schema_from("none") == "none"
    assert feature_schema_from(True) == FEATURE_SCHEMA
    assert feature_schema_from("route") == FEATURE_SCHEMA
    assert feature_schema_from(FEATURE_SCHEMA) == FEATURE_SCHEMA
    assert feature_schema_from("future-schema") == "future-schema"
    assert feature_config(route_state=True, action_mask=True) == {
        "feature_schema": FEATURE_SCHEMA,
        "feature_hash": FEATURE_HASH,
        "feature_len": FEATURE_LEN,
        "action_mask": True,
    }
    assert feature_config(route_state=False, action_mask=False)["feature_schema"] == "none"
    assert feature_config(route_state=False, action_mask=False)["feature_len"] == 0


def test_wrapper_appends_the_pinned_feature_block(layout: Layout, make_obs) -> None:
    obs = make_obs().fill_floor().portal((6.0, 2.0)).build()
    wrapped = RouteStateWrapper(_FakeAshCrownEnv(layout, obs))
    assert wrapped.feature_schema == FEATURE_SCHEMA
    assert wrapped.feature_hash == FEATURE_HASH
    assert wrapped.observation_space.shape == (layout.obs_len + FEATURE_LEN,)
    out, info = wrapped.reset()
    assert out.shape == (layout.obs_len + FEATURE_LEN,)
    assert np.array_equal(out[: layout.obs_len], obs)
    features = _features(out, layout.obs_len)
    assert features.shape == (FEATURE_LEN,)
    # route_move_onehot is a valid one-hot.
    onehot = features[ROUTE_MOVE_OFFSET:GOAL_BEARING_OFFSET]
    assert onehot.sum() == pytest.approx(1.0)
    assert onehot.max() == pytest.approx(1.0)
    # stay is always legal; the legal block is 0/1.
    legal = features[MOVE_LEGAL_OFFSET : MOVE_LEGAL_OFFSET + MOVE_LEGAL_SIZE]
    assert legal[0] == 1.0
    assert set(np.unique(legal)) <= {0.0, 1.0}
    assert info["feature_schema"] == FEATURE_SCHEMA
    assert info["feature_hash"] == FEATURE_HASH


def test_wrapper_is_deterministic_for_the_same_observation(layout: Layout, make_obs) -> None:
    obs = make_obs().fill_floor().portal((6.0, 2.0)).build()
    first = RouteStateWrapper(_FakeAshCrownEnv(layout, obs)).reset()[0]
    second = RouteStateWrapper(_FakeAshCrownEnv(layout, obs)).reset()[0]
    assert np.array_equal(first, second)


def test_wrapper_reset_clears_memory(layout: Layout, make_obs) -> None:
    obs = make_obs().fill_floor().portal((6.0, 2.0)).build()
    wrapped = RouteStateWrapper(_FakeAshCrownEnv(layout, obs))
    wrapped.reset()
    memory = wrapped._memory
    wrapped.step([1, 0, 0])
    wrapped.step([1, 0, 0])
    assert wrapped._memory is memory
    wrapped.reset()
    assert wrapped._memory is not memory
    assert wrapped._memory.map.updates <= 2
    assert wrapped._memory._goal is None


def test_route_move_matches_the_heuristic_nav_layer(layout: Layout, make_obs) -> None:
    """The refactored nav layer and the wrapper mirror the heuristic exactly."""
    obs = make_obs().fill_floor().portal((6.0, 2.0)).build()
    info = {"player_cell_offset": [0.0, 0.0]}
    policy = HeuristicPolicy(layout)
    nav_move = policy._nav_move(layout, obs, info)

    memory = NavMemory(
        layout,
        goal_memory_decisions=policy.config.goal_memory_decisions,
        local_approach_px=policy.config.local_approach_px,
    )
    decision = memory.update_and_step(obs, info)
    expected = layout.move_for_grid_step(decision.step) if decision.step is not None else None
    assert expected == nav_move

    wrapped = RouteStateWrapper(_FakeAshCrownEnv(layout, obs))
    out, _ = wrapped.reset()
    features = _features(out, layout.obs_len)
    route_move = int(np.argmax(features[ROUTE_MOVE_OFFSET:GOAL_BEARING_OFFSET]))
    assert route_move == (nav_move if nav_move is not None else 0)


def test_heuristic_policy_matches_a_manual_navmemory_reconstruction(
    layout: Layout, make_obs
) -> None:
    """Bit-identity: the refactored HeuristicPolicy equals core + NavMemory."""
    obs = make_obs().fill_floor().portal((6.0, 2.0)).build()
    info = {"player_cell_offset": [0.0, 0.0]}
    policy = HeuristicPolicy(layout)
    action = policy(obs, info, layout)

    memory = NavMemory(
        layout,
        goal_memory_decisions=policy.config.goal_memory_decisions,
        local_approach_px=policy.config.local_approach_px,
    )
    core = heuristic_action(obs, info, layout, policy.config)
    decision = memory.update_and_step(obs, info)
    nav_move = layout.move_for_grid_step(decision.step) if decision.step is not None else None
    expected = core.copy()
    if nav_move:
        expected[0] = nav_move
    # No enemies -> no pack sidestep; no odometry -> no pocket escape.
    assert action.tolist() == expected.tolist()


def test_move_legal_marks_wall_blocked_moves(layout: Layout, make_obs) -> None:
    builder = make_obs().fill_floor().portal((5.0, 0.0))
    # Wall the cell one grid step east of the player (action 1 = grid (1, -1)).
    builder.grid(1, -1, "floor", 0.0).grid(1, -1, "wall", 1.0)
    obs = builder.build()
    grid = layout.grid(obs)
    legal = move_legal_vector(layout, grid)
    assert legal[0] == 1.0, "stay is always legal"
    assert legal[1] == 0.0, "the east step is walled off"
    assert legal[2] == 1.0, "a diagonal/other free step stays legal"
    # ``step_is_free`` is the shared semantic.
    assert not step_is_free(layout, grid, layout.actions[1].grid)


def test_goal_bearing_and_distance_are_normalised(layout: Layout, make_obs) -> None:
    obs = make_obs().fill_floor().portal((6.0, 2.0)).build()
    wrapped = RouteStateWrapper(_FakeAshCrownEnv(layout, obs))
    out, _ = wrapped.reset()
    features = _features(out, layout.obs_len)
    bearing = features[GOAL_BEARING_OFFSET : GOAL_BEARING_OFFSET + 2]
    assert float(np.hypot(*bearing)) <= 1.0 + 1e-6
    distance = features[GOAL_BEARING_OFFSET + 2]
    assert 0.0 <= distance <= 1.0
    assert features[PORTAL_KNOWN_OFFSET] == 1.0, "the default layout exposes the portal"


# --------------------------------------------------------------------------- #
# Metadata refusal
# --------------------------------------------------------------------------- #
def test_verify_metadata_refuses_feature_and_mask_mismatch() -> None:
    from ashcrown_rl.train import MetadataMismatch, verify_metadata

    base = {
        "protocol": 1,
        "obs_schema": "ashcrown-obs-v2",
        "layout_hash": "abc",
        "observation_config": {"obs_grid": True},
        "feature_schema": FEATURE_SCHEMA,
        "feature_hash": FEATURE_HASH,
        "action_mask": True,
        "frame_stack": 1,
        "obs_len": 3254,
        "policy_obs_len": 3276,
    }
    verify_metadata(
        base,
        protocol=1,
        obs_schema="ashcrown-obs-v2",
        layout_hash="abc",
        observation_config={"obs_grid": True},
        feature_schema=FEATURE_SCHEMA,
        feature_hash=FEATURE_HASH,
        action_mask=True,
        obs_len=3254,
    )
    with pytest.raises(MetadataMismatch):
        verify_metadata(
            base,
            protocol=1,
            obs_schema="ashcrown-obs-v2",
            layout_hash="abc",
            observation_config={"obs_grid": True},
            feature_schema="none",
            feature_hash="",
            action_mask=False,
            obs_len=3254,
        )
    with pytest.raises(MetadataMismatch):
        verify_metadata(
            base,
            protocol=1,
            obs_schema="ashcrown-obs-v2",
            layout_hash="abc",
            observation_config={"obs_grid": True},
            feature_schema=FEATURE_SCHEMA,
            feature_hash="0" * 64,
            action_mask=True,
            obs_len=3254,
        )
    with pytest.raises(MetadataMismatch):
        verify_metadata(
            base,
            protocol=1,
            obs_schema="ashcrown-obs-v2",
            layout_hash="abc",
            observation_config={"obs_grid": True},
            feature_schema=FEATURE_SCHEMA,
            feature_hash=FEATURE_HASH,
            action_mask=False,
            obs_len=3254,
        )


def test_old_checkpoints_load_as_none_and_off() -> None:
    from ashcrown_rl.train import MetadataMismatch, verify_metadata

    old = {
        "protocol": 1,
        "obs_schema": "ashcrown-obs-v2",
        "layout_hash": "abc",
        "observation_config": {"obs_grid": True},
        "obs_len": 3254,
        "policy_obs_len": 3254,
    }
    # No feature keys -> "none" / mask off; a single-frame policy matches.
    verify_metadata(
        old,
        protocol=1,
        obs_schema="ashcrown-obs-v2",
        layout_hash="abc",
        observation_config={"obs_grid": True},
        feature_schema="none",
        feature_hash="",
        action_mask=False,
        obs_len=3254,
    )
    with pytest.raises(MetadataMismatch):
        verify_metadata(
            old,
            protocol=1,
            obs_schema="ashcrown-obs-v2",
            layout_hash="abc",
            observation_config={"obs_grid": True},
            feature_schema=FEATURE_SCHEMA,
            feature_hash=FEATURE_HASH,
            action_mask=False,
            obs_len=3254,
        )


# --------------------------------------------------------------------------- #
# Action-mask logic (needs torch/SB3)
# --------------------------------------------------------------------------- #
def _masked_model():
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    import torch as th  # noqa: PLC0415
    from stable_baselines3 import PPO  # noqa: PLC0415
    from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: PLC0415

    from ashcrown_rl.sb3_train import MaskedActorCriticPolicy  # noqa: PLC0415

    class _MaskEnv(gym.Env):
        observation_space = gym.spaces.Box(-1.0, 1.0, (FEATURE_LEN,), dtype=np.float32)
        action_space = gym.spaces.MultiDiscrete([9, 2, 2])

        def reset(self, *, seed=None, options=None):
            return np.zeros(FEATURE_LEN, np.float32), {}

        def step(self, action):
            return np.zeros(FEATURE_LEN, np.float32), 0.0, False, False, {}

    model = PPO(
        policy=MaskedActorCriticPolicy,
        env=DummyVecEnv([_MaskEnv]),
        device="cpu",
        seed=0,
        verbose=0,
        n_steps=16,
        batch_size=16,
        policy_kwargs={"net_arch": [16]},
    )
    return th, model


def test_action_mask_zeroes_illegal_moves_and_falls_back_when_all_illegal() -> None:
    th, model = _masked_model()
    obs = th.zeros((1, FEATURE_LEN), dtype=th.float32)
    legal = np.zeros(MOVE_LEGAL_SIZE, dtype=np.float32)
    legal[0] = 1.0  # stay
    legal[3] = 1.0  # move 3 legal
    obs[0, MOVE_LEGAL_OFFSET : MOVE_LEGAL_OFFSET + MOVE_LEGAL_SIZE] = th.tensor(legal)

    distribution = model.policy.get_distribution(obs).distribution
    move_probs = distribution[0].probs[0].detach().numpy()
    assert move_probs[3] > 0.0
    assert move_probs[0] > 0.0
    for illegal in (1, 2, 4, 5, 6, 7, 8):
        assert move_probs[illegal] == 0.0, f"move {illegal} should be masked out"

    # All moves illegal -> fall back to the unmasked softmax (no -inf).
    all_illegal = th.zeros((1, FEATURE_LEN), dtype=th.float32)
    distribution2 = model.policy.get_distribution(all_illegal).distribution
    move_probs2 = distribution2[0].probs[0].detach().numpy()
    assert np.all(move_probs2 > 0.0), "the fallback keeps every move legal"
    assert move_probs2.sum() == pytest.approx(1.0)


def test_action_mask_requires_route_state() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from ashcrown_rl.train import train_ppo  # noqa: PLC0415

    with pytest.raises(ValueError, match="action-mask"):
        train_ppo(
            n_envs=1,
            total_steps=8,
            seed=1,
            env_kwargs={"level": 1, "frame_skip": 4},
            checkpoint_dir=Path("/tmp/nonexistent"),
            log_csv=Path("/tmp/nonexistent.csv"),
            command="test",
            algorithm={"name": "PPO"},
            route_state=False,
            action_mask=True,
        )
