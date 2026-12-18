"""Training-side route-state observation wrapper and action mask (RL-9).

RL-7 measured why the behaviour-cloned student plateaus at 0-1/10 level-1
clears: the heuristic's labels are ~39 % *route-plan* decisions (a function of
the ``NavMap`` / explore-target memory) that a stateless Markov observation
cannot carry, and the student's systematic ±45° move errors walk it into walls.

This module is the **decided** fix (`docs/07` §9.x): a training-side,
observation-derived feature wrapper. It is *not* privileged ground truth — every
feature is computed only from the observations/info the policy already receives,
by the same navigation-memory code the expert uses
(:class:`~ashcrown_rl.navmap.NavMemory`), so it is legal at evaluation time.

``RouteStateWrapper`` maintains the expert's navigation memory per environment
(reused ``NavMap`` + ``NavMemory``), resets it on episode reset, and appends a
fixed 22-float feature block to the base ``ashcrown-obs-v2`` observation:

+------------------------+------+--------------------------------------------+
| feature                | size | meaning                                    |
+========================+======+============================================+
| ``route_move_onehot``  | 9    | the move the nav layer would take now      |
| ``goal_bearing``       | 2    | unit screen vector to the nav/explore goal |
| ``goal_distance``      | 1    | goal distance in cells, clipped to [0, 1]  |
| ``move_legal``         | 9    | 1 if that move's target cell is free       |
| ``portal_known``       | 1    | 1 when the observation exposes the portal  |
+------------------------+------+--------------------------------------------+

The base Godot observation is **unchanged** (no schema/layout change): the
block is appended on the Python side, so the handshake ``layout_hash`` still
matches. The feature block is versioned independently
(``ashcrown-route-v1``) with its own length constant and a hash, recorded in
every checkpoint sidecar and refused on mismatch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np

from .navmap import NavMemory
from .spaces import Layout, screen_delta, step_is_free

#: The feature-block schema id (its own version line, independent of the obs).
FEATURE_SCHEMA = "ashcrown-route-v1"

#: Feature block layout (appended to the base observation, in this order).
ROUTE_MOVE_SIZE = 9
GOAL_BEARING_SIZE = 2
GOAL_DISTANCE_SIZE = 1
MOVE_LEGAL_SIZE = 9
PORTAL_KNOWN_SIZE = 1

ROUTE_MOVE_OFFSET = 0
GOAL_BEARING_OFFSET = ROUTE_MOVE_OFFSET + ROUTE_MOVE_SIZE  # 9
GOAL_DISTANCE_OFFSET = GOAL_BEARING_OFFSET + GOAL_BEARING_SIZE  # 11
MOVE_LEGAL_OFFSET = GOAL_DISTANCE_OFFSET + GOAL_DISTANCE_SIZE  # 12
PORTAL_KNOWN_OFFSET = MOVE_LEGAL_OFFSET + MOVE_LEGAL_SIZE  # 21

#: Total floats of the route feature block.
FEATURE_LEN = PORTAL_KNOWN_OFFSET + PORTAL_KNOWN_SIZE  # 22

#: ``goal_distance`` normalisation: ``clip(cells / scale, 0, 1)``. The level-1
#: floor is ~34 cells across, so a scale of 20 keeps the typical 2-15-cell goal
#: distances well inside [0, 1] while the clip guards far goals.
GOAL_DISTANCE_SCALE_CELLS = 20.0

#: Canonical feature description the hash pins (layout + normalisation).
_FEATURE_SPEC = {
    "schema": FEATURE_SCHEMA,
    "route_move_onehot": ROUTE_MOVE_SIZE,
    "goal_bearing": GOAL_BEARING_SIZE,
    "goal_distance": GOAL_DISTANCE_SIZE,
    "move_legal": MOVE_LEGAL_SIZE,
    "portal_known": PORTAL_KNOWN_SIZE,
    "goal_distance_scale_cells": GOAL_DISTANCE_SCALE_CELLS,
}

#: SHA-256 of the canonical feature spec (recorded in every checkpoint sidecar).
FEATURE_HASH = hashlib.sha256(
    json.dumps(_FEATURE_SPEC, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def route_obs_len(base_obs_len: int) -> int:
    """The observation length with the route feature block appended."""
    return int(base_obs_len) + FEATURE_LEN


def route_policy_obs_len(base_obs_len: int, frame_stack: int) -> int:
    """The policy input length with route features and observation history."""
    from .history import resolve_frame_stack  # noqa: PLC0415 - keep import graph light

    return resolve_frame_stack(frame_stack) * route_obs_len(int(base_obs_len))


def feature_schema_from(value: Any) -> str:
    """Resolve a ``--route-state`` value to the canonical schema id.

    ``None``/``False``/``"none"`` → ``"none"``; ``True``/the schema id (or a
    friendly alias) → ``"ashcrown-route-v1"``. Other strings pass through so a
    checkpoint carrying a future schema still round-trips and can be refused by
    name.
    """
    if value is None or value is False or value == "none":
        return "none"
    if value is True or value in (FEATURE_SCHEMA, "route", "route-state", "route_state"):
        return FEATURE_SCHEMA
    if isinstance(value, str) and value:
        return str(value)
    return FEATURE_SCHEMA if bool(value) else "none"


def feature_hash_for(schema: str) -> str:
    """The feature hash for ``schema`` (``""`` for ``"none"``)."""
    return FEATURE_HASH if schema == FEATURE_SCHEMA else ""


def feature_config(*, route_state: Any, action_mask: Any) -> dict[str, Any]:
    """The checkpoint-sidecar fields that pin the route feature + action mask."""
    schema = feature_schema_from(route_state)
    return {
        "feature_schema": schema,
        "feature_hash": feature_hash_for(schema),
        "feature_len": FEATURE_LEN if schema != "none" else 0,
        "action_mask": bool(action_mask),
    }


def move_legal_vector(layout: Layout, grid: np.ndarray) -> np.ndarray:
    """The 9-entry ``move_legal`` mask from the local grid (stay is always 1).

    Move ``i`` is legal iff its target cell is free per the observation grid
    (``step_is_free`` semantics from the player's cell); the stay action (0) is
    always legal.
    """
    legal = np.ones(ROUTE_MOVE_SIZE, dtype=np.float32)
    for spec in layout.actions:
        if spec.index == 0:
            continue
        legal[spec.index] = 1.0 if step_is_free(layout, grid, spec.grid) else 0.0
    return legal


class RouteStateWrapper(gym.ObservationWrapper):
    """Append the expert's route state to every observation (RL-9).

    One wrapper per environment. It keeps a
    :class:`~ashcrown_rl.navmap.NavMemory` — the exact navigation memory the
    heuristic demonstrator uses — updates it once per decision window and
    resets it on episode reset, then appends the 22-float feature block.

    The wrapper must sit **inside** the frame-stack wrapper (so each stacked
    frame carries the feature block) and **around** the raw env (so it reads the
    base observation and ``info``). The appended features are all in [-1, 1],
    matching the base observation clamp.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        base = self.env.observation_space
        if not isinstance(base, gym.spaces.Box) or len(base.shape) != 1:
            raise TypeError(f"RouteStateWrapper needs a flat Box observation, got {base!r}")
        layout = self.unwrapped.layout
        if not isinstance(layout, Layout):
            raise TypeError("RouteStateWrapper needs an AshCrownEnv underneath")
        if not layout.grid_enabled:
            raise ValueError("RouteStateWrapper needs obs_grid=True (move_legal uses the grid)")
        self._layout = layout
        self._base_obs_len = int(base.shape[0])
        self._memory = NavMemory(layout)
        low = np.concatenate([base.low, np.full(FEATURE_LEN, -1.0, dtype=np.float32)])
        high = np.concatenate([base.high, np.full(FEATURE_LEN, 1.0, dtype=np.float32)])
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def __getattr__(self, name: str) -> Any:
        """Forward engine attributes (``layout``, ``frame_skip``, ``hello``…).

        Gymnasium 1.x no longer delegates arbitrary attributes through
        wrappers; the sequential evaluator and the worker read ``env.layout`` /
        ``env.frame_skip`` directly, so forward them to the wrapped env.
        """
        env = self.__dict__.get("env")
        if env is None:
            raise AttributeError(name)
        return env.get_wrapper_attr(name)

    # -- introspection ------------------------------------------------------ #
    @property
    def feature_schema(self) -> str:
        """The feature schema this wrapper appends."""
        return FEATURE_SCHEMA

    @property
    def feature_hash(self) -> str:
        """The hash of the feature layout this wrapper appends."""
        return FEATURE_HASH

    @property
    def base_obs_len(self) -> int:
        """The base (engine) observation length without the feature block."""
        return self._base_obs_len

    # -- Gym API ------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self._memory = NavMemory(self._layout)
        obs, info = self.env.reset(seed=seed, options=options)
        features = self._features(obs, info)
        info = dict(info)
        info["feature_schema"] = FEATURE_SCHEMA
        info["feature_hash"] = FEATURE_HASH
        info["route_state"] = self._summary(features)
        return self._append(obs, features), info

    def step(self, action: Any):
        obs, reward, terminated, truncated, info = self.env.step(action)
        features = self._features(obs, info)
        info = dict(info)
        info["feature_schema"] = FEATURE_SCHEMA
        info["feature_hash"] = FEATURE_HASH
        info["route_state"] = self._summary(features)
        return self._append(obs, features), reward, terminated, truncated, info

    def observation(self, observation: Any) -> np.ndarray:
        """Transform without memory updates (completeness only)."""
        return self._append(observation, np.zeros(FEATURE_LEN, dtype=np.float32))

    # -- internals ---------------------------------------------------------- #
    def _features(self, obs: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        decision = self._memory.update_and_step(obs, info)
        move = 0
        if decision.step is not None:
            index = self._layout.move_for_grid_step(decision.step)
            if index is not None:
                move = int(index)
        onehot = np.zeros(ROUTE_MOVE_SIZE, dtype=np.float32)
        onehot[move] = 1.0
        bearing, distance = self._goal_features(decision.goal)
        grid = self._layout.grid(obs)
        features = np.concatenate(
            [
                onehot,
                bearing,
                np.array([distance], dtype=np.float32),
                move_legal_vector(self._layout, grid),
                np.array([self._portal_known()], dtype=np.float32),
            ]
        )
        return features.astype(np.float32)

    def _goal_features(self, goal: tuple[int, int] | None) -> tuple[np.ndarray, float]:
        if goal is None:
            return np.zeros(GOAL_BEARING_SIZE, dtype=np.float32), 0.0
        player = self._memory.map.player
        delta = screen_delta((goal[0] - player[0], goal[1] - player[1]))
        distance = float(np.hypot(*delta))
        if distance <= 1e-9:
            bearing = np.zeros(GOAL_BEARING_SIZE, dtype=np.float32)
        else:
            bearing = (delta / distance).astype(np.float32)
        return bearing, float(min(distance / GOAL_DISTANCE_SCALE_CELLS, 1.0))

    def _portal_known(self) -> float:
        """1.0 when the observation exposes the portal position."""
        return 1.0 if self._layout.observation_config.get("expose_portal", True) else 0.0

    @staticmethod
    def _append(obs: Any, features: np.ndarray) -> np.ndarray:
        return np.concatenate([np.asarray(obs, dtype=np.float32).reshape(-1), features]).astype(
            np.float32
        )

    @staticmethod
    def _summary(features: np.ndarray) -> dict[str, Any]:
        return {
            "route_move": int(np.argmax(features[ROUTE_MOVE_OFFSET:GOAL_BEARING_OFFSET])),
            "goal_bearing": [
                float(features[GOAL_BEARING_OFFSET]),
                float(features[GOAL_BEARING_OFFSET + 1]),
            ],
            "goal_distance": float(features[GOAL_DISTANCE_OFFSET]),
            "portal_known": float(features[PORTAL_KNOWN_OFFSET]),
        }


def wrap_route_state(env: gym.Env, route_state: Any) -> gym.Env:
    """Wrap ``env`` with :class:`RouteStateWrapper` when ``route_state`` is on."""
    return env if feature_schema_from(route_state) == "none" else RouteStateWrapper(env)


__all__ = [
    "FEATURE_HASH",
    "FEATURE_LEN",
    "FEATURE_SCHEMA",
    "GOAL_BEARING_OFFSET",
    "GOAL_BEARING_SIZE",
    "GOAL_DISTANCE_OFFSET",
    "GOAL_DISTANCE_SCALE_CELLS",
    "GOAL_DISTANCE_SIZE",
    "MOVE_LEGAL_OFFSET",
    "MOVE_LEGAL_SIZE",
    "PORTAL_KNOWN_OFFSET",
    "PORTAL_KNOWN_SIZE",
    "ROUTE_MOVE_OFFSET",
    "ROUTE_MOVE_SIZE",
    "RouteStateWrapper",
    "feature_config",
    "feature_hash_for",
    "feature_schema_from",
    "move_legal_vector",
    "route_obs_len",
    "route_policy_obs_len",
    "wrap_route_state",
]
