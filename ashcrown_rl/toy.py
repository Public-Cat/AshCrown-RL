"""Training-side toy observation wrapper and reward shaping (RL-10 Phase A).

The bot exists to help tune the game by observing it, so full-map knowledge is
explicitly allowed (owner decision 2026-12-18), but the model always controls
attacking itself — nothing is automated. This wrapper builds a compact,
named-feature observation on top of an :class:`~ashcrown_rl.env.AshCrownEnv`
launched with ``obs_grid=false, obs_compass=true``:

* the full compass block (25 floats, route/goal physics assists);
* selected player features (hp, facing, state, attack progress/hitbox/queued,
  reach, velocity, knocked back);
* 4 nearest enemies (present, type scalar, relative position, distance,
  bearing, hp, state scalar, windup remaining, cooldown, reach, facing);
* 2 nearest hazards (the full 8-float slot);
* ``enemies_alive`` and ``portal_active``;
* short memory: the last 4 moves one-hot, net displacement over the last 2 s
  and the engine ``stuck`` flag.

The action space is ``MultiDiscrete([9, 2])`` = move × attack (interact is
removed, always 0). The reward is the engine reward plus potential-based
shaping ``k * (gamma * phi(s') - phi(s))`` with ``phi = -walking_distance``
(walking distance in cells, from ``info.compass``), zero on any step where the
goal id changes and on terminals, reported as ``info["shaping_reward"]``.

The shaping gamma is **1.0** (the potential difference ``phi(s') - phi(s)``),
not the training discount: with ``phi = -walking_distance < 0`` and ``gamma <
1``, the standard form ``gamma * phi(s') - phi(s)`` pays ``k * phi * (gamma -
1) > 0`` for *staying still* (proportional to distance from the goal), so PPO
converges to a no-op move-0 policy and never reaches the portal (measured in
RL-10 Phase A: 0 clears over 300k steps). ``gamma = 1.0`` removes that spurious
no-op reward while keeping the potential's directional gradient; the PPO value
function still uses its own (``--gamma``) discount.

**Both ``k`` and the shaping gamma are PROVISIONAL**: navigation training was
not completed (stopped at the owner's request), and undiscounted shaping under
a discounted objective is not strictly policy-invariant — the telescoped shaped
return gains a boundary term. They are the current defaults for the follow-up
navigation run, not a validated recipe.

The base ``ashcrown-obs-v2`` layout (and its ``layout_hash``) is unchanged —
the wrapper replaces the observation on the Python side only, and versions its
vector independently (``ashcrown-toy-v1`` + a SHA-256 hash) in every checkpoint
sidecar, refused on mismatch (the RL-9 pattern).
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np

from .spaces import COMPASS, ENEMIES, GLOBAL, HAZARDS, PLAYER, Layout

#: The toy feature-block schema id (its own version line, independent of the obs).
TOY_SCHEMA = "ashcrown-toy-v1"

#: Feature sizes (see the module docstring).
COMPASS_SIZE = 25
PLAYER_SIZE = 14
ENEMY_SIZE = 14
N_ENEMIES = 4
HAZARD_SIZE = 8
N_HAZARDS = 2
GLOBAL_SIZE = 2
MOVE_HISTORY = 4
MOVE_HEAD = 9
DISPLACEMENT_SIZE = 2
STUCK_SIZE = 1

COMPASS_OFFSET = 0
PLAYER_OFFSET = COMPASS_OFFSET + COMPASS_SIZE
ENEMY_OFFSET = PLAYER_OFFSET + PLAYER_SIZE
HAZARD_OFFSET = ENEMY_OFFSET + N_ENEMIES * ENEMY_SIZE
GLOBAL_OFFSET = HAZARD_OFFSET + N_HAZARDS * HAZARD_SIZE
MEMORY_OFFSET = GLOBAL_OFFSET + GLOBAL_SIZE
MOVE_ONESHOT_OFFSET = 0
DISPLACEMENT_OFFSET = MOVE_HISTORY * MOVE_HEAD
STUCK_OFFSET = DISPLACEMENT_OFFSET + DISPLACEMENT_SIZE
MEMORY_SIZE = DISPLACEMENT_OFFSET + DISPLACEMENT_SIZE + STUCK_SIZE

#: ``move_clear_1..8`` sit inside the compass block (the toy vector's prefix).
MOVE_CLEAR_OFFSET = 7
MOVE_CLEAR_SIZE = 8

#: Total floats of the toy observation vector.
TOY_LEN = MEMORY_OFFSET + MEMORY_SIZE  # 152

#: Net-displacement window (game seconds) and pixel normalisation.
DISPLACEMENT_WINDOW_S = 2.0
DISPLACEMENT_SCALE_PX = 256.0

#: Shaping gamma: 1.0 (the potential difference ``phi(s') - phi(s)``), see the
#: module docstring. **PROVISIONAL** — navigation training was not completed,
#: and undiscounted shaping under a discounted objective is not strictly
#: policy-invariant (the standard form ``gamma * phi(s') - phi(s)`` pays a
#: spurious no-op reward for ``phi < 0``).
GAMMA_DEFAULT = 1.0
#: Shaping gain: a full level-1 walk (~51 cells) is worth ``k * 51`` ≈ 5 points.
#: **PROVISIONAL** (see above).
K_DEFAULT = 0.1

#: Canonical feature description the hash pins (layout + normalisation).
_FEATURE_SPEC = {
    "schema": TOY_SCHEMA,
    "compass": COMPASS_SIZE,
    "player": PLAYER_SIZE,
    "enemies": [N_ENEMIES, ENEMY_SIZE],
    "hazards": [N_HAZARDS, HAZARD_SIZE],
    "global": GLOBAL_SIZE,
    "memory": {
        "moves": MOVE_HISTORY,
        "move_head": MOVE_HEAD,
        "displacement": DISPLACEMENT_SIZE,
        "stuck": STUCK_SIZE,
    },
    "displacement_window_s": DISPLACEMENT_WINDOW_S,
    "displacement_scale_px": DISPLACEMENT_SCALE_PX,
}

#: SHA-256 of the canonical feature spec (recorded in every checkpoint sidecar).
TOY_HASH = hashlib.sha256(
    json.dumps(_FEATURE_SPEC, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def toy_obs_len(base_obs_len: int) -> int:
    """The toy observation length (the base length is replaced, not appended)."""
    del base_obs_len
    return TOY_LEN


def toy_policy_obs_len(frame_stack: int) -> int:
    """The policy input length with toy features and observation history."""
    from .history import resolve_frame_stack  # noqa: PLC0415 - keep import graph light

    return resolve_frame_stack(frame_stack) * TOY_LEN


def toy_feature_schema_from(value: Any) -> str:
    """Resolve a ``--toy`` value to the canonical schema id.

    ``None``/``False``/``"none"`` → ``"none"``; ``True``/the schema id (or a
    friendly alias) → ``"ashcrown-toy-v1"``. Other strings pass through so a
    checkpoint carrying a future schema still round-trips and can be refused by
    name.
    """
    if value is None or value is False or value == "none":
        return "none"
    if value is True or value in (TOY_SCHEMA, "toy"):
        return TOY_SCHEMA
    if isinstance(value, str) and value:
        return str(value)
    return TOY_SCHEMA if bool(value) else "none"


def toy_feature_hash_for(schema: str) -> str:
    """The feature hash for ``schema`` (``""`` for ``"none"``)."""
    return TOY_HASH if schema == TOY_SCHEMA else ""


def toy_feature_config(*, toy: Any, toy_mask: Any) -> dict[str, Any]:
    """The checkpoint-sidecar fields that pin the toy feature + action mask."""
    schema = toy_feature_schema_from(toy)
    return {
        "feature_schema": schema,
        "feature_hash": toy_feature_hash_for(schema),
        "feature_len": TOY_LEN if schema != "none" else 0,
        "toy_mask": bool(toy_mask),
    }


def _named(row: np.ndarray, index: Mapping[str, int], name: str) -> float:
    return float(row[index[name]])


def _type_scalar(layout: Layout, row: np.ndarray, index: Mapping[str, int]) -> float:
    for i, name in enumerate(layout.enemy_types):
        if row[index[f"type_{name}"]] >= 0.5:
            return float(i) / float(max(len(layout.enemy_types) - 1, 1))
    return 0.0


def _state_scalar(layout: Layout, row: np.ndarray, index: Mapping[str, int]) -> float:
    for i, name in enumerate(layout.enemy_states):
        if row[index[f"state_{name}"]] >= 0.5:
            return float(i) / float(max(len(layout.enemy_states) - 1, 1))
    return 0.0


def _player_features(layout: Layout, obs: np.ndarray) -> np.ndarray:
    block = layout.block(PLAYER)
    row = layout.slice(obs, PLAYER)
    index = {name: i for i, name in enumerate(block.fields)}
    out = np.zeros(PLAYER_SIZE, dtype=np.float32)
    out[0] = _named(row, index, "hp_frac")
    out[1] = _named(row, index, "facing_sin")
    out[2] = _named(row, index, "facing_cos")
    out[3] = _named(row, index, "state_idle")
    out[4] = _named(row, index, "state_walk")
    out[5] = _named(row, index, "state_attack")
    out[6] = _named(row, index, "state_dead")
    out[7] = _named(row, index, "attack_progress")
    out[8] = _named(row, index, "attack_hitbox_active")
    out[9] = _named(row, index, "attack_queued")
    out[10] = _named(row, index, "attack_reach")
    out[11] = _named(row, index, "velocity_x")
    out[12] = _named(row, index, "velocity_y")
    out[13] = _named(row, index, "knocked_back")
    return out


def _enemy_features(layout: Layout, obs: np.ndarray, slot: int) -> np.ndarray:
    block = layout.block(ENEMIES)
    matrix = layout.matrix(obs, ENEMIES)
    row = matrix[slot]
    index = {name: i for i, name in enumerate(block.fields)}
    out = np.zeros(ENEMY_SIZE, dtype=np.float32)
    out[0] = _named(row, index, "present")
    out[1] = _type_scalar(layout, row, index)
    out[2] = _named(row, index, "rel_x")
    out[3] = _named(row, index, "rel_y")
    out[4] = _named(row, index, "distance")
    out[5] = _named(row, index, "bearing_sin")
    out[6] = _named(row, index, "bearing_cos")
    out[7] = _named(row, index, "hp_frac")
    out[8] = _state_scalar(layout, row, index)
    out[9] = _named(row, index, "windup_remaining")
    out[10] = _named(row, index, "attack_cooldown")
    out[11] = _named(row, index, "attack_reach")
    out[12] = _named(row, index, "facing_sin")
    out[13] = _named(row, index, "facing_cos")
    return out


def _hazard_features(layout: Layout, obs: np.ndarray, slot: int) -> np.ndarray:
    return layout.matrix(obs, HAZARDS)[slot].astype(np.float32)


class ToyWrapper(gym.Wrapper):
    """Replace the observation with the toy vector and shape the reward (RL-10).

    One wrapper per environment. The base env must be launched with
    ``obs_grid=false, obs_compass=true``. The wrapper keeps short memory (last
    4 moves, net displacement over 2 s) and the shaping potential, resets them
    on episode reset, and maps ``[move, attack]`` actions onto the engine's
    ``[move, attack, interact=0]``.

    The wrapper must sit **inside** the frame-stack wrapper (so each stacked
    frame carries the toy vector) and **around** the raw env.
    """

    def __init__(self, env: gym.Env, *, gamma: float = GAMMA_DEFAULT, k: float = K_DEFAULT) -> None:
        super().__init__(env)
        base = self.env.observation_space
        if not isinstance(base, gym.spaces.Box) or len(base.shape) != 1:
            raise TypeError(f"ToyWrapper needs a flat Box observation, got {base!r}")
        layout = self.unwrapped.layout
        if not isinstance(layout, Layout):
            raise TypeError("ToyWrapper needs an AshCrownEnv underneath")
        if layout.grid_enabled:
            raise ValueError("ToyWrapper needs obs_grid=False")
        if not layout.has_block(COMPASS):
            raise ValueError("ToyWrapper needs obs_compass=True (the compass block is absent)")
        self._layout = layout
        self._base_obs_len = int(base.shape[0])
        self._gamma = float(gamma)
        self._k = float(k)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(TOY_LEN,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete(np.array([9, 2], dtype=np.int64))
        self._move_history: deque[int] = deque([0] * MOVE_HISTORY, maxlen=MOVE_HISTORY)
        self._pos_history: deque[tuple[float, float, float]] = deque()
        self._prev_phi = 0.0
        self._prev_goal_id: str | None = None

    def __getattr__(self, name: str) -> Any:
        """Forward engine attributes (``layout``, ``frame_skip``, ``hello``…)."""
        env = self.__dict__.get("env")
        if env is None:
            raise AttributeError(name)
        return env.get_wrapper_attr(name)

    # -- introspection ------------------------------------------------------ #
    @property
    def feature_schema(self) -> str:
        return TOY_SCHEMA

    @property
    def feature_hash(self) -> str:
        return TOY_HASH

    @property
    def is_toy(self) -> bool:
        """True so the evaluator skips base-layout velocity travel on the toy vec."""
        return True

    # -- Gym API ------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._move_history = deque([0] * MOVE_HISTORY, maxlen=MOVE_HISTORY)
        self._pos_history.clear()
        compass = (info or {}).get("compass") or {}
        self._prev_phi = -float(
            compass.get("goal_distance_smooth", compass.get("goal_distance_cells", 0.0))
        )
        self._prev_goal_id = compass.get("goal_id", "")
        info = dict(info)
        info["feature_schema"] = TOY_SCHEMA
        info["feature_hash"] = TOY_HASH
        info["shaping_reward"] = 0.0
        return self._build(obs, info), info

    def step(self, action: Any):
        base_action = self._to_base_action(action)
        obs, reward, terminated, truncated, info = self.env.step(base_action)
        compass = (info or {}).get("compass") or {}
        goal_id = compass.get("goal_id", "")
        phi_new = -float(
            compass.get("goal_distance_smooth", compass.get("goal_distance_cells", 0.0))
        )
        goal_changed = goal_id != self._prev_goal_id
        shaping = 0.0
        if not terminated and not truncated and not goal_changed:
            shaping = self._k * (self._gamma * phi_new - self._prev_phi)
        self._prev_phi = phi_new
        self._prev_goal_id = goal_id
        # The action's move becomes part of the memory for the next decision.
        self._move_history.append(int(base_action[0]))
        info = dict(info)
        info["feature_schema"] = TOY_SCHEMA
        info["feature_hash"] = TOY_HASH
        info["shaping_reward"] = float(shaping)
        return self._build(obs, info), float(reward) + float(shaping), terminated, truncated, info

    # -- internals ---------------------------------------------------------- #
    def _to_base_action(self, action: Any) -> list[int]:
        try:
            value = np.asarray(action, dtype=np.int64).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"action must be [move, attack], got {action!r}") from exc
        if value.size != 2:
            raise ValueError(f"action must have 2 components, got {value.size}")
        if not bool(self.action_space.contains(value)):
            raise ValueError(f"action {value.tolist()} is outside MultiDiscrete([9, 2])")
        return [int(value[0]), int(value[1]), 0]

    def _build(self, obs: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        self._update_position(info)
        vector = np.zeros(TOY_LEN, dtype=np.float32)
        vector[COMPASS_OFFSET : COMPASS_OFFSET + COMPASS_SIZE] = self._layout.slice(obs, COMPASS)
        vector[PLAYER_OFFSET : PLAYER_OFFSET + PLAYER_SIZE] = _player_features(self._layout, obs)
        for slot in range(N_ENEMIES):
            start = ENEMY_OFFSET + slot * ENEMY_SIZE
            vector[start : start + ENEMY_SIZE] = _enemy_features(self._layout, obs, slot)
        for slot in range(N_HAZARDS):
            start = HAZARD_OFFSET + slot * HAZARD_SIZE
            vector[start : start + HAZARD_SIZE] = _hazard_features(self._layout, obs, slot)
        vector[GLOBAL_OFFSET] = self._layout.value(obs, GLOBAL, "enemies_alive")
        vector[GLOBAL_OFFSET + 1] = self._layout.value(obs, GLOBAL, "portal_active")
        vector[MEMORY_OFFSET : MEMORY_OFFSET + MEMORY_SIZE] = self._memory(info)
        return vector

    def _memory(self, info: Mapping[str, Any]) -> np.ndarray:
        memory = np.zeros(MEMORY_SIZE, dtype=np.float32)
        for i, move in enumerate(self._move_history):
            onehot = np.zeros(MOVE_HEAD, dtype=np.float32)
            onehot[int(move)] = 1.0
            start = MOVE_ONESHOT_OFFSET + i * MOVE_HEAD
            memory[start : start + MOVE_HEAD] = onehot
        memory[DISPLACEMENT_OFFSET : DISPLACEMENT_OFFSET + DISPLACEMENT_SIZE] = self._displacement()
        memory[STUCK_OFFSET] = 1.0 if bool(info.get("stuck", False)) else 0.0
        return memory

    def _update_position(self, info: Mapping[str, Any]) -> None:
        seconds = float(info.get("game_seconds", 0.0))
        position = info.get("player_position") or [0.0, 0.0]
        x = float(position[0])
        y = float(position[1])
        self._pos_history.append((seconds, x, y))
        while self._pos_history and seconds - self._pos_history[0][0] > DISPLACEMENT_WINDOW_S:
            self._pos_history.popleft()

    def _displacement(self) -> np.ndarray:
        if len(self._pos_history) < 2:
            return np.zeros(DISPLACEMENT_SIZE, dtype=np.float32)
        _, x0, y0 = self._pos_history[0]
        _, x1, y1 = self._pos_history[-1]
        displacement = np.array(
            [(x1 - x0) / DISPLACEMENT_SCALE_PX, (y1 - y0) / DISPLACEMENT_SCALE_PX],
            dtype=np.float32,
        )
        return np.clip(displacement, -1.0, 1.0)


def wrap_toy(
    env: gym.Env, toy: Any, *, gamma: float = GAMMA_DEFAULT, k: float = K_DEFAULT
) -> gym.Env:
    """Wrap ``env`` with :class:`ToyWrapper` when ``toy`` is on."""
    return env if toy_feature_schema_from(toy) == "none" else ToyWrapper(env, gamma=gamma, k=k)


__all__ = [
    "COMPASS_OFFSET",
    "COMPASS_SIZE",
    "DISPLACEMENT_OFFSET",
    "DISPLACEMENT_SCALE_PX",
    "DISPLACEMENT_WINDOW_S",
    "ENEMY_OFFSET",
    "ENEMY_SIZE",
    "GAMMA_DEFAULT",
    "GLOBAL_OFFSET",
    "GLOBAL_SIZE",
    "HAZARD_OFFSET",
    "HAZARD_SIZE",
    "K_DEFAULT",
    "MEMORY_OFFSET",
    "MEMORY_SIZE",
    "MOVE_CLEAR_OFFSET",
    "MOVE_CLEAR_SIZE",
    "MOVE_HISTORY",
    "MOVE_HEAD",
    "MOVE_ONESHOT_OFFSET",
    "N_ENEMIES",
    "N_HAZARDS",
    "PLAYER_OFFSET",
    "PLAYER_SIZE",
    "STUCK_OFFSET",
    "STUCK_SIZE",
    "TOY_HASH",
    "TOY_LEN",
    "TOY_SCHEMA",
    "ToyWrapper",
    "toy_feature_config",
    "toy_feature_hash_for",
    "toy_feature_schema_from",
    "toy_obs_len",
    "toy_policy_obs_len",
    "wrap_toy",
]
