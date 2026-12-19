"""The Stable-Baselines3 training stack (RL-7, ``docs/07`` §9.4).

This module is the **optional-extra half** of the training pipeline: everything
here needs ``stable-baselines3`` and ``torch`` (``uv sync --extra train``).
:mod:`ashcrown_rl.train` keeps the numpy-only contract (checkpoint metadata,
curriculum, training-curve math) and re-exports the public names below through a
lazy module ``__getattr__``, so ``import ashcrown_rl.train`` succeeds in a
dev-only environment and only *using* the SB3 pipeline needs the extra (INT-97).

``Sb3AshCrownVecEnv`` adapts the Gymnasium ``AsyncVectorEnv`` that
:func:`~ashcrown_rl.vec.make_vec_env` returns to SB3's ``VecEnv`` interface: one
vector step drives every environment, ``SAME_STEP`` autoresets are translated
into SB3's ``dones`` mask plus an ``episode`` stats block, and terminal details
(``terminal_reason``, ``level``) are kept for the training curve.
:class:`AnchoredPPO` adds the behaviour-cloning anchor update, and
:func:`train_ppo` is the entry point ``examples/train_ppo.py`` calls.
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices

from .env import AshCrownEnv
from .history import policy_obs_len, resolve_frame_stack, wrap_frame_stack
from .route_state import (
    FEATURE_LEN,
    MOVE_LEGAL_OFFSET,
    MOVE_LEGAL_SIZE,
    feature_config,
    route_policy_obs_len,
    wrap_route_state,
)
from .toy import (
    GAMMA_DEFAULT,
    MOVE_CLEAR_OFFSET,
    MOVE_CLEAR_SIZE,
    toy_feature_config,
    toy_policy_obs_len,
    wrap_toy,
)
from .train import (
    CURVE_COLUMNS,
    METADATA_VERSION,
    CurriculumEnv,
    ShapingWrapper,
    _curve_row,
    _env_info,
    _select,
    git_commit,
    write_metadata,
)
from .vec import (
    DEFAULT_CONTEXT,
    AshCrownVectorEnv,
    ProbeSink,
    SeededAshCrownEnv,
    _track_probe_env,
    close_envs,
    make_vec_env,
    worker_seeds,
)


class Sb3AshCrownVecEnv(VecEnv):
    """SB3 ``VecEnv`` over the Gymnasium ``AsyncVectorEnv`` of :func:`make_vec_env`.

    The Gymnasium vector env already handles spawning, seeding and ``SAME_STEP``
    autoreset; this adapter only adds SB3's ``reset``/``step_async``/
    ``step_wait`` shape and turns terminal ``final_info`` blocks into the
    ``episode`` stats SB3 and the training curve consume.
    """

    def __init__(self, vec: AsyncVectorEnv) -> None:
        self.vec = vec
        super().__init__(
            int(vec.num_envs),
            vec.single_observation_space,
            vec.single_action_space,
        )
        self._pending: np.ndarray | None = None
        #: Finished-episode records since the last :meth:`pop_episodes` call.
        self.finished: list[dict[str, Any]] = []
        self._episode_return = np.zeros(self.num_envs, dtype=np.float64)
        self._episode_length = np.zeros(self.num_envs, dtype=np.int64)
        # Per-episode combat counters. The engine reports ``events`` per step and
        # ``kills`` cumulatively, so both are folded here: the RL-7 round-2
        # acceptance gate is "did the policy keep landing hits", which a reward
        # curve alone cannot show.
        self._episode_hits = np.zeros(self.num_envs, dtype=np.int64)
        self._episode_swings = np.zeros(self.num_envs, dtype=np.int64)

    # SB3 requires these delegations ----------------------------------------
    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        """Attribute of each environment (Gymnasium's call returns every worker)."""
        values = list(self.vec.get_attr(attr_name))
        return _select(values, indices, self.num_envs)

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        """Set an attribute on each environment."""
        del attr_name, value, indices
        raise NotImplementedError("Sb3AshCrownVecEnv does not support set_attr")

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        """Call a method on each environment."""
        values = list(self.vec.call(method_name, *method_args, **method_kwargs))
        return _select(values, indices, self.num_envs)

    def env_is_wrapped(self, wrapper_class: type[Any], indices: VecEnvIndices = None) -> list[bool]:
        """No environment is wrapped in an SB3 wrapper (delegation is not needed)."""
        del wrapper_class, indices
        return [False] * self.num_envs

    # SB3 rollout interface --------------------------------------------------
    def reset(self) -> np.ndarray:
        """Reset every environment and return the batched observations."""
        obs, _infos = self.vec.reset()
        self._pending = None
        self._episode_return[:] = 0.0
        self._episode_length[:] = 0
        self._episode_hits[:] = 0
        self._episode_swings[:] = 0
        return np.asarray(obs, dtype=np.float32)

    def step_async(self, actions: np.ndarray) -> None:
        """Queue one batch of actions."""
        self._pending = np.asarray(actions)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step every environment and translate autoresets into SB3's contract."""
        if self._pending is None:
            raise RuntimeError("step_wait() called without step_async()")
        actions = self._pending
        self._pending = None
        obs, rewards, terminated, truncated, vector_infos = self.vec.step(actions)
        rewards = np.asarray(rewards, dtype=np.float32)
        dones = np.logical_or(terminated, truncated)
        self._episode_return += rewards
        self._episode_length += 1
        out_infos: list[dict[str, Any]] = []
        for index in range(self.num_envs):
            info = _env_info(vector_infos, index)
            events = info.get("events") or {}
            self._episode_hits[index] += int(events.get("hits_landed", 0) or 0)
            self._episode_swings[index] += int(events.get("attacks_started", 0) or 0)
            if bool(dones[index]):
                final = dict(info.get("final_info") or {})
                record = {
                    "r": float(self._episode_return[index]),
                    "l": int(self._episode_length[index]),
                    "terminal_reason": str(final.get("terminal_reason", "")),
                    "level": int(final.get("level", 0) or 0),
                    "kills": int(final.get("kills", 0) or 0),
                    "hits_landed": int(self._episode_hits[index]),
                    "attacks_started": int(self._episode_swings[index]),
                    "game_seconds": float(final.get("game_seconds", 0.0) or 0.0),
                }
                self.finished.append(record)
                info["episode"] = {"r": record["r"], "l": record["l"]}
                info["TimeLimit.truncated"] = bool(truncated[index])
                info["terminal_reason"] = record["terminal_reason"]
                info["level"] = record["level"]
                self._episode_return[index] = 0.0
                self._episode_length[index] = 0
                self._episode_hits[index] = 0
                self._episode_swings[index] = 0
            out_infos.append(info)
        return (
            np.asarray(obs, dtype=np.float32),
            rewards,
            dones,
            out_infos,
        )

    def close(self) -> None:
        """Close the Gymnasium vector env (and every Godot process behind it)."""
        self.vec.close()

    # Training-curve support -------------------------------------------------
    def pop_episodes(self) -> list[dict[str, Any]]:
        """Return and clear the episodes finished since the last call."""
        finished = self.finished
        self.finished = []
        return finished


class TrainingCurveCallback(BaseCallback):
    """Append one CSV row per rollout (crash-safe: flushes every row).

    ``entropy``/``policy_loss``/``value_loss`` come from SB3's logger and
    therefore describe the **previous** completed update (the first row has no
    update yet and is written with the last completed one); the episode columns
    describe the rollout that just finished.
    """

    def __init__(self, path: str | Path, adapter: Sb3AshCrownVecEnv) -> None:
        """Open ``path`` for appending and write the header when it is new."""
        super().__init__()
        self.path = Path(path)
        self.adapter = adapter
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        self._header = new_file
        self._started = 0.0

    def _on_training_start(self) -> None:
        self._started = time.perf_counter()

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        self._started = time.perf_counter()

    def _on_rollout_end(self) -> None:
        episodes = self.adapter.pop_episodes()
        row = _curve_row(
            timestep=int(self.model.num_timesteps),
            episodes=episodes,
            logger_values=self.model.logger.name_to_value,
            wall_seconds=time.perf_counter() - self._started,
        )
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CURVE_COLUMNS)
            if self._header:
                writer.writeheader()
                self._header = False
            writer.writerow(row)
            handle.flush()


class MetadataCheckpointCallback(BaseCallback):
    """Save the model plus its metadata sidecar every ``save_freq`` steps."""

    def __init__(
        self,
        save_dir: str | Path,
        *,
        save_freq: int,
        adapter: Sb3AshCrownVecEnv,
        metadata_builder: Callable[[int], dict[str, Any]],
        prefix: str = "ckpt",
    ) -> None:
        """Remember the destination, the cadence and the metadata factory."""
        super().__init__()
        self.save_dir = Path(save_dir)
        self.save_freq = max(int(save_freq), 1)
        self.adapter = adapter
        self.metadata_builder = metadata_builder
        self.prefix = prefix
        self.saved: list[Path] = []
        self._last_saved = 0

    def _on_step(self) -> bool:
        if self.model.num_timesteps - self._last_saved < self.save_freq:
            return True
        self._last_saved = int(self.model.num_timesteps)
        self.save_now(self._last_saved)
        return True

    def save_now(self, timestep: int) -> Path:
        """Save one checkpoint and its metadata, returning the zip path."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        target = self.save_dir / f"{self.prefix}_{int(timestep)}_steps.zip"
        self.model.save(str(target))
        metadata = dict(self.metadata_builder(int(timestep)))
        metadata["checkpoint"] = target.name
        write_metadata(target, metadata)
        self.saved.append(target)
        return target


class AnchoredPPO(PPO):
    """PPO whose update is pulled back toward a reference policy's actions.

    RL-7 round 2 measured that PPO started from a behaviour-cloning warm start
    walks *away* from the cloned combat behaviour as soon as the training-only
    shaping term pays better than fighting (``RL7-report.md`` §5.1). The fix is
    an explicit anchor: after every SB3 update this class takes ``bc_steps``
    extra gradient steps that minimise the cross-entropy between the live action
    heads and the actions ``anchor`` would have taken on the *rollout
    observations that were just collected*, scaled by ``bc_coef``.

    Because the anchor is a real policy rather than a fixed dataset, the
    gradient follows the states the policy actually visits (the DAgger property)
    and cannot be out-grown by a reward-hacking detour: the term is a divergence
    from the reference behaviour, not a bonus for any state.
    """

    def __init__(
        self,
        *args: Any,
        anchor: PPO | None = None,
        bc_coef: float = 0.0,
        bc_steps: int = 1,
        **kwargs: Any,
    ) -> None:
        """Store the anchor policy and the strength of the cloning term."""
        self._anchor = anchor
        self._bc_coef = float(bc_coef)
        self._bc_steps = int(bc_steps)
        self.bc_loss: float = 0.0
        super().__init__(*args, **kwargs)

    def train(self) -> None:
        """Run SB3's PPO update, then the behaviour-cloning anchor steps."""
        super().train()
        anchor = self._anchor
        if anchor is None or self._bc_coef <= 0.0 or self._bc_steps <= 0:
            return
        import torch as th  # noqa: PLC0415 - torch is an optional training extra

        buffer = self.rollout_buffer
        if not buffer.full:
            return
        width = buffer.buffer_size * buffer.n_envs
        self.policy.set_training_mode(True)
        loss = None
        for _ in range(self._bc_steps):
            batch = next(buffer.get(min(int(self.batch_size), width)))
            observations = batch.observations
            with th.no_grad():
                # ``_predict`` is SB3's tensor-side forward (no numpy round trip);
                # for a MultiDiscrete action space it returns ``(n, 3)``.
                target = anchor.policy._predict(observations, deterministic=True)
            heads = self.policy.get_distribution(observations).distribution
            terms = [
                -head.log_prob(target[:, index]).mean()
                for index, head in enumerate(heads[: int(target.shape[1])])
            ]
            loss = terms[0]
            for extra in terms[1:]:
                loss = loss + extra
            self.policy.optimizer.zero_grad()
            (self._bc_coef * loss).backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        if loss is not None:
            self.bc_loss = float(loss.item())
            self.logger.record("train/bc_loss", self.bc_loss)
            self.logger.record("train/bc_coef", self._bc_coef)


# --------------------------------------------------------------------------- #
# Action masking (RL-9)
# --------------------------------------------------------------------------- #
class MaskedActorCriticPolicy(ActorCriticPolicy):
    """ActorCriticPolicy whose move head is masked by ``move_legal`` (RL-9).

    Reads the ``move_legal`` sub-block from the newest frame's route-state
    feature block (the observation tail), sets the move head's logits for
    illegal moves to ``-inf`` before the MultiCategorical distribution is
    built, and falls back to the unmasked logits when every move is illegal.
    The attack/interact heads are never masked. The action space stays
    ``MultiDiscrete([9, 2, 2])``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.action_space, spaces.MultiDiscrete):
            raise ValueError("MaskedActorCriticPolicy needs a MultiDiscrete action space")
        nvec = [int(value) for value in self.action_space.nvec]
        if nvec[0] != MOVE_LEGAL_SIZE:
            raise ValueError(f"move head size {nvec[0]} != move_legal size {MOVE_LEGAL_SIZE}")
        self._move_mask: th.Tensor | None = None

    def _extract_move_mask(self, obs: th.Tensor) -> th.Tensor:
        """The ``(B, 9)`` move_legal block from the flattened observation."""
        flat = obs.reshape(obs.shape[0], -1)
        start = -FEATURE_LEN + MOVE_LEGAL_OFFSET
        return flat[:, start : start + MOVE_LEGAL_SIZE]

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Any:
        mean_actions = self.action_net(latent_pi)
        mask = self._move_mask
        if mask is not None:
            move = mean_actions[:, :MOVE_LEGAL_SIZE]
            legal = mask > 0.5
            any_legal = legal.any(dim=1, keepdim=True)
            masked = th.where(legal, move, th.full_like(move, float("-inf")))
            # If every move is illegal, fall back to the unmasked logits.
            masked = th.where(any_legal.expand_as(masked), masked, move)
            mean_actions = th.cat([masked, mean_actions[:, MOVE_LEGAL_SIZE:]], dim=1)
        return self.action_dist.proba_distribution(action_logits=mean_actions)

    def forward(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        self._move_mask = self._extract_move_mask(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        self._move_mask = self._extract_move_mask(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs: th.Tensor) -> Any:
        self._move_mask = self._extract_move_mask(obs)
        return super().get_distribution(obs)

    def unmasked_distribution(self, obs: th.Tensor) -> Any:
        """The action distribution WITHOUT the move mask (for BC/DAgger fitting).

        Behaviour cloning matches the expert's labels, some of which are the
        NavMap's optimistic steps onto solid props (``move_legal`` marks those
        illegal). Fitting must therefore see the unmasked logits; the mask is
        applied only when the policy *selects* actions (rollout / evaluation).
        """
        features = super().extract_features(obs, self.pi_features_extractor)
        latent_pi = self.mlp_extractor.forward_actor(features)
        return self.action_dist.proba_distribution(action_logits=self.action_net(latent_pi))


class ToyMaskedActorCriticPolicy(ActorCriticPolicy):
    """ActorCriticPolicy whose move head is masked by ``move_clear`` (RL-10).

    Reads the ``move_clear_1..8`` sub-block from the toy vector's compass prefix
    (offset [constant MOVE_CLEAR_OFFSET]) and prepends a stay-always-legal entry
    to get the 9-entry move mask, then sets the move head's logits for blocked
    moves to ``-inf`` before the MultiCategorical distribution is built (all-
    blocked falls back to the unmasked logits). The attack head is never masked
    and the action space stays ``MultiDiscrete([9, 2])``.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not isinstance(self.action_space, spaces.MultiDiscrete):
            raise ValueError("ToyMaskedActorCriticPolicy needs a MultiDiscrete action space")
        nvec = [int(value) for value in self.action_space.nvec]
        if nvec[0] != MOVE_CLEAR_SIZE + 1:
            raise ValueError(f"move head size {nvec[0]} != move_clear size + 1")
        self._move_mask: th.Tensor | None = None

    def _extract_move_mask(self, obs: th.Tensor) -> th.Tensor:
        """The ``(B, 9)`` move mask: stay (always 1) + the 8 ``move_clear`` flags."""
        flat = obs.reshape(obs.shape[0], -1)
        clear = flat[:, MOVE_CLEAR_OFFSET : MOVE_CLEAR_OFFSET + MOVE_CLEAR_SIZE]
        stay = th.ones((obs.shape[0], 1), device=obs.device)
        return th.cat([stay, clear], dim=1)

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> Any:
        mean_actions = self.action_net(latent_pi)
        mask = self._move_mask
        if mask is not None:
            move = mean_actions[:, : MOVE_CLEAR_SIZE + 1]
            legal = mask > 0.5
            any_legal = legal.any(dim=1, keepdim=True)
            masked = th.where(legal, move, th.full_like(move, float("-inf")))
            masked = th.where(any_legal.expand_as(masked), masked, move)
            mean_actions = th.cat([masked, mean_actions[:, MOVE_CLEAR_SIZE + 1 :]], dim=1)
        return self.action_dist.proba_distribution(action_logits=mean_actions)

    def forward(
        self, obs: th.Tensor, deterministic: bool = False
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor]:
        self._move_mask = self._extract_move_mask(obs)
        return super().forward(obs, deterministic)

    def evaluate_actions(
        self, obs: th.Tensor, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor | None]:
        self._move_mask = self._extract_move_mask(obs)
        return super().evaluate_actions(obs, actions)

    def get_distribution(self, obs: th.Tensor) -> Any:
        self._move_mask = self._extract_move_mask(obs)
        return super().get_distribution(obs)


def policy_spec(action_mask: bool, toy_mask: bool = False) -> Any:
    """The SB3 policy (class or name) for a given ``--action-mask``/``--toy-mask``."""
    if toy_mask:
        return ToyMaskedActorCriticPolicy
    return MaskedActorCriticPolicy if bool(action_mask) else "MlpPolicy"


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #
def make_training_vec_env(
    *,
    n_envs: int,
    seed: int,
    env_kwargs: Mapping[str, Any],
    levels: Sequence[int] | None = None,
    shaping: Mapping[str, float] | None = None,
    frame_stack: int = 1,
    route_state: bool = False,
    toy: bool = False,
    toy_gamma: float = GAMMA_DEFAULT,
) -> Sb3AshCrownVecEnv:
    """Build the SB3 vector env (optionally level-scheduled, shaped, stacked)."""
    kwargs = dict(env_kwargs)
    stack = resolve_frame_stack(frame_stack)
    route = bool(route_state)
    toy_on = bool(toy)
    gamma = float(toy_gamma)
    shaping_active = any(float(value) for value in dict(shaping or {}).values())
    if not levels and not shaping_active:
        return Sb3AshCrownVecEnv(
            make_vec_env(
                int(n_envs),
                seed=int(seed),
                env_kwargs=kwargs,
                frame_stack=stack,
                route_state=route,
                toy=toy_on,
                toy_gamma=gamma,
            )
        )
    # Mixed-level training: every auto-reset draws the next level of the
    # schedule, so the level cannot be pinned by the rollout loop.
    env_fns = [
        _curriculum_worker_factory(
            dict(kwargs),
            int(worker_seed),
            list(levels or []),
            shaping,
            stack,
            route,
            toy_on,
            gamma,
        )
        for worker_seed in worker_seeds(int(seed), int(n_envs))
    ]
    probe = ProbeSink()
    env_fns[0] = _track_probe_env(env_fns[0], probe)
    try:
        vec = AshCrownVectorEnv(
            env_fns,
            shared_memory=False,
            copy=True,
            context=DEFAULT_CONTEXT,
            daemon=True,
            autoreset_mode=AutoresetMode.SAME_STEP,
        )
    except BaseException:
        close_envs(probe.envs)
        raise
    probe.envs.clear()
    return Sb3AshCrownVecEnv(vec)


def _curriculum_worker_factory(
    kwargs: dict[str, Any],
    worker_seed: int,
    levels: list[int],
    shaping: Mapping[str, float] | None = None,
    frame_stack: int = 1,
    route_state: bool = False,
    toy: bool = False,
    toy_gamma: float = GAMMA_DEFAULT,
) -> Any:
    """Picklable ``env_fn`` building a level-scheduled, shaped, stacked worker env."""
    seed_sequence = np.random.SeedSequence(worker_seed)
    shaping_kwargs = dict(shaping or {})
    stack = resolve_frame_stack(frame_stack)
    route = bool(route_state)
    toy_on = bool(toy)
    gamma = float(toy_gamma)

    def _factory() -> Any:
        seeder = SeededAshCrownEnv(AshCrownEnv(**kwargs), seed_sequence)
        env: Any = CurriculumEnv(seeder, levels) if levels else seeder
        if any(float(value) for value in shaping_kwargs.values()):
            env = ShapingWrapper(env, **shaping_kwargs)
        # The route-state feature block is computed per raw frame, inside the
        # stack so every stacked frame carries it; the shaping wrapper reads the
        # base region (which is unaffected by the appended block).
        env = wrap_route_state(env, route)
        # The toy vector replaces the raw frame (also inside the stack).
        env = wrap_toy(env, toy_on, gamma=gamma)
        # Outermost: the stack is the published observation, the shaping
        # potential keeps reading the raw frame.
        return wrap_frame_stack(env, stack)

    return _factory


def train_ppo(
    *,
    n_envs: int,
    total_steps: int,
    seed: int,
    env_kwargs: Mapping[str, Any],
    checkpoint_dir: str | Path,
    log_csv: str | Path,
    command: str,
    algorithm: Mapping[str, Any],
    hyperparameters: Mapping[str, Any] | None = None,
    init_checkpoint: str | None = None,
    bc_anchor: str | None = None,
    bc_coef: float = 0.0,
    bc_steps: int = 1,
    device: str = "cpu",
    levels: Sequence[int] | None = None,
    shaping: Mapping[str, float] | None = None,
    frame_stack: int = 1,
    route_state: bool = False,
    action_mask: bool = False,
    toy: bool = False,
    toy_gamma: float = GAMMA_DEFAULT,
    toy_mask: bool = False,
    save_freq: int = 100_000,
    eval_seeds: Mapping[str, Any] | None = None,
    git_paths: Mapping[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Train PPO and write checkpoints, their metadata and the curve CSV."""
    if action_mask and not route_state:
        raise ValueError("--action-mask needs --route-state (move_legal comes from the features)")
    if toy_mask and not toy:
        raise ValueError("--toy-mask needs --toy (move_clear comes from the compass)")
    if route_state and toy:
        raise ValueError("--route-state and --toy are mutually exclusive")
    started = datetime.now(UTC).isoformat(timespec="seconds")
    route = bool(route_state)
    toy_on = bool(toy)
    gamma = float(toy_gamma)
    vec = make_training_vec_env(
        n_envs=int(n_envs),
        seed=int(seed),
        env_kwargs=env_kwargs,
        levels=levels,
        shaping=shaping,
        frame_stack=frame_stack,
        route_state=route,
        toy=toy_on,
        toy_gamma=gamma,
    )
    metadata_factory: Callable[[int], dict[str, Any]]
    try:
        # Read the pins from a worker env (no extra Godot process): the
        # handshake/layout attributes are plain members, the observation config
        # is a method.
        hello = vec.get_attr("hello")[0]
        pins = {
            "protocol": hello.get("protocol"),
            "obs_schema": hello.get("obs_schema"),
            "action_schema": hello.get("action_schema"),
            "layout_hash": vec.get_attr("layout_hash")[0],
            "obs_len": int(vec.get_attr("obs_len")[0]),
            "observation_config": vec.env_method("observation_config")[0],
            # The stack lives on the Python side only (§5.7): the engine obs and
            # the layout hash are untouched, so the policy input size is the
            # product and both halves are recorded.
            "frame_stack": resolve_frame_stack(frame_stack),
        }
        if toy_on:
            pins["policy_obs_len"] = toy_policy_obs_len(pins["frame_stack"])
        elif route:
            pins["policy_obs_len"] = route_policy_obs_len(pins["obs_len"], pins["frame_stack"])
        else:
            pins["policy_obs_len"] = policy_obs_len(pins["obs_len"], pins["frame_stack"])

        def metadata_factory(steps: int) -> dict[str, Any]:
            feature_pins = (
                toy_feature_config(toy=toy_on, toy_mask=toy_mask)
                if toy_on
                else feature_config(route_state=route, action_mask=action_mask)
            )
            return {
                "version": METADATA_VERSION,
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "checkpoint": "",
                **pins,
                **feature_pins,
                "frame_skip": int(env_kwargs.get("frame_skip", 4)),
                "env": dict(env_kwargs),
                "seeds": dict(eval_seeds or {}),
                "git": {name: git_commit(path) for name, path in (git_paths or {}).items()},
                "total_steps": int(steps),
                "device": str(device),
                "command": str(command),
                "algorithm": dict(algorithm),
                "shaping": dict(shaping or {}),
                "toy_gamma": float(toy_gamma),
                "init_checkpoint": str(init_checkpoint or ""),
                "bc_anchor": str(bc_anchor or ""),
                "bc_coef": float(bc_coef),
                "bc_steps": int(bc_steps),
            }

        hp = dict(hyperparameters or {})
        net_arch = hp.pop("net_arch", None)
        if net_arch:
            hp["policy_kwargs"] = {"net_arch": list(net_arch)}
        anchor = PPO.load(str(bc_anchor), device=device) if bc_anchor else None
        model_class: type[PPO] = AnchoredPPO if anchor is not None else PPO
        extra: dict[str, Any] = (
            {"anchor": anchor, "bc_coef": float(bc_coef), "bc_steps": int(bc_steps)}
            if anchor is not None
            else {}
        )
        model = model_class(
            policy_spec(action_mask, toy_mask),
            vec,
            device=device,
            seed=int(seed),
            verbose=0,
            tensorboard_log=None,
            **extra,
            **hp,
        )
        if init_checkpoint:
            # Warm start: copy only the policy weights (fresh optimizer/rollout
            # state), so this run's hyperparameters stay authoritative.
            initial = PPO.load(str(init_checkpoint), device=device)
            model.policy.load_state_dict(initial.policy.state_dict())
        curve = TrainingCurveCallback(log_csv, vec)
        checkpoint = MetadataCheckpointCallback(
            checkpoint_dir,
            save_freq=int(save_freq),
            adapter=vec,
            metadata_builder=metadata_factory,
        )
        model.learn(
            total_timesteps=int(total_steps),
            callback=[curve, checkpoint],
            progress_bar=False,
        )
        if checkpoint.saved and int(model.num_timesteps) == checkpoint._last_saved:
            final = checkpoint.saved[-1]
        else:
            final = checkpoint.save_now(int(model.num_timesteps))
        return {
            "started": started,
            "total_steps": int(model.num_timesteps),
            "checkpoints": [str(path) for path in checkpoint.saved],
            "final": str(final),
            "pins": pins,
            "curve": str(log_csv),
        }
    finally:
        vec.close()


__all__ = [
    "AnchoredPPO",
    "MaskedActorCriticPolicy",
    "MetadataCheckpointCallback",
    "Sb3AshCrownVecEnv",
    "ToyMaskedActorCriticPolicy",
    "TrainingCurveCallback",
    "make_training_vec_env",
    "policy_spec",
    "train_ppo",
]
