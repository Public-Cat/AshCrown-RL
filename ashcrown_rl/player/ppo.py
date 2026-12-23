"""Compact PPO player training entry point: ``python -m ashcrown_rl.player.ppo``."""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ..protocol import OBS_SCHEMA, PROTOCOL  # noqa: E402
from .features import FEATURE_LEN, FEATURE_VERSION, FeatureBuilder, action_mask  # noqa: E402
from .fleet import FRAME_SKIP, Fleet, FleetEvent  # noqa: E402
from .reward import RewardConfig, RewardState, compute_reward, init_reward_state  # noqa: E402
from .teacher import Teacher  # noqa: E402

log = logging.getLogger(__name__)
HIDDEN, CLEAR_WINDOW = 512, 30


def sample_logits(logits: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    idx = (np.cumsum(np.exp(logp), axis=1) < u[:, None]).sum(axis=1)
    idx = np.minimum(idx, logits.shape[1] - 1)
    return idx, logp[np.arange(len(idx)), idx]


def parse_chars(value: str) -> list[str]:
    chars = [c.strip() for c in str(value).split(",") if c.strip()]
    if not chars:
        raise ValueError("character list is empty")
    return chars


class RunningNorm:
    def __init__(self, size: int) -> None:
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = 0.0

    def normalize(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float32) - self.mean.astype(np.float32)) / np.sqrt(
            self.var.astype(np.float32) + 1e-8)
        return np.clip(z, -10.0, 10.0).astype(np.float32)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        n = arr.shape[0]
        if n == 0:
            return
        bmean, bvar = arr.mean(axis=0), arr.var(axis=0)
        if self.count <= 0.0:
            self.mean, self.var, self.count = bmean, bvar, float(n)
            return
        total, delta = self.count + n, bmean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.var = (self.var * self.count + bvar * n
                    + delta * delta * (self.count * n / total)) / total
        self.count = total

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state.get("count", 0.0))


class ReturnScaler:
    def __init__(self) -> None:
        self.mean, self.var, self.count = 0.0, 1.0, 0.0

    @property
    def scale(self) -> float:
        return 1.0 if self.count < 2.0 else float(1.0 / math.sqrt(self.var + 1e-8))

    def update(self, value: float) -> None:
        value = float(value)
        self.count += 1.0
        delta = value - self.mean
        self.mean += delta / self.count
        self.var += (delta * (value - self.mean) - self.var) / self.count

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.mean, self.var = float(state.get("mean", 0.0)), float(state.get("var", 1.0))
        self.count = float(state.get("count", 0.0))


def _ortho(layer: nn.Linear, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)


class Actor(nn.Module):
    def __init__(self, obs_dim: int = FEATURE_LEN, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(obs_dim, hidden), nn.Linear(hidden, hidden)
        self.move_head, self.attack_head = nn.Linear(hidden, 9), nn.Linear(hidden, 2)
        for layer, gain in ((self.fc1, math.sqrt(2.0)), (self.fc2, math.sqrt(2.0)),
                            (self.move_head, 0.01), (self.attack_head, 0.01)):
            _ortho(layer, gain)
        with torch.no_grad():
            self.attack_head.bias.copy_(torch.tensor([0.0, -3.0]))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        h = torch.tanh(self.fc2(torch.tanh(self.fc1(x))))
        move_logits, attack_logits = self.move_head(h), self.attack_head(h)
        if mask is not None:
            allowed = mask.bool()
            move_logits = move_logits.masked_fill(~allowed[:, :9], -1e9)
            attack_logits = attack_logits.masked_fill(~allowed[:, 9:11], -1e9)
        return move_logits, attack_logits


class Critic(nn.Module):
    def __init__(self, obs_dim: int = FEATURE_LEN, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(obs_dim, hidden), nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        for layer, gain in ((self.fc1, math.sqrt(2.0)), (self.fc2, math.sqrt(2.0)),
                            (self.out, 1.0)):
            _ortho(layer, gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(torch.tanh(self.fc2(torch.tanh(self.fc1(x))))).squeeze(-1)


class Policy(nn.Module):
    def __init__(self, obs_dim: int = FEATURE_LEN, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.actor, self.critic = Actor(obs_dim, hidden), Critic(obs_dim, hidden)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        ml, al = self.actor(x, mask)
        return ml, al, self.critic(x)


@dataclass
class Transition:
    feat: np.ndarray
    mask: np.ndarray
    move: int
    attack: int
    logp: float
    value: float = 0.0
    reward: float = 0.0
    next_value: float = 0.0
    terminated: bool = False
    truncated: bool = False
    cut_before: bool = True
    next_feat: np.ndarray | None = None
    teach_move: int = 0
    teach_attack: int = 0
    teach_valid: bool = False


def fill_transition_values(policy: Policy, obs_norm: RunningNorm,
                           transitions: Sequence[Transition], device: str) -> None:
    """Fill ``value``/``next_value`` from one batched no-grad critic pass."""
    n = len(transitions)
    if n == 0:
        return
    next_indices: list[int] = []
    rows = [t.feat for t in transitions]
    for i, t in enumerate(transitions):
        end_of_segment = i == n - 1 or transitions[i + 1].cut_before
        if end_of_segment and not t.terminated:
            if t.next_feat is None:
                raise ValueError("non-terminated segment end is missing next_feat")
            next_indices.append(i)
            rows.append(t.next_feat)
    norm = obs_norm.normalize(np.stack(rows))
    with torch.no_grad():
        x = torch.from_numpy(norm).to(device)
        values = policy.critic(x).detach().cpu().numpy()
    for i, t in enumerate(transitions):
        t.value = float(values[i])
    for k, i in enumerate(next_indices):
        transitions[i].next_value = float(values[n + k])


def compute_gae(transitions: Sequence[Transition], gamma: float, lam: float,
                rewards: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    n = len(transitions)
    adv = np.zeros(n, dtype=np.float64)
    values = np.array([float(t.value) for t in transitions], dtype=np.float64)
    rews = (np.array([float(t.reward) for t in transitions], dtype=np.float64)
            if rewards is None else np.asarray(rewards, dtype=np.float64))
    starts = [i for i, t in enumerate(transitions) if i == 0 or t.cut_before]
    for si, start in enumerate(starts):
        end = starts[si + 1] if si + 1 < len(starts) else n
        gae = 0.0
        for i in range(end - 1, start - 1, -1):
            if i == end - 1:
                next_v = 0.0 if transitions[i].terminated else float(transitions[i].next_value)
            else:
                next_v = values[i + 1]
            gae = rews[i] + gamma * next_v - values[i] + gamma * lam * gae
            adv[i] = gae
    return adv, adv + values


def level_max_ticks(level: int) -> int:
    return 18_000 if int(level) in (5, 10) else 10_800


def is_level_clear(level: int, reason: str) -> bool:
    return reason == ("victory" if int(level) == 10 else "level_clear")


class Curriculum:
    def __init__(self, *, unlock_all: bool = False, enemy_ramp: float = 1_500_000.0,
                 unlock_threshold: float = 0.5, window: int = CLEAR_WINDOW,
                 ema_alpha: float = 0.1, elite_drill: float = 0.4) -> None:
        self.unlocked = 10 if unlock_all else 2
        self.unlock_all, self.enemy_ramp = bool(unlock_all), float(enemy_ramp)
        self.unlock_threshold, self.window, self.ema_alpha = unlock_threshold, window, ema_alpha
        self.elite_drill = float(elite_drill)
        self.recent = {lv: deque(maxlen=window) for lv in range(1, 11)}
        self.recent_trunc = {lv: deque(maxlen=window) for lv in range(1, 11)}
        self.drill_recent: deque[int] = deque(maxlen=window)
        self.drill_by_level = {lv: deque(maxlen=window) for lv in range(1, 11)}
        self.ema = {lv: 0.0 for lv in range(1, 11)}
        self.episodes = {lv: 0 for lv in range(1, 11)}

    def clear_rate(self, level: int) -> float:
        q = self.recent[int(level)]
        return float(sum(q) / len(q)) if q else 0.0

    def trunc_rate(self, level: int) -> float:
        q = self.recent_trunc[int(level)]
        return float(sum(q) / len(q)) if q else 0.0

    def drill_clear_rate(self, level: int | None = None) -> float:
        q = self.drill_recent if level is None else self.drill_by_level[int(level)]
        return float(sum(q) / len(q)) if q else 0.0

    def sampling_weight(self, level: int) -> float:
        return 0.15 + (1.0 - self.clear_rate(level))

    def record_episode(self, level: int, reason: str, enemy_limit: int = -1,
                       enemy_select: str = "near") -> bool:
        level, cleared = int(level), 1 if is_level_clear(level, reason) else 0
        truncated = 1 if str(reason) == "truncated" else 0
        self.episodes[level] += 1
        drill = str(enemy_select) == "elite"
        if drill:
            self.drill_recent.append(cleared)
            self.drill_by_level[level].append(cleared)
        if drill or int(enemy_limit) != -1:
            return bool(cleared)
        self.recent[level].append(cleared)
        self.recent_trunc[level].append(truncated)
        self.ema[level] = ((1.0 - self.ema_alpha) * self.ema.get(level, 0.0)
                           + self.ema_alpha * cleared)
        if (not self.unlock_all and self.unlocked < 10
                and len(self.recent[self.unlocked]) >= self.window
                and self.clear_rate(self.unlocked) >= self.unlock_threshold):
            self.unlocked += 1
        return bool(cleared)

    def sample_level(self, rng: np.random.Generator) -> int:
        levels = np.arange(1, self.unlocked + 1)
        weights = np.array([self.sampling_weight(int(lv)) for lv in levels])
        return int(rng.choice(levels, p=weights / weights.sum()))

    def sample_enemy_limit(self, level: int, step: int, mode: str,
                           rng: np.random.Generator) -> int:
        if (mode == "run" or int(level) not in (1, 2, 3, 4)
                or self.enemy_ramp <= 0 or step >= self.enemy_ramp):
            return -1
        progress = max(0.0, min(1.0, float(step) / self.enemy_ramp))
        weights = np.array([0.2 * (1.0 - progress)] * 4 + [0.2 + 0.8 * progress])
        return int(rng.choice([0, 1, 2, 4, -1], p=weights / weights.sum()))

    def sample_enemy_selection(self, level: int, step: int, mode: str,
                               rng: np.random.Generator) -> tuple[int, str]:
        if (mode != "run" and int(level) in (3, 6, 9)
                and self.elite_drill > 0.0 and rng.random() < self.elite_drill):
            return int(rng.choice([1, 1, 2, 4])), "elite"
        return self.sample_enemy_limit(level, step, mode, rng), "near"

    def state_dict(self) -> dict[str, Any]:
        return {"unlocked": self.unlocked, "recent": {k: list(v) for k, v in self.recent.items()},
                "recent_trunc": {k: list(v) for k, v in self.recent_trunc.items()},
                "drill_recent": list(self.drill_recent),
                "drill_by_level": {k: list(v) for k, v in self.drill_by_level.items()},
                "ema": dict(self.ema), "episodes": dict(self.episodes)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.unlocked = 10 if self.unlock_all else int(state.get("unlocked", self.unlocked))
        recent, ema = state.get("recent") or {}, state.get("ema") or {}
        trunc = state.get("recent_trunc") or {}
        drill = state.get("drill_recent") or []
        drill_lv = state.get("drill_by_level") or {}
        eps = state.get("episodes") or {}
        self.drill_recent = deque([int(x) for x in drill], maxlen=self.window)
        for lv in range(1, 11):
            values = recent.get(lv, recent.get(str(lv), []))
            self.recent[lv] = deque([int(x) for x in values], maxlen=self.window)
            tvalues = trunc.get(lv, trunc.get(str(lv), []))
            self.recent_trunc[lv] = deque([int(x) for x in tvalues], maxlen=self.window)
            lvalues = drill_lv.get(lv, drill_lv.get(str(lv), []))
            self.drill_by_level[lv] = deque([int(x) for x in lvalues], maxlen=self.window)
            self.ema[lv] = float(ema.get(lv, ema.get(str(lv), 0.0)))
            self.episodes[lv] = int(eps.get(lv, eps.get(str(lv), 0)))


class TeachSchedule:
    """Persisted start step for the linearly decaying teacher weight."""

    def __init__(self) -> None:
        self.start_step: int | None = None

    def coef(self, step: int, coef: float, steps: int) -> float:
        if self.start_step is None or steps <= 0:
            return 0.0
        elapsed = max(0, int(step) - int(self.start_step))
        frac = max(0.0, min(1.0, 1.0 - elapsed / float(steps)))
        return float(coef) * frac

    def state_dict(self) -> dict[str, Any]:
        return {"start_step": self.start_step}

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        raw = None if state is None else state.get("start_step")
        self.start_step = None if raw is None else int(raw)


class CheckpointError(RuntimeError):
    pass


def git_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def build_metadata(fleet: Fleet, args: argparse.Namespace) -> dict[str, Any]:
    return {
        "protocol": int(getattr(fleet, "protocol", PROTOCOL) or PROTOCOL),
        "obs_schema": str(getattr(fleet, "obs_schema", OBS_SCHEMA) or OBS_SCHEMA),
        "layout_hash": str(fleet.layout_hash),
        "observation_config": dict(fleet.layout.observation_config),
        "feature_version": FEATURE_VERSION, "frame_skip": FRAME_SKIP,
        "git_commit": git_commit(), "args": vars(args),
    }


def save_checkpoint(path: str | os.PathLike[str], *, policy: Policy,
                    optimizer: torch.optim.Optimizer, obs_norm: RunningNorm,
                    reward_scaler: ReturnScaler, curriculum: Curriculum, step: int,
                    metadata: Mapping[str, Any], args: Mapping[str, Any] | None = None,
                    rng_state: Mapping[str, Any] | None = None,
                    teach: TeachSchedule | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step), "actor": policy.actor.state_dict(), "critic": policy.critic.state_dict(),
        "optimizer": optimizer.state_dict(), "obs_norm": obs_norm.state_dict(),
        "reward_scaler": reward_scaler.state_dict(), "curriculum": curriculum.state_dict(),
        "metadata": dict(metadata), "args": dict(args or {}), "rng_state": rng_state,
        "teach_start_step": None if teach is None else teach.start_step,
    }
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, target)


def load_checkpoint(path: str | os.PathLike[str], *, expected_layout_hash: str | None = None,
                    expected_feature_version: str = FEATURE_VERSION,
                    device: str = "cpu") -> dict[str, Any]:
    raw = torch.load(str(path), map_location=device, weights_only=False)
    meta = raw.get("metadata") or {}
    if meta.get("feature_version") != expected_feature_version:
        raise CheckpointError(f"feature version mismatch: {meta.get('feature_version')!r}")
    if expected_layout_hash is not None and meta.get("layout_hash") != expected_layout_hash:
        raise CheckpointError(f"layout_hash mismatch: {meta.get('layout_hash')!r}")
    if (meta.get("protocol") not in (None, PROTOCOL)
            or meta.get("obs_schema") not in (None, OBS_SCHEMA)):
        raise CheckpointError("protocol/obs_schema mismatch")
    return raw


def restore_checkpoint(raw: Mapping[str, Any], *, policy: Policy,
                       optimizer: torch.optim.Optimizer | None = None,
                       obs_norm: RunningNorm | None = None,
                       reward_scaler: ReturnScaler | None = None,
                       curriculum: Curriculum | None = None,
                       teach: TeachSchedule | None = None) -> None:
    device = next(policy.parameters()).device
    policy.actor.load_state_dict(raw["actor"])
    policy.critic.load_state_dict(raw["critic"])
    if optimizer is not None and "optimizer" in raw:
        optimizer.load_state_dict(raw["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
    for obj, key, loader in ((obs_norm, "obs_norm", "load_state_dict"),
                             (reward_scaler, "reward_scaler", "load_state_dict"),
                             (curriculum, "curriculum", "load_state_dict")):
        if obj is not None and key in raw:
            getattr(obj, loader)(raw[key])
    if teach is not None:
        teach.load_state_dict({"start_step": raw.get("teach_start_step")})


def load_policy_checkpoint(path: str | os.PathLike[str], *,
                           expected_layout_hash: str | None,
                           device: str = "cpu") -> tuple[Policy, RunningNorm, dict[str, Any]]:
    raw = load_checkpoint(path, expected_layout_hash=expected_layout_hash, device=device)
    policy, obs_norm = Policy(FEATURE_LEN).to(device), RunningNorm(FEATURE_LEN)
    restore_checkpoint(raw, policy=policy, obs_norm=obs_norm)
    policy.eval()
    return policy, obs_norm, raw


@dataclass
class EnvState:
    obs: np.ndarray | None = None
    info: dict[str, Any] = field(default_factory=dict)
    reward_state: RewardState | None = None
    mem_moves: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.int64))
    mem_attacks: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.int64))
    pending: dict[str, Any] | None = None
    temp: Transition | None = None
    transitions: list[Transition] = field(default_factory=list)
    carry: list[Transition] = field(default_factory=list)
    cut_next: bool = True
    needs_reset: bool = True
    needs_action: bool = False
    inflight: str | None = None
    level: int = 1
    seed: int = 0
    character: str = ""
    enemy_limit: int = -1
    enemy_select: str = "near"
    ret: float = 0.0
    ep_return: float = 0.0
    ep_kills: float = 0.0
    ep_damage_dealt: float = 0.0
    ep_damage_taken: float = 0.0
    visited_cells: set[tuple[int, int]] = field(default_factory=set)


def _push_memory(e: EnvState, move: int, attack: int) -> None:
    e.mem_moves[:-1], e.mem_moves[-1] = e.mem_moves[1:], int(move)
    e.mem_attacks[:-1], e.mem_attacks[-1] = e.mem_attacks[1:], int(attack)


def _append(e: EnvState, target: list[Transition], t: Transition) -> None:
    t.cut_before = bool(e.cut_next or not target)
    e.cut_next = False
    target.append(t)


class Trainer:
    def __init__(self, args: argparse.Namespace, fleet: Fleet) -> None:
        self.args, self.fleet = args, fleet
        self.builder = FeatureBuilder(fleet.layout)
        self.device = (args.device if args.device != "auto"
                       else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.policy = Policy(FEATURE_LEN).to(self.device)
        params = list(self.policy.actor.parameters()) + list(self.policy.critic.parameters())
        self.optimizer = torch.optim.Adam(params, lr=float(args.lr))
        self.obs_norm, self.reward_scaler = RunningNorm(FEATURE_LEN), ReturnScaler()
        self.curriculum = Curriculum(unlock_all=args.unlock_all, enemy_ramp=args.enemy_ramp,
                                     unlock_threshold=args.unlock_threshold,
                                     elite_drill=getattr(args, "elite_drill", 0.4))
        self.teach = TeachSchedule()
        teach_types = [part.strip() for part in str(
            getattr(args, "teach_types", "") or "").split(",") if part.strip()]
        self.teacher = (Teacher(fleet.layout, types=tuple(teach_types))
                        if teach_types else None)
        self.rng, self.chars = np.random.default_rng(int(args.seed)), parse_chars(args.character)
        self.states = [EnvState() for _ in range(fleet.num_envs)]
        self.merchant = "auto_heal" if args.mode == "run" else None
        self.reward_config = reward_config_from_args(args)
        self.total_steps = 0
        self.iteration_episodes: list[dict[str, Any]] = []

    def metadata(self) -> dict[str, Any]:
        return build_metadata(self.fleet, self.args)

    def rng_state(self) -> dict[str, Any]:
        return {"numpy": self.rng.bit_generator.state,
                "torch": torch.get_rng_state().cpu().numpy()}

    def load_rng_state(self, state: Mapping[str, Any] | None) -> None:
        if not state:
            return
        try:
            self.rng.bit_generator.state = state["numpy"]
            torch.set_rng_state(torch.as_tensor(state["torch"], dtype=torch.uint8))
        except (KeyError, TypeError, ValueError):
            pass

    @property
    def teach_start_step(self) -> int | None:
        return self.teach.start_step

    @teach_start_step.setter
    def teach_start_step(self, value: int | None) -> None:
        self.teach.start_step = value

    def save(self, path: str | os.PathLike[str], step: int) -> None:
        save_checkpoint(path, policy=self.policy, optimizer=self.optimizer, obs_norm=self.obs_norm,
                        reward_scaler=self.reward_scaler, curriculum=self.curriculum, step=step,
                        metadata=self.metadata(), args=vars(self.args), rng_state=self.rng_state(),
                        teach=self.teach)

    def _start_episode(self, i: int, step: int) -> None:
        e = self.states[i]
        level = self.curriculum.sample_level(self.rng) if self.args.mode == "level" else 1
        max_ticks = level_max_ticks(level) if self.args.mode == "level" else None
        seed = int(self.rng.integers(1_000_000, 2_000_000_000))
        char = self.chars[int(self.rng.integers(len(self.chars)))]
        enemy_limit, enemy_select = self.curriculum.sample_enemy_selection(
            level, step, self.args.mode, self.rng)
        self.fleet.reset(i, seed=seed, level=level, character=char, max_ticks=max_ticks,
                         enemy_limit=enemy_limit, enemy_select=enemy_select,
                         merchant_policy=self.merchant)
        e.level, e.seed, e.character = level, seed, char
        e.enemy_limit, e.enemy_select = enemy_limit, enemy_select
        e.needs_reset = e.needs_action = False
        e.inflight, e.pending, e.temp = "reset", None, None

    def _decide(self, items: Sequence[tuple[int, str]]):
        states = self.states
        obs = np.stack([states[i].obs for i, _ in items])
        raw = self.builder.build(obs, np.stack([states[i].mem_moves for i, _ in items]),
                                 np.stack([states[i].mem_attacks for i, _ in items]))
        norm, masks = self.obs_norm.normalize(raw), action_mask(obs, self.fleet.layout)
        x = torch.from_numpy(norm).to(self.device)
        mask_t = torch.from_numpy(masks).to(self.device)
        with torch.no_grad():
            move_logits, attack_logits = self.policy.actor(x, mask_t)
            logits = torch.cat((move_logits, attack_logits), dim=1).cpu().numpy()
        ml_np, al_np = logits[:, :9], logits[:, 9:]
        u = self.rng.random((len(items) + 1, 2))
        mvs, lpm = sample_logits(ml_np, u[:-1, 0])
        ats, lpa = sample_logits(al_np, u[:-1, 1])
        teach_moves = np.zeros(len(items), dtype=np.int64)
        teach_attacks = np.zeros(len(items), dtype=np.int64)
        teach_valid = np.zeros(len(items), dtype=bool)
        if self.teacher is not None:
            for j in range(len(items)):
                move, attack, valid = self.teacher.label(obs[j], masks[j])
                teach_moves[j], teach_attacks[j], teach_valid[j] = move, attack, valid
        return (raw, masks, mvs, ats, lpm + lpa,
                teach_moves, teach_attacks, teach_valid)

    def _process_decisions(self, items: Sequence[tuple[int, str]]) -> None:
        if not items:
            return
        (raw, masks, mvs, ats, lps,
         teach_moves, teach_attacks, teach_valid) = self._decide(items)
        for j, (i, kind) in enumerate(items):
            e, move, attack = self.states[i], int(mvs[j]), int(ats[j])
            logp = float(lps[j])
            pending = {"feat": raw[j].copy(), "mask": masks[j].copy(), "move": move,
                       "attack": attack, "logp": logp,
                       "teach_move": int(teach_moves[j]),
                       "teach_attack": int(teach_attacks[j]),
                       "teach_valid": bool(teach_valid[j])}
            if kind in ("reset", "resume"):
                pass
            elif kind == "step_next":
                assert e.temp is not None
                e.temp.next_feat = pending["feat"]
                _append(e, e.transitions, e.temp)
                e.temp = None
            elif kind == "value_only":
                assert e.temp is not None
                e.temp.next_feat = pending["feat"]
                _append(e, e.transitions, e.temp)
                e.temp = None
                e.cut_next = True
            elif kind == "drain_step":
                assert e.temp is not None
                e.temp.next_feat = pending["feat"]
                _append(e, e.carry, e.temp)
                e.temp = None
                e.needs_action = True
                continue
            elif kind == "drain_trunc":
                assert e.temp is not None
                e.temp.next_feat = pending["feat"]
                _append(e, e.carry, e.temp)
                e.temp = None
                e.cut_next = e.needs_reset = True
                continue
            if kind in ("reset", "resume", "step_next"):
                e.pending = pending
                _push_memory(e, move, attack)
                self.fleet.step(i, move, attack)
                e.inflight = "step"
                e.needs_action = False

    @staticmethod
    def _remember_cell(e: EnvState, info: Mapping[str, Any]) -> None:
        cell = info.get("player_cell")
        if isinstance(cell, Sequence) and len(cell) >= 2:
            e.visited_cells.add((int(round(float(cell[0]))), int(round(float(cell[1])))))

    def _on_reset_event(self, i: int, ev: FleetEvent) -> None:
        e = self.states[i]
        e.obs, e.info = ev.obs, ev.info
        e.mem_moves[:] = 0
        e.mem_attacks[:] = 0
        e.reward_state, e.ret = init_reward_state(ev.info), 0.0
        e.ep_return = e.ep_kills = e.ep_damage_dealt = e.ep_damage_taken = 0.0
        e.visited_cells = set()
        self._remember_cell(e, ev.info)
        e.pending = e.temp = None
        e.needs_reset, e.inflight = False, None

    def _reward_for(self, e: EnvState, ev: FleetEvent) -> float:
        reward, state = compute_reward(ev.info, e.reward_state, terminated=ev.terminated,
                                       truncated=ev.truncated, config=self.reward_config)
        e.reward_state = state
        e.ret = float(self.args.gamma) * e.ret + reward
        self.reward_scaler.update(e.ret)
        e.ep_return += float(reward)
        events = ev.info.get("events") or {}
        e.ep_kills += float(events.get("kills", 0.0) or 0.0)
        e.ep_damage_dealt += float(events.get("damage_dealt", 0.0) or 0.0)
        e.ep_damage_taken += float(events.get("damage_taken", 0.0) or 0.0)
        return float(reward)

    def _record_episode(self, e: EnvState, info: Mapping[str, Any]) -> None:
        reason = str(info.get("terminal_reason", "")
                     or ("truncated" if info.get("truncated") else ""))
        if self.args.mode == "level":
            self.curriculum.record_episode(
                e.level, reason, enemy_limit=e.enemy_limit, enemy_select=e.enemy_select)
        self.iteration_episodes.append({
            "return": float(e.ep_return),
            "kills": float(e.ep_kills),
            "damage_dealt": float(e.ep_damage_dealt),
            "damage_taken": float(e.ep_damage_taken),
            "seconds": float(info.get("game_seconds", 0.0) or 0.0),
            "death": reason in ("death", "run_died"),
            "truncated": bool(info.get("truncated")) or reason == "truncated",
            "cleared": reason in ("level_clear", "victory"),
            "move_cells": float(len(e.visited_cells)),
        })

    def _partial(self, e: EnvState, ev: FleetEvent, reward: float) -> Transition:
        p = e.pending
        assert p is not None
        e.pending = None
        return Transition(feat=p["feat"], mask=p["mask"], move=p["move"],
                          attack=p["attack"], logp=p["logp"], reward=reward,
                          terminated=ev.terminated, truncated=ev.truncated, cut_before=False,
                          teach_move=int(p.get("teach_move", 0)),
                          teach_attack=int(p.get("teach_attack", 0)),
                          teach_valid=bool(p.get("teach_valid", False)))

    def collect(self, step: int, stop: Mapping[str, bool]) -> list[list[Transition]] | None:
        fleet, states, n = self.fleet, self.states, self.fleet.num_envs
        for e in states:
            if e.carry:
                if not e.transitions:
                    e.carry[0].cut_before = True
                e.transitions.extend(e.carry)
                e.carry = []
            e.cut_next = True
        collected = sum(len(e.transitions) for e in states)
        collecting = collected < int(self.args.rollout)
        if not collecting:
            batch = [list(e.transitions) for e in states if e.transitions]
            for e in states:
                e.transitions = []
            return batch
        pending = [(i, "resume") for i in range(n) if fleet.is_idle(i) and states[i].needs_action]
        for i in range(n):
            if fleet.is_idle(i) and states[i].needs_reset:
                self._start_episode(i, step)
        self._process_decisions(pending)
        while collecting:
            if stop.get("flag"):
                return None
            decisions: list[tuple[int, str]] = []
            to_reset: list[int] = []
            for ev in fleet.poll(timeout=0.05, grace=0.002):
                i, e = ev.env, states[ev.env]
                if ev.kind in ("error", "ready"):
                    e.inflight = None
                    if ev.kind == "error":
                        e.pending = e.temp = None
                        e.needs_action, e.needs_reset, e.cut_next = False, True, True
                    elif e.needs_reset and fleet.is_idle(i):
                        self._start_episode(i, step)
                    continue
                if ev.kind == "reset":
                    self._on_reset_event(i, ev)
                    decisions.append((i, "reset"))
                    continue
                e.inflight = None
                t = self._partial(e, ev, self._reward_for(e, ev))
                e.obs, e.info = ev.obs, ev.info
                self._remember_cell(e, ev.info)
                if ev.terminated:
                    _append(e, e.transitions, t)
                    e.cut_next = e.needs_reset = True
                    self._record_episode(e, ev.info)
                    to_reset.append(i)
                elif ev.truncated:
                    e.temp, e.needs_reset = t, True
                    self._record_episode(e, ev.info)
                    to_reset.append(i)
                    decisions.append((i, "value_only"))
                else:
                    e.temp = t
                    decisions.append((i, "step_next"))
            self._process_decisions(decisions)
            for i in to_reset:
                if states[i].needs_reset and fleet.is_idle(i):
                    self._start_episode(i, step)
            collected = sum(len(e.transitions) for e in states)
            if collected >= int(self.args.rollout):
                collecting = False
        while any(e.inflight for e in states) and not stop.get("flag"):
            decisions = []
            for ev in fleet.poll(timeout=0.05, grace=0.002):
                i, e = ev.env, states[ev.env]
                if ev.kind in ("error", "ready"):
                    e.inflight = None
                    if ev.kind == "error":
                        e.pending = e.temp = None
                        e.needs_action, e.needs_reset, e.cut_next = False, True, True
                    continue
                if ev.kind == "reset":
                    self._on_reset_event(i, ev)
                    e.needs_action = True
                    continue
                e.inflight = None
                t = self._partial(e, ev, self._reward_for(e, ev))
                e.obs, e.info = ev.obs, ev.info
                self._remember_cell(e, ev.info)
                if ev.terminated:
                    _append(e, e.carry, t)
                    e.cut_next = e.needs_reset = True
                    self._record_episode(e, ev.info)
                elif ev.truncated:
                    e.temp = t
                    self._record_episode(e, ev.info)
                    decisions.append((i, "drain_trunc"))
                else:
                    e.temp = t
                    decisions.append((i, "drain_step"))
            self._process_decisions(decisions)
        if stop.get("flag"):
            return None
        batch = [list(e.transitions) for e in states if e.transitions]
        for e in states:
            e.transitions = []
        return batch

    def update(self, batch: Sequence[Sequence[Transition]]) -> dict[str, float]:
        args, scale = self.args, self.reward_scaler.scale
        transitions = [t for seq in batch if seq for t in seq]
        teach_coef_raw = float(getattr(args, "teach_coef", 0.5))
        teach_steps = int(getattr(args, "teach_steps", 4_000_000))
        if self.teacher is not None and self.teach.start_step is None and teach_coef_raw > 0.0:
            self.teach.start_step = int(self.total_steps)
        teach_coef = (self.teach.coef(self.total_steps, teach_coef_raw, teach_steps)
                      if self.teacher is not None else 0.0)
        if not transitions:
            keys = ("policy_loss", "value_loss", "entropy", "kl", "explained_var",
                    "teach_coef", "teach_frac", "teach_agree", "teach_loss")
            out = dict.fromkeys(keys, 0.0)
            out["teach_coef"] = float(teach_coef)
            return out
        fill_transition_values(self.policy, self.obs_norm, transitions, self.device)
        adv_parts: list[np.ndarray] = []
        ret_parts: list[np.ndarray] = []
        for seq in batch:
            if not seq:
                continue
            rewards = np.array([t.reward * scale for t in seq], dtype=np.float64)
            adv, ret = compute_gae(seq, args.gamma, args.lam, rewards=rewards)
            adv_parts.append(adv)
            ret_parts.append(ret)
        raw = np.stack([t.feat for t in transitions])
        norm, masks = self.obs_norm.normalize(raw), np.stack([t.mask for t in transitions])
        moves = np.array([t.move for t in transitions], dtype=np.int64)
        attacks = np.array([t.attack for t in transitions], dtype=np.int64)
        old_logp = np.array([t.logp for t in transitions], dtype=np.float32)
        old_values = np.array([t.value for t in transitions], dtype=np.float32)
        teach_moves = np.array([int(t.teach_move) for t in transitions], dtype=np.int64)
        teach_attacks = np.array([int(t.teach_attack) for t in transitions], dtype=np.int64)
        teach_valid = np.array([bool(t.teach_valid) for t in transitions], dtype=bool)
        teach_frac = float(teach_valid.mean())
        if teach_valid.any():
            teach_agree = float(np.mean(
                (moves[teach_valid] == teach_moves[teach_valid])
                & (attacks[teach_valid] == teach_attacks[teach_valid])))
        else:
            teach_agree = 0.0
        adv_all = np.concatenate(adv_parts).astype(np.float32)
        ret_all = np.concatenate(ret_parts).astype(np.float32)
        var_y = float(np.var(ret_all))
        explained_var = (1.0 - float(np.var(ret_all - old_values)) / (var_y + 1e-8)
                         if var_y > 1e-12 else 0.0)
        dev = self.device
        obs_t, mask_t = torch.from_numpy(norm).to(dev), torch.from_numpy(masks).to(dev)
        move_t, attack_t = torch.from_numpy(moves).to(dev), torch.from_numpy(attacks).to(dev)
        teach_move_t = torch.from_numpy(teach_moves).to(dev)
        teach_attack_t = torch.from_numpy(teach_attacks).to(dev)
        teach_valid_t = torch.from_numpy(teach_valid).to(dev)
        old_logp_t, ret_t, adv_t = (
            torch.from_numpy(arr).to(dev) for arr in (old_logp, ret_all, adv_all))
        params = list(self.policy.actor.parameters()) + list(self.policy.critic.parameters())
        n = len(transitions)
        if args.anneal_lr:
            frac = max(0.0, 1.0 - float(self.total_steps) / max(1.0, float(args.steps)))
            for group in self.optimizer.param_groups:
                group["lr"] = float(args.lr) * frac
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0,
                 "teach_loss": 0.0}
        count, stop_early = 0, False
        for _ in range(int(args.epochs)):
            perm = torch.randperm(n, device=dev)
            for start in range(0, n, int(args.minibatch)):
                idx = perm[start:start + int(args.minibatch)]
                mb_adv = adv_t[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                ml, al, val = self.policy(obs_t[idx], mask_t[idx])
                lpm, lpa = torch.log_softmax(ml, -1), torch.log_softmax(al, -1)
                new_logp = (lpm.gather(1, move_t[idx, None]).squeeze(1)
                            + lpa.gather(1, attack_t[idx, None]).squeeze(1))
                log_ratio = new_logp - old_logp_t[idx]
                ratio = log_ratio.exp()
                clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                policy_loss = -torch.min(ratio * mb_adv, clipped * mb_adv).mean()
                value_loss = 0.5 * ((val - ret_t[idx]) ** 2).mean()
                entropy = -(lpm.exp() * lpm).sum(-1).mean() - (lpa.exp() * lpa).sum(-1).mean()
                loss = policy_loss + args.vf * value_loss - args.entropy * entropy
                valid_mb = teach_valid_t[idx]
                if valid_mb.any():
                    label_ce = -(
                        lpm.gather(1, teach_move_t[idx, None]).squeeze(1)
                        + 2.0 * lpa.gather(1, teach_attack_t[idx, None]).squeeze(1))
                    mb_teach_loss = label_ce[valid_mb].mean()
                    if teach_coef > 0.0:
                        loss = loss + teach_coef * mb_teach_loss
                else:
                    mb_teach_loss = torch.zeros((), device=dev)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                self.optimizer.step()
                with torch.no_grad():
                    kl_mask = (~valid_mb if teach_coef > 0.0
                               else torch.ones_like(valid_mb))
                    if kl_mask.any():
                        approx_kl = (((ratio - 1.0) - log_ratio)[kl_mask]).mean().item()
                    else:
                        approx_kl = 0.0
                for key, value in (("policy_loss", policy_loss), ("value_loss", value_loss),
                                   ("entropy", entropy), ("kl", approx_kl),
                                   ("teach_loss", mb_teach_loss)):
                    stats[key] += float(value.item() if torch.is_tensor(value) else value)
                count += 1
                if args.target_kl > 0 and approx_kl > args.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break
        denom = max(count, 1)
        stats = {k: v / denom for k, v in stats.items()}
        stats["explained_var"] = float(explained_var)
        stats["teach_coef"] = float(teach_coef)
        stats["teach_frac"] = float(teach_frac)
        stats["teach_agree"] = float(teach_agree)
        self.obs_norm.update(raw)
        return stats

def reward_config_from_args(args: argparse.Namespace) -> RewardConfig:
    defaults = RewardConfig()
    return RewardConfig(
        damage_taken_gain=float(getattr(args, "r_taken", defaults.damage_taken_gain)),
        kill=float(getattr(args, "r_kill", defaults.kill)),
        portal=float(getattr(args, "r_portal", defaults.portal)),
        death=float(getattr(args, "r_death", defaults.death)),
        step=float(getattr(args, "r_step", defaults.step)),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ashcrown_rl.player.ppo")
    p.add_argument("--envs", type=int, default=18)
    p.add_argument("--rollout", type=int, default=24576)
    p.add_argument("--steps", type=int, default=10_000_000)
    p.add_argument("--out", default="runs/player")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--character", default="warrior")
    p.add_argument("--mode", choices=("level", "run"), default="level")
    p.add_argument("--resume", default=None)
    p.add_argument("--unlock-all", action="store_true")
    p.add_argument("--unlock-threshold", type=float, default=0.5)
    p.add_argument("--enemy-ramp", type=float, default=1_500_000)
    p.add_argument("--elite-drill", type=float, default=0.4)
    p.add_argument("--teach-types", default="")
    p.add_argument("--teach-coef", type=float, default=0.5)
    p.add_argument("--teach-steps", type=int, default=4_000_000)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    r = RewardConfig()
    p.add_argument("--r-step", type=float, default=r.step)
    p.add_argument("--r-death", type=float, default=r.death)
    p.add_argument("--r-taken", type=float, default=r.damage_taken_gain)
    p.add_argument("--r-kill", type=float, default=r.kill)
    p.add_argument("--r-portal", type=float, default=r.portal)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--save-every", type=int, default=2_000_000)
    p.add_argument("--anneal-lr", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--godot-bin", default=None)
    p.add_argument("--project", default=None)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--request-timeout", type=float, default=60.0)
    return p


def _progress_columns() -> list[str]:
    cols = ["steps", "wall_seconds", "sps", "policy_loss", "value_loss", "entropy",
            "approx_kl", "explained_var", "attack_rate", "unlocked", "total_episodes",
            "ep_return", "ep_kills", "ep_damage_dealt", "ep_damage_taken", "ep_seconds",
            "death_frac", "trunc_frac", "clear_frac", "move_cells", "drill_clear_rate",
            "drill_l3", "drill_l6", "drill_l9",
            "teach_coef", "teach_frac", "teach_agree", "teach_loss"]
    for lv in range(1, 11):
        cols += [f"l{lv}_clear_rate", f"l{lv}_trunc_rate", f"l{lv}_ema", f"l{lv}_episodes"]
    return cols


def _progress_path(out: Path, columns: Sequence[str]) -> Path:
    path, header = out / "progress.csv", ",".join(columns)
    if path.exists():
        first = path.read_text(encoding="utf-8").splitlines()[:1]
        if (first[0].strip() if first else "") != header:
            i = 2
            while (out / f"progress_{i}.csv").exists():
                i += 1
            path = out / f"progress_{i}.csv"
    if not path.exists():
        path.write_text(header + "\n", encoding="utf-8")
    return path


def _episode_means(episodes: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = ("ep_return", "ep_kills", "ep_damage_dealt", "ep_damage_taken", "ep_seconds",
            "death_frac", "trunc_frac", "clear_frac", "move_cells")
    if not episodes:
        return dict.fromkeys(keys, 0.0)
    n = float(len(episodes))
    return {
        "ep_return": sum(float(e["return"]) for e in episodes) / n,
        "ep_kills": sum(float(e["kills"]) for e in episodes) / n,
        "ep_damage_dealt": sum(float(e["damage_dealt"]) for e in episodes) / n,
        "ep_damage_taken": sum(float(e["damage_taken"]) for e in episodes) / n,
        "ep_seconds": sum(float(e["seconds"]) for e in episodes) / n,
        "death_frac": sum(1.0 for e in episodes if e["death"]) / n,
        "trunc_frac": sum(1.0 for e in episodes if e["truncated"]) / n,
        "clear_frac": sum(1.0 for e in episodes if e["cleared"]) / n,
        "move_cells": sum(float(e.get("move_cells", 0.0)) for e in episodes) / n,
    }


def train(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop: dict[str, Any] = {"flag": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        stop["flag"] = True

    prev_handlers: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _on_signal)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fleet: Fleet | None = None
    trainer: Trainer | None = None
    total_steps, latest = 0, out / "latest.pt"
    try:
        fleet = Fleet(args.envs, mode=args.mode, character=parse_chars(args.character)[0],
                      godot_bin=args.godot_bin, project=args.project, timeout=args.timeout,
                      request_timeout=args.request_timeout, install_signals=False)
        trainer = Trainer(args, fleet)
        if args.resume:
            raw = load_checkpoint(args.resume, expected_layout_hash=fleet.layout_hash,
                                  expected_feature_version=FEATURE_VERSION, device="cpu")
            restore_checkpoint(raw, policy=trainer.policy, optimizer=trainer.optimizer,
                               obs_norm=trainer.obs_norm, reward_scaler=trainer.reward_scaler,
                               curriculum=trainer.curriculum, teach=trainer.teach)
            trainer.load_rng_state(raw.get("rng_state"))
            total_steps = int(raw.get("step", 0))
            log.info("resumed from %s at step %d", args.resume, total_steps)
        next_save = ((total_steps // args.save_every) + 1) * args.save_every
        columns = _progress_columns()
        progress_path = _progress_path(out, columns)
        start_time = time.monotonic()
        while total_steps < args.steps and not stop["flag"]:
            iter_start = time.monotonic()
            trainer.iteration_episodes.clear()
            batch = trainer.collect(total_steps, stop)
            if batch is None:
                break
            if not batch:
                continue
            trainer.total_steps = total_steps
            stats = trainer.update(batch)
            n_new = sum(len(seq) for seq in batch)
            total_steps += n_new
            n_attacks = sum(int(t.attack) for seq in batch for t in seq)
            attack_rate = n_attacks / max(n_new, 1)
            iter_wall = max(time.monotonic() - iter_start, 1e-6)
            row: dict[str, Any] = {
                "steps": total_steps, "wall_seconds": round(time.monotonic() - start_time, 3),
                "sps": round(n_new / iter_wall, 1),
                "policy_loss": round(stats["policy_loss"], 6),
                "value_loss": round(stats["value_loss"], 6),
                "entropy": round(stats["entropy"], 6), "approx_kl": round(stats["kl"], 6),
                "explained_var": round(stats["explained_var"], 6),
                "attack_rate": round(attack_rate, 4),
                "unlocked": trainer.curriculum.unlocked,
                "total_episodes": sum(trainer.curriculum.episodes.values()),
            }
            means = _episode_means(trainer.iteration_episodes)
            for key, value in means.items():
                row[key] = round(value, 4)
            row["drill_clear_rate"] = round(trainer.curriculum.drill_clear_rate(), 4)
            for lv in (3, 6, 9):
                row[f"drill_l{lv}"] = round(trainer.curriculum.drill_clear_rate(lv), 4)
            row["teach_coef"] = round(stats.get("teach_coef", 0.0), 6)
            row["teach_frac"] = round(stats.get("teach_frac", 0.0), 4)
            row["teach_agree"] = round(stats.get("teach_agree", 0.0), 4)
            row["teach_loss"] = round(stats.get("teach_loss", 0.0), 6)
            for lv in range(1, 11):
                row[f"l{lv}_clear_rate"] = round(trainer.curriculum.clear_rate(lv), 4)
                row[f"l{lv}_trunc_rate"] = round(trainer.curriculum.trunc_rate(lv), 4)
                row[f"l{lv}_ema"] = round(trainer.curriculum.ema.get(lv, 0.0), 4)
                row[f"l{lv}_episodes"] = trainer.curriculum.episodes.get(lv, 0)
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(",".join(str(row[c]) for c in columns) + "\n")
            log.info(
                "step=%d sps=%.0f pl=%.4f vl=%.4f ent=%.3f kl=%.4f ev=%.3f "
                "attack_rate=%.3f move_cells=%.2f unlocked=%d "
                "ep_return=%.3f ep_kills=%.2f ep_damage_dealt=%.1f ep_damage_taken=%.1f "
                "ep_seconds=%.2f death_frac=%.2f trunc_frac=%.2f clear_frac=%.2f "
                "drill_clear_rate=%.2f teach_coef=%.4f teach_frac=%.3f "
                "teach_agree=%.3f teach_loss=%.4f",
                total_steps, row["sps"], stats["policy_loss"], stats["value_loss"],
                stats["entropy"], stats["kl"], stats["explained_var"], attack_rate,
                means["move_cells"], trainer.curriculum.unlocked, means["ep_return"],
                means["ep_kills"], means["ep_damage_dealt"], means["ep_damage_taken"],
                means["ep_seconds"], means["death_frac"], means["trunc_frac"],
                means["clear_frac"], row["drill_clear_rate"], row["teach_coef"],
                row["teach_frac"], row["teach_agree"], row["teach_loss"])
            trainer.save(latest, total_steps)
            if total_steps >= next_save:
                trainer.save(out / f"step_{total_steps}.pt", total_steps)
                while next_save <= total_steps:
                    next_save += args.save_every
            if stop["flag"]:
                break
    finally:
        if stop["flag"]:
            log.info("received signal; saving latest checkpoint")
        if trainer is not None and (stop["flag"] or not latest.exists()):
            try:
                trainer.save(latest, total_steps)
            except Exception as exc:
                log.warning("failed to save latest on shutdown: %s", exc)
        if fleet is not None:
            fleet.close()
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return train(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
