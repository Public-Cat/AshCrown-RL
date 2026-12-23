"""Evaluation entry point: ``python -m ashcrown_rl.player.evaluate``."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import signal
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..spaces import Layout
from .features import FeatureBuilder, action_mask
from .fleet import Fleet, FleetEvent
from .ppo import (
    is_level_clear,
    level_max_ticks,
    load_policy_checkpoint,
    parse_chars,
    sample_logits,
)

log = logging.getLogger(__name__)

#: Each RL decision simulates 5 real physics ticks, but the engine's tick /
#: ``game_seconds`` counter advances only 4. True elapsed game time is therefore
#: ``game_seconds * REAL_SECONDS_PER_GAME_SECOND``.
REAL_SECONDS_PER_GAME_SECOND = 5.0 / 4.0


def parse_int_list(value: str) -> list[int]:
    out: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _telem(info: Mapping[str, Any]) -> dict[str, Any]:
    raw = info.get("telemetry") or {}
    return {"dmg": dict(raw.get("damage_taken_by") or {}),
            "killer": str(raw.get("killed_by", "") or "")}


def _diff_damage(curr: Mapping[str, Any], prev: Mapping[str, Any]) -> dict[str, float]:
    cur, old = curr.get("dmg") or {}, prev.get("dmg") or {}
    return {str(k): float(cur.get(k, 0.0)) - float(old.get(k, 0.0))
            for k in set(cur) | set(old) if float(cur.get(k, 0.0)) - float(old.get(k, 0.0)) > 0.0}


@dataclass
class EvalRun:
    spec: dict[str, Any]
    obs: np.ndarray | None = None
    info: dict[str, Any] = field(default_factory=dict)
    mem_moves: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.int64))
    mem_attacks: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    level: int = 1
    seg_start_s: float = 0.0
    prev_game_s: float = 0.0
    seg_max_hp: float = 0.0
    seg_damage_by: dict[str, float] = field(default_factory=dict)
    seg_last_telem: dict[str, Any] = field(default_factory=dict)
    damage_dealt: float = 0.0
    damage_taken: float = 0.0


class LevelStats:
    def __init__(self) -> None:
        self.attempts = self.clears = self.deaths = 0
        self.total_seconds = self.total_hp_lost = 0.0
        self.killers: Counter[str] = Counter()
        self.damage_by: defaultdict[str, float] = defaultdict(float)

    def add(self, *, cleared: bool, seconds: float, hp_lost: float, died: bool,
            killed_by: str, damage_by: Mapping[str, float]) -> None:
        self.attempts += 1
        self.clears += 1 if cleared else 0
        self.total_seconds += max(float(seconds), 0.0)
        self.total_hp_lost += float(hp_lost)
        if died:
            self.deaths += 1
            if killed_by:
                self.killers[killed_by] += 1
        for key, value in damage_by.items():
            self.damage_by[str(key)] += float(value)

    def row(self, level: int) -> dict[str, Any]:
        att = self.attempts
        return {
            "level": level, "attempts": att, "clears": self.clears,
            "clear_rate": round(self.clears / att, 4) if att else 0.0,
            "mean_seconds": round(self.total_seconds / att, 3) if att else 0.0,
            "real_seconds": round(
                (self.total_seconds / att) * REAL_SECONDS_PER_GAME_SECOND, 3
            ) if att else 0.0,
            "mean_hp_lost_fraction": round(self.total_hp_lost / att, 4) if att else 0.0,
            "deaths": self.deaths,
            "top_killer": self.killers.most_common(1)[0][0] if self.killers else "",
            "damage_by_enemy": json.dumps(dict(sorted(self.damage_by.items())),
                                          separators=(",", ":")),
        }


def load_player_policy(checkpoint: str | Path, *, layout_hash: str | None,
                       device: str = "cpu") -> tuple[Any, Any, dict[str, Any]]:
    """Load a compact-PPO checkpoint against the live layout hash (shared)."""
    return load_policy_checkpoint(checkpoint, expected_layout_hash=layout_hash, device=device)


def select_actions(policy: Any, obs_norm: Any, builder: FeatureBuilder, layout: Layout,
                   obs: np.ndarray, mem_moves: np.ndarray,
                   mem_attacks: np.ndarray, *, stochastic: bool) -> tuple[np.ndarray,
                                                                           np.ndarray]:
    """Choose ``(moves, attacks)`` for a batch (shared by evaluate and watch).

    ``obs`` is ``(N, obs_len)``; ``mem_moves`` / ``mem_attacks`` are the
    per-row memory buffers of shape ``(N, 4)``. Returns ``(moves, attacks)``
    arrays of shape ``(N,)``. This is the exact policy/feature/mask pipeline
    the evaluator uses, so a watched episode behaves like an evaluated one.
    """
    norm = obs_norm.normalize(builder.build(obs, mem_moves, mem_attacks))
    masks = action_mask(obs, layout)
    device = next(policy.parameters()).device
    with torch.no_grad():
        ml_t, al_t = policy.actor(
            torch.from_numpy(norm).to(device), torch.from_numpy(masks).to(device))
        logits = torch.cat((ml_t, al_t), dim=1).cpu().numpy()
    ml_np, al_np = logits[:, :9], logits[:, 9:]
    if stochastic:
        u = torch.rand((len(obs), 2)).numpy()
        moves_np, _ = sample_logits(ml_np, u[:, 0])
        att_np, _ = sample_logits(al_np, u[:, 1])
    else:
        moves_np, att_np = ml_np.argmax(axis=1), al_np.argmax(axis=1)
    return moves_np, att_np


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ashcrown_rl.player.evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", choices=("level", "run"), default="level")
    p.add_argument("--levels", default="1-10")
    p.add_argument("--seeds", default="5000-5019")
    p.add_argument("--envs", type=int, default=12)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--stochastic", dest="stochastic", action="store_true")
    g.add_argument("--deterministic", dest="stochastic", action="store_false")
    p.set_defaults(stochastic=True)
    p.add_argument("--character", default="warrior")
    p.add_argument("--merchant", choices=("auto_heal", "none"), default=None)
    p.add_argument("--out", default="runs/player_eval")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-ticks", type=int, default=None)
    p.add_argument("--godot-bin", default=None)
    p.add_argument("--project", default=None)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--request-timeout", type=float, default=60.0)
    return p


class Evaluator:
    def __init__(self, args: argparse.Namespace, fleet: Fleet, policy: Any,
                 obs_norm: Any) -> None:
        self.args, self.fleet, self.policy, self.obs_norm = args, fleet, policy, obs_norm
        self.builder = FeatureBuilder(fleet.layout)
        self.stats = {lv: LevelStats() for lv in range(1, 11)}
        self.episode_rows: list[dict[str, Any]] = []
        self.active: list[EvalRun | None] = [None] * fleet.num_envs
        chars = parse_chars(args.character)
        seeds, levels = parse_int_list(args.seeds), parse_int_list(args.levels)
        specs = (
            [{"seed": s, "level": 1, "character": chars[i % len(chars)]}
             for i, s in enumerate(seeds)]
            if args.mode == "run" else
            [{"seed": s, "level": lv, "character": chars[i % len(chars)]}
             for lv in levels for i, s in enumerate(seeds)]
        )
        self.pending: deque[dict[str, Any]] = deque(specs)
        self.merchant = args.merchant or ("auto_heal" if args.mode == "run" else "none")

    def _assign_idle(self) -> None:
        for i in range(self.fleet.num_envs):
            if self.active[i] is not None or not self.pending or not self.fleet.is_idle(i):
                continue
            spec = self.pending.popleft()
            max_ticks = self.args.max_ticks
            if max_ticks is None:
                max_ticks = level_max_ticks(spec["level"]) if self.args.mode == "level" else None
            self.fleet.reset(i, seed=spec["seed"], level=spec["level"],
                             character=spec["character"], max_ticks=max_ticks,
                             enemy_limit=-1, merchant_policy=self.merchant)
            self.active[i] = EvalRun(spec=spec)

    def _on_reset(self, i: int, ev: FleetEvent) -> None:
        run = self.active[i]
        assert run is not None
        run.obs, run.info = ev.obs, ev.info
        run.mem_moves[:] = 0
        run.mem_attacks[:] = 0
        run.level = int(ev.info.get("level", run.spec["level"]))
        run.seg_start_s = run.prev_game_s = float(ev.info.get("game_seconds", 0.0))
        run.seg_max_hp = float(ev.info.get("max_hp", 0.0) or 0.0)
        run.seg_damage_by, run.damage_dealt, run.damage_taken = {}, 0.0, 0.0
        run.seg_last_telem = _telem(ev.info)

    def _finalize(self, run: EvalRun, *, cleared: bool, seconds: float, died: bool,
                  killed_by: str) -> None:
        hp_lost = sum(run.seg_damage_by.values()) / run.seg_max_hp if run.seg_max_hp > 0 else 0.0
        self.stats[run.level].add(cleared=cleared, seconds=seconds, hp_lost=hp_lost,
                                  died=died, killed_by=killed_by, damage_by=run.seg_damage_by)

    def _apply_step_info(self, run: EvalRun, ev: FleetEvent) -> bool:
        info = ev.info
        events = info.get("events") or {}
        run.damage_dealt += float(events.get("damage_dealt", 0.0) or 0.0)
        run.damage_taken += float(events.get("damage_taken", 0.0) or 0.0)
        new_level, snap = int(info.get("level", run.level)), _telem(info)
        for key, value in _diff_damage(snap, run.seg_last_telem).items():
            run.seg_damage_by[key] = run.seg_damage_by.get(key, 0.0) + value
        if new_level != run.level:
            self._finalize(run, cleared=True, seconds=run.prev_game_s - run.seg_start_s,
                           died=False, killed_by="")
            run.level, run.seg_start_s, run.seg_damage_by = new_level, float(
                info.get("game_seconds", 0.0)), {}
        run.seg_last_telem = snap
        run.info = info
        run.seg_max_hp = float(info.get("max_hp", run.seg_max_hp) or run.seg_max_hp)
        run.prev_game_s = float(info.get("game_seconds", run.prev_game_s))
        return bool(ev.terminated or ev.truncated)

    def _finish(self, i: int, ev: FleetEvent) -> None:
        run = self.active[i]
        assert run is not None
        info = ev.info
        reason = str(info.get("terminal_reason", "") or ("truncated" if ev.truncated else "done"))
        died = reason in ("death", "run_died")
        killer = str((info.get("telemetry") or {}).get("killed_by", "") or "") if died else ""
        self._finalize(run, cleared=is_level_clear(run.level, reason),
                       seconds=float(info.get("game_seconds", run.prev_game_s)) - run.seg_start_s,
                       died=died, killed_by=killer)
        game_seconds = float(info.get("game_seconds", 0.0))
        self.episode_rows.append({
            "seed": run.spec["seed"], "character": run.spec["character"],
            "start_level": run.spec["level"], "final_level": int(info.get("level", run.level)),
            "outcome": reason, "killer": killer,
            "game_seconds": round(game_seconds, 3),
            "real_seconds": round(game_seconds * REAL_SECONDS_PER_GAME_SECOND, 3),
            "damage_taken": round(run.damage_taken, 3),
            "damage_dealt": round(run.damage_dealt, 3),
            "kills": int(info.get("kills", 0) or 0),
            "final_hp": round(float(info.get("hp", 0.0) or 0.0), 3),
        })
        self.active[i] = None

    def _choose(self, indices: Sequence[int]) -> None:
        obs = np.stack([self.active[i].obs for i in indices])
        moves = np.stack([self.active[i].mem_moves for i in indices])
        attacks = np.stack([self.active[i].mem_attacks for i in indices])
        moves_np, att_np = select_actions(
            self.policy, self.obs_norm, self.builder, self.fleet.layout,
            obs, moves, attacks, stochastic=self.args.stochastic)
        for j, i in enumerate(indices):
            run = self.active[i]
            assert run is not None
            run.mem_moves[:-1], run.mem_moves[-1] = run.mem_moves[1:], int(moves_np[j])
            run.mem_attacks[:-1], run.mem_attacks[-1] = run.mem_attacks[1:], int(att_np[j])
            self.fleet.step(i, int(moves_np[j]), int(att_np[j]))

    def run(self, stop: Mapping[str, bool]) -> None:
        while (self.pending or any(r is not None for r in self.active)) and not stop.get("flag"):
            self._assign_idle()
            decisions: list[int] = []
            for ev in self.fleet.poll(timeout=0.05, grace=0.002):
                i = ev.env
                if ev.kind == "error":
                    if self.active[i] is not None:
                        self.pending.appendleft(self.active[i].spec)
                        self.active[i] = None
                elif ev.kind == "reset":
                    self._on_reset(i, ev)
                    decisions.append(i)
                elif ev.kind == "step" and self.active[i] is not None:
                    run = self.active[i]
                    if self._apply_step_info(run, ev):
                        self._finish(i, ev)
                    else:
                        run.obs = ev.obs
                        decisions.append(i)
            if decisions:
                self._choose(decisions)
            self._assign_idle()


def evaluate(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(int(args.seed))
    stop: dict[str, Any] = {"flag": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        stop["flag"] = True

    prev_handlers: dict[int, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _on_signal)
    fleet: Fleet | None = None
    try:
        chars = parse_chars(args.character)
        fleet = Fleet(args.envs, mode=args.mode, character=chars[0], godot_bin=args.godot_bin,
                      project=args.project, timeout=args.timeout,
                      request_timeout=args.request_timeout, install_signals=False)
        policy, obs_norm, _ = load_player_policy(
            args.checkpoint, layout_hash=fleet.layout_hash, device="cpu")
        ev = Evaluator(args, fleet, policy, obs_norm)
        ev.run(stop)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        ep_cols = ["seed", "character", "start_level", "final_level", "outcome", "killer",
                   "game_seconds", "real_seconds", "damage_taken", "damage_dealt",
                   "kills", "final_hp"]
        with (out / "episodes.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=ep_cols)
            w.writeheader()
            key = itemgetter("start_level", "seed", "character")
            for row in sorted(ev.episode_rows, key=key):
                w.writerow(row)
        lv_cols = ["level", "attempts", "clears", "clear_rate", "mean_seconds",
                   "real_seconds", "mean_hp_lost_fraction", "deaths", "top_killer",
                   "damage_by_enemy"]
        with (out / "levels.csv").open("w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=lv_cols)
            w.writeheader()
            for level in range(1, 11):
                row = ev.stats[level].row(level)
                if row["attempts"]:
                    w.writerow(row)
        print(f"{'lvl':>3} {'att':>4} {'clr':>4} {'rate':>6} {'sec':>7} {'rsec':>7} "
              f"{'hplost':>7} {'dead':>4} killer")
        for level in range(1, 11):
            row = ev.stats[level].row(level)
            if row["attempts"]:
                print(f"{level:>3} {row['attempts']:>4} {row['clears']:>4} "
                      f"{row['clear_rate']:>6.2f} {row['mean_seconds']:>7.1f} "
                      f"{row['real_seconds']:>7.1f} "
                      f"{row['mean_hp_lost_fraction']:>7.3f} {row['deaths']:>4} "
                      f"{row['top_killer']}")
        total_clears = sum(s.clears for s in ev.stats.values())
        total_att = sum(s.attempts for s in ev.stats.values())
        if stop["flag"]:
            log.info("received signal; stopping evaluation")
        print(f"episodes={len(ev.episode_rows)} segments={total_att} "
              f"clears={total_clears} out={out}")
    finally:
        if fleet is not None:
            fleet.close()
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return evaluate(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
