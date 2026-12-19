"""The RL-10 Phase A compass-follower sanity check.

A trivial scripted follower that **never attacks**: every decision it picks the
movement action whose screen direction best matches the compass ``goal_dir``,
among the moves the compass marks ``move_clear`` (falling back to the best
aligned move when nothing is clear). With ``enemy_limit=0`` (navigation only) it
must reach the portal on the vast majority of seeds — that is the proof the
compass block is correct before any navigation training is attempted.

Usage::

    uv run python scripts/compass_follower.py --seeds 9100-9149 \
        --min-clears 48 --out ../docs/artifacts/RL/rl10a_compass_follower.json \
        --csv ../docs/artifacts/RL/rl10a_compass_follower.csv

Exit code is 0 when at least ``--min-clears`` seeds cleared, 1 otherwise (or 2
on a launch/config error). The JSON and CSV are written regardless, so an
under-performing run still leaves evidence.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashcrown_rl.env import AshCrownEnv  # noqa: E402
from ashcrown_rl.protocol import ProtocolError  # noqa: E402
from ashcrown_rl.spaces import Layout  # noqa: E402

#: Screen-space action directions, index 1..8 (index 0 = stay).
ACTION_DIRECTIONS = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [0.894, 0.447],
        [0.0, 1.0],
        [-0.894, 0.447],
        [-1.0, 0.0],
        [-0.894, -0.447],
        [0.0, -1.0],
        [0.894, -0.447],
    ],
    dtype=np.float64,
)


def follower_action(obs: np.ndarray, layout: Layout) -> list[int]:
    """The move best aligned with ``goal_dir`` among ``move_clear`` moves."""
    compass = layout.slice(obs, "compass")
    goal = np.array([float(compass[3]), float(compass[4])], dtype=np.float64)
    clear = compass[7:15]
    length = float(np.hypot(*goal))
    best_move = 0
    best_dot = -2.0
    for index in range(1, 9):
        direction = ACTION_DIRECTIONS[index]
        dot = (
            float((goal[0] * direction[0] + goal[1] * direction[1]) / length)
            if length > 1e-6
            else 0.0
        )
        if clear[index - 1] >= 0.5 and dot > best_dot:
            best_dot = dot
            best_move = index
    if best_move == 0:
        # Fallback: best aligned regardless of clearance (never attack).
        for index in range(1, 9):
            direction = ACTION_DIRECTIONS[index]
            dot = (
                float((goal[0] * direction[0] + goal[1] * direction[1]) / length)
                if length > 1e-6
                else 0.0
            )
            if dot > best_dot:
                best_dot = dot
                best_move = index
    return [best_move, 0, 0]


def run_seed(seed: int, env_kwargs: dict[str, Any], max_ticks: int) -> dict[str, Any]:
    """Drive one seed with the follower and return its result record."""
    env = AshCrownEnv(**dict(env_kwargs))
    try:
        obs, info = env.reset(seed=int(seed))
        layout = env.layout
        steps = 0
        reason = ""
        while True:
            obs, _reward, terminated, truncated, info = env.step(follower_action(obs, layout))
            steps += 1
            if terminated or truncated:
                reason = info.get("terminal_reason", "truncated" if truncated else "")
                break
            if int(info.get("tick", 0)) >= int(max_ticks):
                reason = "max_ticks"
                break
            if steps > max_ticks:  # hard safety net (frame_skip >= 1)
                reason = "max_steps"
                break
        return {
            "seed": int(seed),
            "reason": reason,
            "steps": steps,
            "game_seconds": float(info.get("game_seconds", 0.0)),
        }
    finally:
        env.close()


def _chunk_worker(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker entry point for the optional ``--workers`` path (spawn-safe)."""
    results: list[dict[str, Any]] = []
    for seed in payload["seeds"]:
        try:
            results.append(run_seed(int(seed), payload["env_kwargs"], payload["max_ticks"]))
        except (ProtocolError, OSError, RuntimeError, ValueError) as exc:
            results.append(
                {
                    "seed": int(seed),
                    "reason": f"error:{type(exc).__name__}",
                    "steps": 0,
                    "game_seconds": 0.0,
                }
            )
    return results


def expand_seeds(text: str) -> list[int]:
    """``"9100-9149,9151"`` -> a seed list."""
    seeds: list[int] = []
    for chunk in text.replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk[1:]:
            first, _, last = chunk.partition("-")
            seeds.extend(range(int(first), int(last) + 1))
        else:
            seeds.append(int(chunk))
    return seeds


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/compass_follower.py",
        description="Compass-follower navigation sanity check (RL-10 Phase A).",
    )
    parser.add_argument("--seeds", default="9100-9149", help="seed list / ranges")
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--character", default="warrior")
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--max-ticks", type=int, default=18000, help="episode tick cap")
    parser.add_argument("--enemy-limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min-clears", type=int, default=48, help="exit non-zero below this")
    parser.add_argument("--out", default=None, help="JSON report path")
    parser.add_argument("--csv", default=None, help="CSV report path")
    parser.add_argument("--game-project", default=None, help="game checkout (default: auto)")
    parser.add_argument("--godot-bin", default=None, help="godot binary (default: auto)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    seeds = expand_seeds(args.seeds)
    env_kwargs: dict[str, Any] = {
        "mode": "level",
        "level": args.level,
        "character": args.character,
        "frame_skip": args.frame_skip,
        "obs_grid": False,
        "obs_compass": True,
        "enemy_limit": args.enemy_limit,
        "max_ticks": args.max_ticks,
    }
    if args.game_project:
        env_kwargs["project"] = args.game_project
    if args.godot_bin:
        env_kwargs["godot_bin"] = args.godot_bin

    started = time.perf_counter()
    if args.workers > 1:
        payloads = [
            {
                "seeds": seeds[index :: args.workers],
                "env_kwargs": env_kwargs,
                "max_ticks": args.max_ticks,
            }
            for index in range(args.workers)
        ]
        context = multiprocessing.get_context("spawn")
        with context.Pool(args.workers) as pool:
            chunked = pool.map(_chunk_worker, payloads)
        results = [record for chunk in chunked for record in chunk]
        results.sort(key=lambda record: record["seed"])
    else:
        results = [run_seed(int(seed), env_kwargs, args.max_ticks) for seed in seeds]

    elapsed = time.perf_counter() - started
    clears = sum(1 for record in results if record["reason"] == "level_clear")
    report = {
        "clears": clears,
        "total": len(seeds),
        "rate": round(clears / len(seeds), 4) if seeds else 0.0,
        "min_clears": args.min_clears,
        "elapsed_seconds": round(elapsed, 1),
        "seeds": results,
    }
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.csv:
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["seed,terminal_reason,steps,game_seconds"]
        for record in results:
            lines.append(
                f"{record['seed']},{record['reason']},{record['steps']},{record['game_seconds']:.3f}"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"CLEARS {clears}/{len(seeds)} (min {args.min_clears})", file=sys.stderr)
    return 0 if clears >= args.min_clears else 1


if __name__ == "__main__":  # pragma: no cover - CLI guard
    raise SystemExit(main())
