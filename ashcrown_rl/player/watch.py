"""Watch a trained compact-PPO player in the rendered Godot RL scene.

Usage::

    python -m ashcrown_rl.player.watch                 # live window, run mode
    python -m ashcrown_rl.player.watch --mode level --level 1 --max-seconds 20 \
        --movie /tmp/player.avi

Windowed mode (no ``--movie``) opens a real Godot window on ``DISPLAY`` and
runs at the engine's real-time 60 physics ticks/s. Movie mode launches the same
RL scene through ``xvfb-run`` (when available) with Godot's MovieWriter
(``--write-movie`` + ``--fixed-fps 60``, no ``--headless``) and Mesa software
GL, so it needs no desktop. The engine protocol is blocking on the main thread,
so no frames are rendered while Python chooses an action; every captured frame
is a real simulation tick. Each RL decision renders 5 real physics ticks (the
engine's ``tick`` / ``game_seconds`` counter only advances 4), so all 5 frames
per decision are kept and playback runs at true game speed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import signal
import struct
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..launch import (
    GodotProcess,
    GodotProcessError,
    GodotUnavailable,
    LaunchConfig,
    default_game_project,
)
from ..protocol import GodotError, ProtocolError
from ..spaces import Layout
from .evaluate import (
    REAL_SECONDS_PER_GAME_SECOND,
    _diff_damage,
    _telem,
    load_player_policy,
    select_actions,
)
from .features import FeatureBuilder
from .ppo import is_level_clear

log = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "models/warrior_40M.pt"
FRAME_SKIP = 4
PHYSICS_TPS = 60
#: Frames Godot's MovieWriter produces before the first client episode frame:
#: the 240-tick warm-up (60 decision windows * 5 rendered frames) + 3 startup
#: / reset frames. The warm-up seed is pinned so this prelude is deterministic.
WARMUP_SEED = 5000
WARMUP_DECISIONS = 240 // FRAME_SKIP
#: Each RL decision window renders ``frame_skip + 1`` frames. Measured fact:
#: a decision simulates 5 real physics ticks (walk distance = 5 * move_speed /
#: 60) while the engine's ``tick`` / ``game_seconds`` counter advances only 4.
#: All 5 rendered frames are therefore real gameplay; none is extra or stale.
FRAMES_PER_DECISION = FRAME_SKIP + 1
MOVIE_PRELUDE_FRAMES = WARMUP_DECISIONS * FRAMES_PER_DECISION + 3
#: Observation config the compact player was trained with (matches Fleet).
PLAYER_OBS_ARGS: tuple[str, ...] = (
    "--rl-obs-grid=false",
    "--rl-obs-grid-radius=10",
    "--rl-perception-px=900.0",
    "--rl-expose-portal=true",
    "--rl-obs-blocked=false",
    "--rl-obs-compass=true",
)
#: Mesa software GL environment used for the Xvfb movie path (verified render).
MESA_ENV: dict[str, str] = {
    "LIBGL_ALWAYS_SOFTWARE": "1",
    "__GLX_VENDOR_LIBRARY_NAME": "mesa",
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/usr/share/glvnd/egl_vendor.d/50_mesa.json",
}


class WatchError(RuntimeError):
    """A user-facing watch setup/configuration error."""


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ashcrown_rl.player.watch")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--mode", choices=("level", "run"), default="run")
    p.add_argument("--level", type=int, default=1)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--character", default="warrior")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="stop after this many real seconds (0 = no extra cap)")
    p.add_argument("--stochastic", action="store_true",
                   help="sample actions instead of the deterministic argmax")
    p.add_argument("--device", default="cpu")
    p.add_argument("--movie", default=None, metavar="PATH",
                   help="record to a .avi or .mp4 file (no window required)")
    p.add_argument("--ffmpeg", default=None,
                   help="ffmpeg binary for .mp4 encoding (else $ASHCROWN_FFMPEG, "
                        "imageio_ffmpeg, or keep the .avi)")
    p.add_argument("--godot-bin", default=None)
    p.add_argument("--project", default=None)
    p.add_argument("--timeout", type=float, default=60.0)
    return p


def validate_args(args: argparse.Namespace) -> None:
    if not 1 <= int(args.level) <= 10:
        raise WatchError(f"--level must be inside 1..10, got {args.level!r}")
    if args.max_seconds is not None and float(args.max_seconds) <= 0:
        raise WatchError(f"--max-seconds must be > 0, got {args.max_seconds!r}")
    if args.movie is not None and Path(args.movie).suffix.lower() not in (".avi", ".mp4"):
        raise WatchError(
            f"--movie must end in .avi or .mp4, got {Path(args.movie).name!r}"
        )


# --------------------------------------------------------------------------- #
# AVI frame trimming (keep one frame per game tick)
# --------------------------------------------------------------------------- #
def _iter_avi_chunks(buf: bytes | bytearray, start: int,
                     end: int) -> list[tuple[bytes, int, int]]:
    """``(fourcc, chunk_start, data_start)`` for chunks in ``buf[start:end]``."""
    out: list[tuple[bytes, int, int]] = []
    pos = start
    while pos + 8 <= end:
        fourcc = bytes(buf[pos:pos + 4])
        size = struct.unpack_from("<I", buf, pos + 4)[0]
        data_start = pos + 8
        data_end = data_start + size
        if data_end > end:
            raise WatchError("malformed AVI: chunk runs past its parent")
        out.append((fourcc, pos, data_start))
        pos = data_end + (size & 1)
    return out


def _avi_lists(buf: bytes | bytearray) -> tuple[bytes, bytes]:
    """Raw sub-chunk bytes of the top-level ``hdrl`` and ``movi`` LISTs."""
    if len(buf) < 12 or bytes(buf[:4]) != b"RIFF" or bytes(buf[8:12]) != b"AVI ":
        raise WatchError("not a RIFF/AVI file")
    hdrl = movi = None
    for fourcc, start, data_start in _iter_avi_chunks(buf, 12, len(buf)):
        if fourcc != b"LIST":
            continue
        size = struct.unpack_from("<I", buf, start + 4)[0]
        kind = bytes(buf[data_start:data_start + 4])
        body = bytes(buf[data_start + 4:data_start + size])
        if kind == b"hdrl":
            hdrl = body
        elif kind == b"movi":
            movi = body
    if hdrl is None or movi is None:
        raise WatchError("AVI is missing its hdrl or movi LIST")
    return hdrl, movi


def _avi_video_groups(movi: bytes) -> list[bytes]:
    """Group each video chunk with the audio chunks that follow it."""
    groups: list[bytes] = []
    current: list[bytes] = []
    for fourcc, chunk_start, data_start in _iter_avi_chunks(movi, 0, len(movi)):
        size = struct.unpack_from("<I", movi, chunk_start + 4)[0]
        chunk_end = data_start + size + (size & 1)
        raw = movi[chunk_start:chunk_end]
        if fourcc[:2] == b"00" and fourcc[2:4] in (b"db", b"dc"):
            if current:
                groups.append(b"".join(current))
            current = [raw]
        else:
            current.append(raw)
    if current:
        groups.append(b"".join(current))
    return groups


def _avi_total_frames(path: Path) -> int:
    _hdrl, movi = _avi_lists(path.read_bytes())
    return len(_avi_video_groups(movi))


def keep_indices_for_steps(steps_ticks: Sequence[int], total_frames: int) -> list[int]:
    """Frame indices for the whole episode, keeping every real gameplay frame.

    Each decision window renders ``ticks_run + 1`` frames and all of them are
    real physics ticks: one RL decision simulates 5 real ticks while the
    engine's tick counter advances only 4. Only the deterministic warm-up /
    startup prelude is dropped; nothing belonging to the episode is removed.
    """
    raw_episode = sum(int(ticks) + 1 for ticks in steps_ticks)
    prelude = max(0, total_frames - raw_episode)
    return list(range(prelude, total_frames))


def trim_avi(path: Path, keep_indices: Sequence[int]) -> int:
    """Rewrite a Godot MJPEG+PCM AVI keeping only ``keep_indices`` video frames.

    Video chunks keep their paired audio chunks; the header's frame/audio
    lengths are patched so ffmpeg/ffprobe see a consistent, shorter file.
    Returns the number of frames kept.
    """
    hdrl, movi = _avi_lists(path.read_bytes())
    groups = _avi_video_groups(movi)
    if not groups:
        raise WatchError(f"{path} contains no video frames")
    if any(index < 0 or index >= len(groups) for index in keep_indices):
        raise WatchError(f"{path}: keep index out of range (0..{len(groups) - 1})")
    selected_groups = [groups[index] for index in keep_indices]
    selected = b"".join(selected_groups)
    kept_video = len(selected_groups)

    hdrl_buf = bytearray(hdrl)
    avih_data = None
    strh_datas: list[int] = []
    for fourcc, chunk_start, data_start in _iter_avi_chunks(hdrl_buf, 0, len(hdrl_buf)):
        if fourcc == b"avih":
            avih_data = data_start
        elif fourcc == b"LIST" and bytes(hdrl_buf[data_start:data_start + 4]) == b"strl":
            size = struct.unpack_from("<I", hdrl_buf, chunk_start + 4)[0]
            strl_end = data_start + size
            for sub, _sc, sd in _iter_avi_chunks(hdrl_buf, data_start + 4, strl_end):
                if sub == b"strh":
                    strh_datas.append(sd)
    if avih_data is None or not strh_datas:
        raise WatchError(f"{path}: incomplete AVI hdrl")
    struct.pack_into("<I", hdrl_buf, avih_data + 16, kept_video)
    struct.pack_into("<I", hdrl_buf, strh_datas[0] + 32, kept_video)
    if len(strh_datas) > 1:
        audio_bytes = 0
        for group in selected_groups:
            for fourcc, chunk_start, _ds in _iter_avi_chunks(group, 0, len(group)):
                if fourcc[:2] == b"01":
                    audio_bytes += struct.unpack_from("<I", group, chunk_start + 4)[0]
        sample_size = struct.unpack_from("<I", hdrl_buf, strh_datas[1] + 44)[0]
        if sample_size:
            struct.pack_into("<I", hdrl_buf, strh_datas[1] + 32,
                             audio_bytes // sample_size)

    hdrl_body = b"hdrl" + bytes(hdrl_buf)
    hdrl_chunk = b"LIST" + struct.pack("<I", len(hdrl_body)) + hdrl_body
    movi_body = b"movi" + selected
    movi_chunk = b"LIST" + struct.pack("<I", len(movi_body)) + movi_body
    if len(movi_body) & 1:
        movi_chunk += b"\x00"
    # Write idx1 so players and ffmpeg -ss can seek (offsets are relative to the
    # 'movi' FourCC, which sits 4 bytes into movi_body).
    index_entries = bytearray()
    cursor = 0
    for group in selected_groups:
        for fourcc, chunk_start, data_start in _iter_avi_chunks(group, 0, len(group)):
            size = struct.unpack_from("<I", group, chunk_start + 4)[0]
            chunk_end = data_start + size + (size & 1)
            is_video = fourcc[:2] == b"00" and fourcc[2:4] in (b"db", b"dc")
            flags = 0x10 if is_video else 0x0
            index_entries += struct.pack("<4sIII", fourcc, flags, 4 + cursor, size)
            cursor += chunk_end - chunk_start
    idx1_chunk = b"idx1" + struct.pack("<I", len(index_entries)) + bytes(index_entries)
    payload = hdrl_chunk + movi_chunk + idx1_chunk
    output = b"RIFF" + struct.pack("<I", 4 + len(payload)) + b"AVI " + payload
    tmp = path.with_name(f".{path.name}.trim.tmp")
    tmp.write_bytes(output)
    os.replace(tmp, path)
    return kept_video


# --------------------------------------------------------------------------- #
# Movie/output planning (pure, unit-tested)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MoviePlan:
    requested: Path
    record_path: Path
    final_path: Path
    transcode: bool
    fallback_avi: Path


def plan_movie(movie: str | os.PathLike[str]) -> MoviePlan:
    """Resolve where Godot records and where the final movie lives."""
    requested = Path(movie).expanduser()
    suffix = requested.suffix.lower()
    if suffix not in (".avi", ".mp4"):
        raise WatchError(f"--movie must end in .avi or .mp4, got {requested.name!r}")
    if suffix == ".avi":
        return MoviePlan(requested, requested, requested, False, requested)
    fallback = requested.with_suffix(".avi")
    record = requested.with_name(f".{requested.stem}.recording.avi")
    return MoviePlan(requested, record, requested, True, fallback)


def resolve_xvfb_prefix(*, movie: bool, display: str | None = None,
                       which: Any = shutil.which) -> tuple[str, ...]:
    """``xvfb-run -a`` prefix for movie mode, or ``()`` for a usable display."""
    if not movie:
        return ()
    xvfb_run = which("xvfb-run")
    if xvfb_run:
        return (str(xvfb_run), "-a")
    effective_display = os.environ.get("DISPLAY") if display is None else display
    if effective_display:
        return ()
    raise WatchError(
        "--movie needs a virtual display: xvfb-run was not found and DISPLAY is unset"
    )


#: One-line .mp4 hint when ``imageio_ffmpeg`` is not importable.
MP4_HINT = (
    "uv run --no-sync --with imageio-ffmpeg python -m ashcrown_rl.player.watch ..."
)


def _imageio_ffmpeg_importable() -> bool:
    try:
        import imageio_ffmpeg  # noqa: F401, PLC0415 - optional, never a dependency
    except Exception:  # ImportError or a broken optional install
        return False
    return True


def resolve_ffmpeg(explicit: str | None = None) -> str | None:
    """ffmpeg override, ``$ASHCROWN_FFMPEG``, then importable imageio_ffmpeg."""
    for candidate in (explicit, os.environ.get("ASHCROWN_FFMPEG")):
        if candidate:
            return candidate
    try:
        import imageio_ffmpeg  # noqa: PLC0415 - optional, never a package dependency
    except Exception:  # ImportError or a broken optional install
        return None
    try:
        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None


def transcode_command(ffmpeg: str, source: Path, target: Path) -> list[str]:
    """libx264/yuv420p/crf20/+faststart command that keeps every frame/audio."""
    return [
        str(ffmpeg), "-y", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k",
        str(target),
    ]


def transcode_to_mp4(ffmpeg: str | None, source: Path, target: Path) -> bool:
    """Encode ``source`` to ``target``; on any failure keep the source intact."""
    if not ffmpeg:
        return False
    command = transcode_command(ffmpeg, source, target)
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=3600
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("ffmpeg could not be run (%s); keeping the AVI", exc)
        return False
    if completed.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        tail = (completed.stderr or "").strip().splitlines()[-3:]
        log.warning(
            "ffmpeg failed (%s); keeping the AVI instead of %s",
            " | ".join(tail) or f"exit {completed.returncode}", target,
        )
        return False
    return True


def build_launch_config(
    args: argparse.Namespace,
    *,
    movie_plan: MoviePlan | None,
    command_prefix: tuple[str, ...] = (),
) -> LaunchConfig:
    """Build the Godot launch config for windowed or movie mode.

    Windowed mode omits ``--fixed-fps``: Godot's real-time 60 Hz physics clock
    paces each ``physics_frame`` await to 1/60 s of wall time. One RL decision
    awaits 5 physics frames (the arm frame plus the 4-tick loop) and simulates
    5 real physics ticks, even though the engine's tick counter advances only 4.
    The visible gameplay therefore advances 5/60 s per 5/60 s wall time at true
    real speed. Movie mode records every frame with ``--fixed-fps 60`` and keeps
    all 5 frames per decision, so playback also runs at true game speed.
    """
    rendered = movie_plan is not None
    return LaunchConfig(
        game_project=Path(args.project) if args.project else default_game_project(),
        godot_bin=args.godot_bin,
        timeout_sec=float(args.timeout),
        extra_args=PLAYER_OBS_ARGS,
        # The warm-up seed is pinned so the warm-up prelude has a fixed frame
        # count; the watched episode itself is seeded by the reset request.
        seed=WARMUP_SEED,
        headless=False,
        movie=None if movie_plan is None else str(movie_plan.record_path),
        command_prefix=command_prefix if rendered else (),
        env=dict(MESA_ENV) if rendered else {},
    )


# --------------------------------------------------------------------------- #
# Per-floor metrics
# --------------------------------------------------------------------------- #
class FloorTracker:
    """Tracks one episode (level or run) and emits one record per floor."""

    def __init__(self, *, seed: int, start_level: int, character: str) -> None:
        self.seed = int(seed)
        self.character = character
        self.floors: list[dict[str, Any]] = []
        self.level = int(start_level)
        self.seg_start_s = 0.0
        self.prev_game_s = 0.0
        self.seg_kills = 0
        self.prev_kills = 0
        self.damage_taken = 0.0
        self.damage_dealt = 0.0
        self.seg_damage_taken = 0.0
        self.seg_damage_by: dict[str, float] = {}
        self.seg_last_telem: dict[str, Any] = {}
        self.total_game_s = 0.0
        self.final_kills = 0
        self._open = False

    def on_reset(self, info: Mapping[str, Any]) -> None:
        self.level = int(info.get("level", self.level))
        self.seg_start_s = self.prev_game_s = float(info.get("game_seconds", 0.0))
        self.seg_kills = self.prev_kills = int(info.get("kills", 0) or 0)
        self.seg_damage_by = {}
        self.seg_last_telem = _telem(info)
        self.seg_damage_taken = 0.0
        self.damage_taken = self.damage_dealt = 0.0
        self._open = True

    def _emit(self, *, outcome: str, seconds: float, killer: str) -> dict[str, Any]:
        self._open = False
        game_seconds = max(float(seconds), 0.0)
        record = {
            "level": self.level,
            "outcome": outcome,
            "game_seconds": round(game_seconds, 3),
            "real_seconds": round(game_seconds * REAL_SECONDS_PER_GAME_SECOND, 3),
            "kills": int(self.seg_kills),
            "damage_taken": round(self.seg_damage_taken, 3),
            "killer": killer,
            "damage_by_enemy": {k: round(v, 3) for k, v in sorted(self.seg_damage_by.items())},
        }
        self.floors.append(record)
        print(
            f"floor level={record['level']} outcome={record['outcome']} "
            f"game_seconds={record['game_seconds']:.2f} "
            f"real_seconds={record['real_seconds']:.2f} kills={record['kills']} "
            f"damage_taken={record['damage_taken']:.1f} killer={record['killer'] or '-'}",
            flush=True,
        )
        return record

    def on_step(self, info: Mapping[str, Any], *, terminated: bool, truncated: bool) -> bool:
        """Consume one step; returns True when the episode ended."""
        events = info.get("events") or {}
        step_taken = float(events.get("damage_taken", 0.0) or 0.0)
        self.damage_taken += step_taken
        self.seg_damage_taken += step_taken
        self.damage_dealt += float(events.get("damage_dealt", 0.0) or 0.0)
        kills = int(info.get("kills", 0) or 0)
        if kills > self.prev_kills:
            self.seg_kills += kills - self.prev_kills
        self.prev_kills = kills
        self.final_kills = kills
        snap = _telem(info)
        for key, value in _diff_damage(snap, self.seg_last_telem).items():
            self.seg_damage_by[key] = self.seg_damage_by.get(key, 0.0) + value
        self.seg_last_telem = snap
        new_level = int(info.get("level", self.level))
        game_s = float(info.get("game_seconds", self.prev_game_s))
        self.total_game_s = game_s
        if new_level != self.level:
            self._emit(outcome="level_clear", seconds=self.prev_game_s - self.seg_start_s,
                       killer="")
            self.level = new_level
            self.seg_start_s = game_s
            self.seg_kills = 0
            self.seg_damage_taken = 0.0
            self.seg_damage_by = {}
            self._open = True
        self.prev_game_s = game_s
        if terminated or truncated:
            reason = str(info.get("terminal_reason", "") or
                         ("truncated" if truncated else "done"))
            died = reason in ("death", "run_died")
            killer = str((info.get("telemetry") or {}).get("killed_by", "") or "") if died else ""
            self._emit(outcome=reason, seconds=game_s - self.seg_start_s, killer=killer)
            return True
        return False

    def stop(self, reason: str = "stopped") -> None:
        """Emit the current floor if the operator stopped before a terminal."""
        if not self._open:
            return
        killer = str((self.seg_last_telem or {}).get("killer", "") or "")
        self._emit(outcome=reason, seconds=self.prev_game_s - self.seg_start_s,
                   killer=killer)

    def summary(self) -> dict[str, Any]:
        clears = sum(1 for floor in self.floors
                     if is_level_clear(int(floor["level"]), str(floor["outcome"])))
        deaths = sum(1 for floor in self.floors
                     if floor["outcome"] in ("death", "run_died"))
        return {
            "floors": len(self.floors),
            "clears": clears,
            "deaths": deaths,
            "game_seconds": round(self.total_game_s, 3),
            "real_seconds": round(
                self.total_game_s * REAL_SECONDS_PER_GAME_SECOND, 3
            ),
            "kills": int(sum(int(f["kills"]) for f in self.floors)),
            "final_level": self.level,
            "damage_taken": round(self.damage_taken, 3),
            "damage_dealt": round(self.damage_dealt, 3),
        }


# --------------------------------------------------------------------------- #
# Episode loop
# --------------------------------------------------------------------------- #
def _reset_payload(args: argparse.Namespace, *, max_ticks: int | None) -> dict[str, Any]:
    return {
        "seed": int(args.seed),
        "mode": str(args.mode),
        "level": int(args.level),
        "character": str(args.character),
        "frame_skip": FRAME_SKIP,
        "max_ticks": max_ticks,
        "obs_grid": False,
        "obs_grid_radius": 10,
        "perception_px": 900.0,
        "expose_portal": True,
        "obs_blocked": False,
        "obs_compass": True,
        "enemy_limit": -1,
        "reward_profile": "none",
        "reward_overrides": {},
        "hash_every_ticks": 100_000,
        "merchant_policy": "auto_heal" if args.mode == "run" else "none",
    }


def max_ticks_for_real_seconds(max_seconds: float | None) -> int | None:
    """Engine ``max_ticks`` cap corresponding to ``max_seconds`` real seconds."""
    if max_seconds is None:
        return None
    return int(round(float(max_seconds) * PHYSICS_TPS / REAL_SECONDS_PER_GAME_SECOND))


def _choose(policy: Any, obs_norm: Any, builder: FeatureBuilder,
            layout: Layout, obs: np.ndarray, mem_moves: np.ndarray,
            mem_attacks: np.ndarray, *, stochastic: bool) -> tuple[int, int]:
    moves, attacks = select_actions(
        policy, obs_norm, builder, layout, obs[None, :],
        mem_moves[None, :], mem_attacks[None, :], stochastic=stochastic)
    move, attack = int(moves[0]), int(attacks[0])
    mem_moves[:-1], mem_moves[-1] = mem_moves[1:], move
    mem_attacks[:-1], mem_attacks[-1] = mem_attacks[1:], attack
    return move, attack


def run_watch(args: argparse.Namespace) -> int:
    validate_args(args)
    movie = plan_movie(args.movie) if args.movie else None
    if movie is not None:
        movie.requested.parent.mkdir(parents=True, exist_ok=True)
        prefix = resolve_xvfb_prefix(movie=True)
    else:
        if not os.environ.get("DISPLAY"):
            raise WatchError(
                "no DISPLAY is set: windowed mode needs a desktop. "
                "Use --movie PATH to record under Xvfb without a display."
            )
        prefix = ()
    config = build_launch_config(args, movie_plan=movie, command_prefix=prefix)
    ffmpeg = resolve_ffmpeg(args.ffmpeg) if movie is not None and movie.transcode else None
    stop: dict[str, Any] = {"flag": False}
    previous_handlers: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        stop["flag"] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass

    process: GodotProcess | None = None
    client: Any = None
    tracker: FloorTracker | None = None
    policy = obs_norm = builder = layout = None
    mem_moves = np.zeros(4, dtype=np.int64)
    mem_attacks = np.zeros(4, dtype=np.float32)
    result_path: Path | None = None
    ended = False
    step_ticks_history: list[int] = []
    try:
        process = GodotProcess(config)
        process.start()
        client = process.connect(args.timeout)
        hello = client.hello or {}
        layout = Layout.from_handshake(hello)
        layout_hash = layout.layout_hash or str(hello.get("layout_hash", ""))
        policy, obs_norm, _raw = load_player_policy(
            args.checkpoint, layout_hash=layout_hash, device=args.device)
        torch.manual_seed(int(args.seed))
        builder = FeatureBuilder(layout)
        max_ticks = max_ticks_for_real_seconds(args.max_seconds)
        reset_payload = _reset_payload(args, max_ticks=max_ticks)
        reset = client.reset(**reset_payload)
        obs, info = reset.obs, reset.info
        tracker = FloorTracker(seed=args.seed, start_level=int(info.get("level", args.level)),
                               character=args.character)
        tracker.on_reset(info)
        print(
            f"watching checkpoint={args.checkpoint} mode={args.mode} "
            f"level={tracker.level} seed={args.seed} character={args.character} "
            f"movie={movie.requested if movie else '-'}",
            flush=True,
        )
        while not stop["flag"]:
            move, attack = _choose(policy, obs_norm, builder, layout, obs,
                                   mem_moves, mem_attacks, stochastic=args.stochastic)
            step = client.step(move, attack, 0)
            obs, info = step.obs, step.info
            step_ticks_history.append(int(info.get("step_ticks", FRAME_SKIP) or FRAME_SKIP))
            ended = tracker.on_step(info, terminated=step.terminated,
                                    truncated=step.truncated)
            if ended:
                break
            elapsed_real_s = (
                float(info.get("game_seconds", 0.0)) * REAL_SECONDS_PER_GAME_SECOND
            )
            if (args.max_seconds is not None
                    and elapsed_real_s >= float(args.max_seconds)):
                break
        if not ended and tracker is not None:
            tracker.stop("stopped" if stop["flag"] else "max_seconds")
        if tracker is not None:
            summary = tracker.summary()
            print(
                "summary: floors={floors} clears={clears} deaths={deaths} "
                "game_seconds={game_seconds:.2f} real_seconds={real_seconds:.2f} "
                "kills={kills} final_level={final_level} "
                "damage_taken={damage_taken:.1f}".format(**summary),
                flush=True,
            )
    except (WatchError, GodotUnavailable, GodotProcessError) as exc:
        print(f"watch: {exc}", file=os.sys.stderr, flush=True)
        return 2
    except (ProtocolError, GodotError) as exc:
        print(f"watch: protocol error: {exc}", file=os.sys.stderr, flush=True)
        return 1
    finally:
        if client is not None:
            try:
                client.close()  # sends the protocol close -> clean engine shutdown
            except Exception:
                pass
        if process is not None:
            process.close()
        for sig, previous in previous_handlers.items():
            try:
                signal.signal(sig, previous)
            except (ValueError, OSError):
                pass

    if movie is not None:
        result_path = movie.final_path
        total_frames = kept_frames = 0
        try:
            total_frames = _avi_total_frames(movie.record_path)
            keep = keep_indices_for_steps(step_ticks_history, total_frames)
            kept_frames = trim_avi(movie.record_path, keep)
        except (WatchError, OSError) as exc:
            print(f"watch: could not trim the recording: {exc}",
                  file=os.sys.stderr, flush=True)
        if movie.transcode:
            if transcode_to_mp4(ffmpeg, movie.record_path, movie.final_path):
                movie.record_path.unlink(missing_ok=True)
            else:
                if movie.record_path.exists():
                    os.replace(movie.record_path, movie.fallback_avi)
                result_path = movie.fallback_avi
                if not ffmpeg:
                    print(
                        f"watch: no ffmpeg found (--ffmpeg / ASHCROWN_FFMPEG / "
                        f"imageio_ffmpeg); kept {result_path}",
                        file=os.sys.stderr, flush=True,
                    )
                    if not _imageio_ffmpeg_importable():
                        print(f"watch: hint: {MP4_HINT}",
                              file=os.sys.stderr, flush=True)
                else:
                    print(
                        f"watch: could not encode {movie.final_path} with {ffmpeg} "
                        f"(needs libx264); kept {result_path}",
                        file=os.sys.stderr, flush=True,
                    )
        print(f"movie={result_path} frames={kept_frames or total_frames}"
              + (f" (dropped {total_frames - kept_frames} warm-up/startup frames)"
                 if kept_frames and total_frames > kept_frames else ""),
              flush=True)
        if tracker is not None:
            _write_json(result_path, args, tracker, result_path, total_frames, kept_frames)
    return 0


def _write_json(path: Path, args: argparse.Namespace, tracker: FloorTracker,
                movie_path: Path, frames_recorded: int = 0,
                frames_kept: int = 0) -> Path:
    payload = {
        "checkpoint": str(args.checkpoint),
        "mode": str(args.mode),
        "level": int(args.level),
        "seed": int(args.seed),
        "character": str(args.character),
        "stochastic": bool(args.stochastic),
        "device": str(args.device),
        "movie": str(movie_path),
        "frames_recorded": int(frames_recorded),
        "frames_kept": int(frames_kept),
        "frames_dropped": max(0, int(frames_recorded) - int(frames_kept)),
        "floors": tracker.floors,
        "summary": tracker.summary(),
    }
    target = path.with_suffix(".json")
    target.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        return run_watch(args)
    except WatchError as exc:
        print(f"watch: {exc}", file=os.sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
