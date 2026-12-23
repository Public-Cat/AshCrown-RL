"""Unit tests for ``python -m ashcrown_rl.player.watch`` (no Godot needed)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from ashcrown_rl.launch import LaunchConfig, default_game_project
from ashcrown_rl.player.evaluate import REAL_SECONDS_PER_GAME_SECOND
from ashcrown_rl.player.watch import (
    MESA_ENV,
    MOVIE_PRELUDE_FRAMES,
    MP4_HINT,
    PLAYER_OBS_ARGS,
    WARMUP_SEED,
    FloorTracker,
    WatchError,
    build_launch_config,
    build_parser,
    keep_indices_for_steps,
    max_ticks_for_real_seconds,
    plan_movie,
    resolve_ffmpeg,
    resolve_xvfb_prefix,
    transcode_command,
    validate_args,
)


def _fake_project_and_godot(tmp_path: Path) -> tuple[Path, Path]:
    project = tmp_path / "game"
    project.mkdir()
    (project / "project.godot").write_text("[application]\nconfig/name=\"t\"\n",
                                          encoding="utf-8")
    godot = tmp_path / "godot"
    godot.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    godot.chmod(0o755)
    return project, godot


def _args(*extra: str) -> Any:
    return build_parser().parse_args(list(extra))


def test_parser_defaults_and_options() -> None:
    args = _args()
    assert args.checkpoint == "models/warrior_40M.pt"
    assert args.mode == "run"
    assert args.level == 1
    assert args.seed == 5000
    assert args.character == "warrior"
    assert args.max_seconds is None
    assert args.stochastic is False
    assert args.device == "cpu"
    assert args.movie is None
    assert args.ffmpeg is None

    parsed = _args("--mode", "level", "--level", "3", "--seed", "7",
                   "--max-seconds", "2.5", "--stochastic", "--device", "cuda",
                   "--movie", "out.mp4", "--ffmpeg", "/bin/ff")
    assert parsed.mode == "level"
    assert parsed.level == 3
    assert parsed.seed == 7
    assert parsed.max_seconds == 2.5
    assert parsed.stochastic is True
    assert parsed.device == "cuda"
    assert parsed.movie == "out.mp4"
    assert parsed.ffmpeg == "/bin/ff"


def test_validate_args_rejects_bad_values() -> None:
    with pytest.raises(WatchError, match="--level"):
        validate_args(_args("--level", "11"))
    with pytest.raises(WatchError, match="--max-seconds"):
        validate_args(_args("--max-seconds", "0"))
    with pytest.raises(WatchError, match="--movie"):
        validate_args(_args("--movie", "out.mkv"))
    validate_args(_args("--movie", "out.mp4", "--max-seconds", "20"))


def test_plan_movie_avi_and_mp4(tmp_path: Path) -> None:
    avi = plan_movie(tmp_path / "clip.avi")
    assert avi.record_path == avi.final_path == avi.fallback_avi == tmp_path / "clip.avi"
    assert avi.transcode is False

    mp4 = plan_movie(tmp_path / "clip.mp4")
    assert mp4.requested == tmp_path / "clip.mp4"
    assert mp4.final_path == tmp_path / "clip.mp4"
    assert mp4.fallback_avi == tmp_path / "clip.avi"
    assert mp4.transcode is True
    assert mp4.record_path.suffix == ".avi"
    assert mp4.record_path != mp4.final_path

    with pytest.raises(WatchError):
        plan_movie(tmp_path / "clip.mkv")


def test_xvfb_prefix_only_for_movie_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    assert resolve_xvfb_prefix(movie=False) == ()
    assert resolve_xvfb_prefix(movie=True, which=lambda name: "/usr/bin/xvfb-run") == (
        "/usr/bin/xvfb-run", "-a")
    with pytest.raises(WatchError, match="DISPLAY"):
        resolve_xvfb_prefix(movie=True, which=lambda name: None)
    assert resolve_xvfb_prefix(movie=True, display=":0", which=lambda name: None) == ()


def test_ffmpeg_resolution_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASHCROWN_FFMPEG", "/env/ffmpeg")
    assert resolve_ffmpeg("/explicit/ffmpeg") == "/explicit/ffmpeg"
    assert resolve_ffmpeg() == "/env/ffmpeg"
    monkeypatch.delenv("ASHCROWN_FFMPEG", raising=False)
    fake = types.SimpleNamespace(get_ffmpeg_exe=lambda: "/imageio/ffmpeg")
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake)
    assert resolve_ffmpeg() == "/imageio/ffmpeg"
    monkeypatch.delitem(sys.modules, "imageio_ffmpeg")
    assert resolve_ffmpeg() is None


def test_transcode_command_contract(tmp_path: Path) -> None:
    source, target = tmp_path / "in.avi", tmp_path / "out.mp4"
    cmd = transcode_command("/usr/bin/ffmpeg", source, target)
    assert cmd[0] == "/usr/bin/ffmpeg"
    assert str(source) in cmd and str(target) in cmd
    joined = " ".join(cmd)
    for token in ("libx264", "yuv420p", "-crf 20", "+faststart", "-map 0:a?"):
        assert token in joined


def test_keep_indices_for_steps_keeps_all_five_frames_per_decision() -> None:
    total = MOVIE_PRELUDE_FRAMES + 30 * 5
    keep = keep_indices_for_steps([4] * 30, total)
    assert len(keep) == 150  # 30 decision windows * 5 real physics ticks
    assert keep[:5] == [MOVIE_PRELUDE_FRAMES, MOVIE_PRELUDE_FRAMES + 1,
                        MOVIE_PRELUDE_FRAMES + 2, MOVIE_PRELUDE_FRAMES + 3,
                        MOVIE_PRELUDE_FRAMES + 4]
    assert keep[-1] == total - 1


def test_keep_indices_for_steps_handles_short_terminal_window() -> None:
    total = MOVIE_PRELUDE_FRAMES + 2 * 5 + 3
    keep = keep_indices_for_steps([4, 4, 2], total)
    assert keep == list(range(MOVIE_PRELUDE_FRAMES, total))


def test_real_seconds_scale_and_max_seconds_are_real_time() -> None:
    assert REAL_SECONDS_PER_GAME_SECOND == pytest.approx(1.25)
    assert max_ticks_for_real_seconds(None) is None
    assert max_ticks_for_real_seconds(10.0) == 480  # 120 decisions * 4 engine ticks
    assert max_ticks_for_real_seconds(1.0) == 48
    assert MP4_HINT == (
        "uv run --no-sync --with imageio-ffmpeg python -m ashcrown_rl.player.watch ..."
    )


def test_floor_tracker_reports_real_seconds_next_to_game_seconds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    tracker = FloorTracker(seed=5000, start_level=1, character="warrior")
    tracker.on_reset({"level": 1, "game_seconds": 1.0, "kills": 0})
    ended = tracker.on_step(
        {"level": 1, "game_seconds": 3.0, "kills": 0, "events": {},
         "terminal_reason": "truncated"},
        terminated=False, truncated=True,
    )
    assert ended is True
    floor = tracker.floors[0]
    assert floor["game_seconds"] == 2.0
    assert floor["real_seconds"] == 2.5
    summary = tracker.summary()
    assert summary["game_seconds"] == 3.0
    assert summary["real_seconds"] == 3.75
    out = capsys.readouterr().out
    assert "game_seconds=2.00 real_seconds=2.50" in out


def test_movie_launch_command_is_rendered_and_fixed_fps(tmp_path: Path) -> None:
    project, godot = _fake_project_and_godot(tmp_path)
    movie_plan = plan_movie(tmp_path / "clip.avi")
    args = _args("--project", str(project), "--godot-bin", str(godot),
                 "--movie", str(movie_plan.requested), "--seed", "9")
    config = build_launch_config(args, movie_plan=movie_plan,
                                 command_prefix=("xvfb-run", "-a"))
    assert config.headless is False
    assert config.movie == str(movie_plan.record_path)
    assert config.seed == WARMUP_SEED  # pinned warm-up prelude
    assert config.env == MESA_ENV
    assert config.extra_args == PLAYER_OBS_ARGS

    cmd = config.build_command()
    assert cmd[:3] == ["xvfb-run", "-a", str(godot)]
    assert "--headless" not in cmd
    assert cmd[cmd.index("--write-movie") + 1] == str(movie_plan.record_path)
    assert cmd[cmd.index("--fixed-fps") + 1] == "60"
    assert "--path" in cmd and str(project) in cmd
    assert "res://scenes/rl/rl_env.tscn" in cmd
    assert "--" in cmd and "--rl-server=127.0.0.1:0" in cmd
    for flag in PLAYER_OBS_ARGS:
        assert flag in cmd


def test_windowed_launch_command_is_real_time_not_headless(tmp_path: Path) -> None:
    project, godot = _fake_project_and_godot(tmp_path)
    args = _args("--project", str(project), "--godot-bin", str(godot),
                 "--mode", "level", "--level", "1")
    config = build_launch_config(args, movie_plan=None)
    assert config.headless is False
    assert config.movie is None
    assert config.command_prefix == ()
    assert config.env == {}
    cmd = config.build_command()
    assert "--headless" not in cmd
    assert "--write-movie" not in cmd
    assert "--fixed-fps" not in cmd
    assert str(godot) in cmd


def test_default_launch_config_keeps_headless_contract(tmp_path: Path) -> None:
    project = tmp_path / "game"
    project.mkdir()
    (project / "project.godot").write_text("[application]\n", encoding="utf-8")
    godot = tmp_path / "godot"
    godot.write_text("#!/bin/sh\n", encoding="utf-8")
    godot.chmod(0o755)
    config = LaunchConfig(game_project=project, godot_bin=str(godot))
    assert config.headless is True and config.movie is None
    cmd = config.build_command()
    assert "--headless" in cmd
    assert cmd[cmd.index("--fixed-fps") + 1] == "60"
    assert "--disable-vsync" in cmd
    assert cmd[cmd.index("--audio-driver") + 1] == "Dummy"


def test_default_game_project_is_parent_of_training() -> None:
    project = default_game_project()
    assert project is not None
    assert (project / "project.godot").is_file()
