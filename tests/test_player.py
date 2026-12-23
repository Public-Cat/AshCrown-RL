"""Fast unit tests plus one integration test for the compact PPO player."""

from __future__ import annotations

import argparse
import json
import time
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ashcrown_rl.launch import find_godot
from ashcrown_rl.player.evaluate import REAL_SECONDS_PER_GAME_SECOND, LevelStats
from ashcrown_rl.player.features import (
    ATTACK_MASK_PX,
    COMPASS_FIELDS,
    COMPASS_START,
    ENEMY_DERIVED_N,
    ENEMY_DERIVED_START,
    FEATURE_LEN,
    FEATURE_VERSION,
    GLOBAL_START,
    HAZARD_DERIVED_START,
    MEMORY_ATTACKS_START,
    MEMORY_MOVES_START,
    ZERO_GLOBAL_FIELDS,
    FeatureBuilder,
    action_mask,
)
from ashcrown_rl.player.fleet import Fleet
from ashcrown_rl.player.ppo import (
    CheckpointError,
    Curriculum,
    Policy,
    ReturnScaler,
    RunningNorm,
    Trainer,
    Transition,
    _episode_means,
    _progress_columns,
    _progress_path,
    build_metadata,
    build_parser,
    compute_gae,
    fill_transition_values,
    is_level_clear,
    level_max_ticks,
    load_checkpoint,
    restore_checkpoint,
    reward_config_from_args,
    sample_logits,
    save_checkpoint,
)
from ashcrown_rl.player.reward import RewardConfig, compute_reward, init_reward_state
from ashcrown_rl.protocol import OBS_SCHEMA, PROTOCOL
from ashcrown_rl.spaces import Layout, fixture_path


def player_layout() -> Layout:
    data = json.loads(fixture_path().read_text(encoding="utf-8"))
    blocks = [b for b in data["blocks"] if b["name"] not in ("grid", "compass")]
    for block in blocks:
        block.pop("offset", None)
    blocks.append({"name": "compass", "size": len(COMPASS_FIELDS), "fields": list(COMPASS_FIELDS)})
    data["blocks"] = blocks
    data["obs_len"] = sum(int(b["size"]) for b in blocks)
    config = dict(data.get("observation_config") or {})
    config.update({"obs_grid": False, "obs_compass": True})
    data["observation_config"] = config
    return Layout.from_layout_dict(data)


def make_zero_obs(layout: Layout) -> np.ndarray:
    return np.zeros(layout.obs_len, dtype=np.float32)


def set_field(obs: np.ndarray, layout: Layout, block: str, field: str, value: float) -> None:
    obs[layout.offset(block, field)] = float(value)


def screen_to_rel_cells(px: float, py: float) -> tuple[float, float]:
    sx = px / 128.0
    sy = py / 128.0
    gx = sx * 0.5 + sy
    gy = sy - sx * 0.5
    return gx, gy


def test_evaluate_level_stats_reports_real_seconds() -> None:
    stats = LevelStats()
    stats.add(cleared=True, seconds=4.0, hp_lost=0.25, died=False,
              killed_by="", damage_by={"slime": 10.0})
    row = stats.row(1)
    assert row["mean_seconds"] == 4.0
    assert row["real_seconds"] == pytest.approx(4.0 * REAL_SECONDS_PER_GAME_SECOND)
    assert row["real_seconds"] == 5.0


def test_feature_geometry_and_zeros() -> None:
    layout = player_layout()
    builder = FeatureBuilder(layout)
    obs = make_zero_obs(layout)
    set_field(obs, layout, "player", "facing_cos", 1.0)
    set_field(obs, layout, "player", "facing_sin", 0.0)
    for name in ZERO_GLOBAL_FIELDS:
        set_field(obs, layout, "global", name, 0.5)
    set_field(obs, layout, "global", "level", 0.4)

    gx, gy = screen_to_rel_cells(150.0, 0.0)
    scale = layout.rel_cell_scale
    # enemy slot 0: 150 px in front of the player, facing down (0, 1)
    row0 = layout.block("enemies").offset
    obs[row0 + layout.index("enemies", "present")] = 1.0
    obs[row0 + layout.index("enemies", "rel_x")] = gx / scale
    obs[row0 + layout.index("enemies", "rel_y")] = gy / scale
    obs[row0 + layout.index("enemies", "facing_cos")] = 0.0
    obs[row0 + layout.index("enemies", "facing_sin")] = 1.0
    # slot 1: absent but garbage deltas must stay zero in derived features
    row1 = row0 + layout.block("enemies").shape[1]
    obs[row1 + layout.index("enemies", "present")] = 0.0
    obs[row1 + layout.index("enemies", "rel_x")] = 0.2
    obs[row1 + layout.index("enemies", "rel_y")] = -0.1

    feats = builder.build(obs[None, :], np.array([[1, 2, 3, 4]]), np.array([[1, 0, 1, 0]]))
    assert feats.shape == (1, FEATURE_LEN)
    f = feats[0]
    base = ENEMY_DERIVED_START
    assert f[base + 0] == pytest.approx(1.0, abs=1e-4)  # dx/150 clipped
    assert f[base + 1] == pytest.approx(0.0, abs=1e-4)
    assert f[base + 2] == pytest.approx(0.25, abs=1e-4)  # dx/600
    assert f[base + 3] == pytest.approx(0.0, abs=1e-4)
    assert f[base + 4] == pytest.approx(1.0, abs=1e-4)  # dist/150
    assert f[base + 5] == pytest.approx(0.25, abs=1e-4)  # dist/600
    assert f[base + 6] == pytest.approx(1.0, abs=1e-4)  # player forward
    assert f[base + 7] == pytest.approx(0.0, abs=1e-4)  # player lateral
    assert f[base + 8] == pytest.approx(0.0, abs=1e-4)  # enemy forward
    assert f[base + 9] == pytest.approx(1.0, abs=1e-4)  # enemy lateral
    assert np.all(f[base + ENEMY_DERIVED_N : base + 2 * ENEMY_DERIVED_N] == 0.0)
    # Global cross-mode fields are zeroed; level stays.
    gi = {name: i for i, name in enumerate(layout.block("global").fields)}
    for name in ZERO_GLOBAL_FIELDS:
        assert f[GLOBAL_START + gi[name]] == 0.0
    assert f[GLOBAL_START + gi["level"]] == pytest.approx(0.4)
    # Memory one-hot moves and attack bits.
    mem_moves = f[MEMORY_MOVES_START : MEMORY_MOVES_START + 36].reshape(4, 9)
    for i, mv in enumerate([1, 2, 3, 4]):
        assert mem_moves[i, mv] == 1.0 and mem_moves[i].sum() == 1.0
    assert np.all(f[MEMORY_ATTACKS_START : MEMORY_ATTACKS_START + 4] == [1, 0, 1, 0])
    # Hazard edge distance: hazard 30px away, radius 60px => (60-30)/200 = 0.15
    hrow = layout.block("hazards").offset
    hx, hy = screen_to_rel_cells(30.0, 0.0)
    obs[hrow + layout.index("hazards", "present")] = 1.0
    obs[hrow + layout.index("hazards", "rel_x")] = hx / scale
    obs[hrow + layout.index("hazards", "rel_y")] = hy / scale
    obs[hrow + layout.index("hazards", "radius")] = 60.0 / 200.0
    feats2 = builder.build(obs[None, :])
    assert feats2[0, HAZARD_DERIVED_START + 2] == pytest.approx(0.15, abs=1e-4)
    assert f[COMPASS_START] == 0.0


def test_action_mask() -> None:
    layout = player_layout()
    obs = np.zeros((2, layout.obs_len), dtype=np.float32)
    clears = [1, 0, 1, 0, 1, 0, 1, 0]
    for row in range(2):
        for i, value in enumerate(clears, start=1):
            obs[row, layout.offset("compass", f"move_clear_{i}")] = value
    mask = action_mask(obs, layout)
    assert mask.shape == (2, 11)
    assert np.all(mask[:, 0])
    expected_moves = np.array([True, True, False, True, False, True, False, True, False])
    assert np.all(mask[:, :9] == expected_moves)
    assert np.all(mask[:, 9])
    assert not np.any(mask[:, 10])
    mask1 = action_mask(obs[0], layout)
    assert mask1.shape == (1, 11) and np.all(mask1[0, :9] == expected_moves)


def test_attack_mask_range() -> None:
    layout = player_layout()
    scale = layout.rel_cell_scale
    eb = layout.block("enemies")
    ei = {name: i for i, name in enumerate(eb.fields)}

    def enemy_obs(px: float, py: float = 0.0, slot: int = 0,
                  present: float = 1.0) -> np.ndarray:
        obs = make_zero_obs(layout)
        base = eb.offset + slot * eb.shape[1]
        obs[base + ei["present"]] = present
        rx, ry = screen_to_rel_cells(px, py)
        obs[base + ei["rel_x"]] = rx / scale
        obs[base + ei["rel_y"]] = ry / scale
        return obs

    obs = np.stack([make_zero_obs(layout), enemy_obs(100.0), enemy_obs(400.0)])
    mask = action_mask(obs, layout)
    assert mask.shape == (3, 11)
    assert not mask[0, 10]
    assert mask[1, 10]
    assert not mask[2, 10]
    assert np.all(mask[:, 9])
    assert action_mask(enemy_obs(ATTACK_MASK_PX), layout)[0, 10]
    assert not action_mask(enemy_obs(ATTACK_MASK_PX + 1.0), layout)[0, 10]
    assert not action_mask(enemy_obs(100.0, slot=8), layout)[0, 10]
    assert action_mask(enemy_obs(100.0, slot=7), layout)[0, 10]
    assert not action_mask(enemy_obs(100.0, present=0.0), layout)[0, 10]


def test_masked_policy_never_samples_masked_attack_and_finite_entropy() -> None:
    torch.manual_seed(0)
    policy = Policy(FEATURE_LEN).eval()
    assert torch.allclose(policy.actor.attack_head.bias, torch.tensor([0.0, -3.0]))
    x = torch.randn(64, FEATURE_LEN)
    mask = torch.ones(64, 11, dtype=torch.bool)
    mask[:, [1, 3, 5, 7]] = False
    mask[:32, 10] = False
    with torch.no_grad():
        move_logits, attack_logits, _ = policy(x, mask)
        lpm, lpa = torch.log_softmax(move_logits, -1), torch.log_softmax(attack_logits, -1)
        entropy = -(lpm.exp() * lpm).sum(-1) - (lpa.exp() * lpa).sum(-1)
        assert torch.isfinite(entropy).all()
        logits = torch.cat((move_logits, attack_logits), dim=1).numpy()
    u = np.random.default_rng(0).random((64, 2))
    moves, _ = sample_logits(logits[:, :9], u[:, 0])
    attacks, _ = sample_logits(logits[:, 9:], u[:, 1])
    assert not np.isin(moves, [1, 3, 5, 7]).any()
    assert np.all(attacks[:32] == 0)
    with torch.no_grad():
        _, allowed_attack, _ = policy(torch.zeros(1, FEATURE_LEN), torch.ones(1, 11))
        attack_prob = torch.softmax(allowed_attack, -1)[0, 1].item()
    assert 0.03 < attack_prob < 0.07


def _info(goal_id: str, dist: float, **kwargs: object) -> dict:
    info = {
        "compass": {"goal_id": goal_id, "goal_distance_smooth": dist},
        "level": 1,
        "max_hp": 100.0,
        "events": {},
        "terminal_reason": "",
    }
    info.update(kwargs)
    return info


def test_reward_shaping_goal_terminal_truncation() -> None:
    s0 = init_reward_state(_info("a", 10.0))
    r_first, s1 = compute_reward(_info("a", 10.0), s0)
    assert r_first == pytest.approx(-0.01)  # first step: no shaping
    info = _info("a", 8.0, events={"damage_dealt": 40.0, "damage_taken": 20.0, "kills": 1})
    reward, s2 = compute_reward(info, s1)
    expected = -0.01 + 1.0 - 0.6 + 0.5 + 0.15 * (10.0 - 8.0)
    assert reward == pytest.approx(expected)
    # Goal change suppresses shaping.
    r_change, _ = compute_reward(_info("b", 1.0), s2)
    assert r_change == pytest.approx(-0.01)
    # Level change suppresses shaping.
    r_level, _ = compute_reward(_info("a", 1.0, level=2), s2)
    assert r_level == pytest.approx(-0.01)
    # Terminal suppresses shaping and adds portal/victory/death.
    r_term, _ = compute_reward(
        _info("a", 1.0, events={"portal_entered": 1}, terminal_reason="level_clear"),
        s2,
        terminated=True,
    )
    assert r_term == pytest.approx(-0.01 + 10.0)
    r_vic, _ = compute_reward(_info("a", 1.0, terminal_reason="victory"), s2, terminated=True)
    assert r_vic == pytest.approx(-0.01 + 20.0)
    r_dead, _ = compute_reward(
        _info("a", 1.0, events={"died": 1}, terminal_reason="death"), s2, terminated=True
    )
    assert r_dead == pytest.approx(-0.01 - 3.0)
    # Truncation suppresses shaping and is not a death.
    r_trunc, _ = compute_reward(_info("a", 1.0), s2, truncated=True)
    assert r_trunc == pytest.approx(-0.01)
    # Shaping clip.
    r_clip, _ = compute_reward(_info("a", 0.0), s2)
    assert r_clip == pytest.approx(-0.01 + 0.5)


def test_reward_config_defaults_and_overrides() -> None:
    cfg = RewardConfig()
    assert cfg.step == pytest.approx(-0.01)
    assert cfg.death == pytest.approx(-3.0)
    assert cfg.damage_taken_gain == pytest.approx(-3.0)
    assert cfg.kill == pytest.approx(0.5)
    assert cfg.portal == pytest.approx(10.0)
    custom = RewardConfig(step=-0.02, death=-4.0, damage_taken_gain=-1.0, kill=2.0, portal=7.0)
    s0 = init_reward_state(_info("a", 10.0))
    r_step, s1 = compute_reward(_info("a", 10.0), s0, config=custom)
    assert r_step == pytest.approx(-0.02)
    info = _info("a", 10.0, events={"damage_taken": 20.0, "kills": 1})
    reward, s2 = compute_reward(info, s1, config=custom)
    assert reward == pytest.approx(-0.02 - 0.2 + 2.0)
    r_dead, _ = compute_reward(
        _info("a", 10.0, events={"died": 1}, terminal_reason="death"), s2,
        terminated=True, config=custom,
    )
    assert r_dead == pytest.approx(-0.02 - 4.0)
    r_portal, _ = compute_reward(
        _info("a", 10.0, events={"portal_entered": 1}, terminal_reason="level_clear"), s2,
        terminated=True, config=custom,
    )
    assert r_portal == pytest.approx(-0.02 + 7.0)


def test_cli_reward_flags_defaults_custom_and_legacy_namespace() -> None:
    defaults = RewardConfig()
    args = build_parser().parse_args([])
    assert args.r_step == defaults.step
    assert args.r_death == defaults.death
    assert args.r_taken == defaults.damage_taken_gain
    assert args.r_kill == defaults.kill
    assert args.r_portal == defaults.portal
    assert reward_config_from_args(args) == defaults
    custom = build_parser().parse_args([
        "--r-step", "-0.02", "--r-death", "-4.0", "--r-taken", "-1.0",
        "--r-kill", "2.0", "--r-portal", "7.0",
    ])
    cfg = reward_config_from_args(custom)
    assert cfg == RewardConfig(
        step=-0.02, death=-4.0, damage_taken_gain=-1.0, kill=2.0, portal=7.0)
    assert reward_config_from_args(argparse.Namespace()) == defaults


def test_metadata_records_reward_flags() -> None:
    args = build_parser().parse_args([
        "--r-step", "-0.03", "--r-death", "-5.0", "--r-taken", "-1.25",
        "--r-kill", "1.5", "--r-portal", "8.0",
    ])
    fleet = SimpleNamespace(
        protocol=PROTOCOL, obs_schema=OBS_SCHEMA, layout_hash="hash-a",
        layout=SimpleNamespace(observation_config={"obs_grid": False}),
    )
    meta = build_metadata(fleet, args)
    assert meta["args"]["r_step"] == -0.03
    assert meta["args"]["r_death"] == -5.0
    assert meta["args"]["r_taken"] == -1.25
    assert meta["args"]["r_kill"] == 1.5
    assert meta["args"]["r_portal"] == 8.0


def test_old_checkpoint_resume_keeps_new_reward_config(tmp_path: Path) -> None:
    fleet = SimpleNamespace(num_envs=1, layout=player_layout(), layout_hash="hash-a",
                            protocol=PROTOCOL, obs_schema=OBS_SCHEMA)
    args = build_parser().parse_args(["--r-step", "-0.03", "--r-death", "-5.0"])
    trainer = Trainer(args, fleet)
    old_args = {k: v for k, v in vars(args).items() if not k.startswith("r_")}
    meta = dict(trainer.metadata(), args=old_args)
    path = tmp_path / "old.pt"
    save_checkpoint(
        path, policy=trainer.policy, optimizer=trainer.optimizer,
        obs_norm=trainer.obs_norm, reward_scaler=trainer.reward_scaler,
        curriculum=trainer.curriculum, step=10, metadata=meta, args=old_args,
    )
    raw = load_checkpoint(path, expected_layout_hash="hash-a")
    assert "r_step" not in raw["args"]
    assert "r_death" not in raw["metadata"]["args"]
    restore_checkpoint(
        raw, policy=trainer.policy, optimizer=trainer.optimizer,
        obs_norm=trainer.obs_norm, reward_scaler=trainer.reward_scaler,
        curriculum=trainer.curriculum,
    )
    assert trainer.reward_config.step == pytest.approx(-0.03)
    assert trainer.reward_config.death == pytest.approx(-5.0)
    assert trainer.reward_config.damage_taken_gain == pytest.approx(-3.0)
    default_trainer = Trainer(build_parser().parse_args([]), fleet)
    restore_checkpoint(raw, policy=default_trainer.policy, curriculum=default_trainer.curriculum)
    assert default_trainer.reward_config == RewardConfig()


def _tr(value: float, reward: float, next_value: float, *, terminated: bool = False,
        cut: bool = False) -> Transition:
    return Transition(
        feat=np.zeros(1, dtype=np.float32), mask=np.ones(11, dtype=bool),
        move=0, attack=0, logp=0.0, value=value, reward=reward,
        next_value=next_value, terminated=terminated, cut_before=cut,
    )


def test_gae_hand_computed_mixed_segments() -> None:
    gamma, lam = 0.9, 0.5
    transitions = [
        _tr(1.0, 0.5, 99.0, cut=True),
        _tr(1.5, 1.0, 2.0),
        _tr(2.0, 0.0, 99.0, cut=True),
        _tr(1.0, 5.0, 99.0, terminated=True),
        _tr(0.25, 0.1, 0.5, cut=True),
    ]
    adv, ret = compute_gae(transitions, gamma, lam)
    # Segment 1: t1 uses truncation-like bootstrap 2.0; t0 chains from t1.
    a1 = 1.0 + gamma * 2.0 - 1.5
    a0 = 0.5 + gamma * 1.5 - 1.0 + gamma * lam * a1
    # Segment 2: t3 is terminal (bootstrap 0 regardless of stored next_value).
    a3 = 5.0 - 1.0
    a2 = 0.0 + gamma * 1.0 - 2.0 + gamma * lam * a3
    # Segment 3: cut segment end bootstraps from next_value.
    a4 = 0.1 + gamma * 0.5 - 0.25
    expected_adv = np.array([a0, a1, a2, a3, a4])
    expected_ret = expected_adv + np.array([1.0, 1.5, 2.0, 1.0, 0.25])
    assert np.allclose(adv, expected_adv)
    assert np.allclose(ret, expected_ret)


def test_deferred_critic_values_match_per_step_advantages() -> None:
    torch.manual_seed(11)
    policy = Policy(FEATURE_LEN)
    obs_norm = RunningNorm(FEATURE_LEN)
    rng = np.random.default_rng(12)
    obs_norm.update(rng.normal(size=(16, FEATURE_LEN)).astype(np.float32))
    feats = [rng.normal(size=FEATURE_LEN).astype(np.float32) for _ in range(7)]
    next_feats = [rng.normal(size=FEATURE_LEN).astype(np.float32) for _ in range(7)]
    # Segment A: normal then truncation; B: normal then termination;
    # C: two normal steps then a non-terminated rollout cut.
    specs = [
        (False, False, True, 0),
        (False, True, False, 1),
        (False, False, True, 2),
        (True, False, False, None),
        (False, False, True, 4),
        (False, False, False, 5),
        (False, False, False, 6),
    ]
    transitions = [
        Transition(
            feat=feats[i], mask=np.ones(11, dtype=bool), move=0, attack=0, logp=0.0,
            reward=0.5 + i, terminated=term, truncated=trunc, cut_before=cut,
            next_feat=next_feats[ni] if ni is not None else None,
        )
        for i, (term, trunc, cut, ni) in enumerate(specs)
    ]
    fill_transition_values(policy, obs_norm, transitions, "cpu")
    expected = []
    with torch.no_grad():
        for i, t in enumerate(transitions):
            value = policy.critic(
                torch.from_numpy(obs_norm.normalize(t.feat[None]))).item()
            next_value = 0.0
            if i == len(transitions) - 1 or transitions[i + 1].cut_before:
                if not t.terminated:
                    assert t.next_feat is not None
                    next_value = policy.critic(
                        torch.from_numpy(obs_norm.normalize(t.next_feat[None]))).item()
            assert t.value == pytest.approx(value, abs=1e-5)
            exp = copy(t)
            exp.value, exp.next_value = value, next_value
            expected.append(exp)
            if i == 1 or i == 6:  # truncated / rollout-cut segment ends bootstrap
                assert t.next_value == pytest.approx(next_value, abs=1e-5)
    adv, ret = compute_gae(transitions, 0.99, 0.95)
    exp_adv, exp_ret = compute_gae(expected, 0.99, 0.95)
    assert np.allclose(adv, exp_adv)
    assert np.allclose(ret, exp_ret)


def test_reduced_enemy_episodes_do_not_unlock() -> None:
    cur = Curriculum()
    for i in range(60):
        cur.record_episode(2, "level_clear", enemy_limit=4 if i % 2 else 0)
    assert cur.unlocked == 2
    assert cur.clear_rate(2) == 0.0
    assert cur.ema[2] == 0.0
    assert cur.episodes[2] == 60
    cur.record_episode(2, "level_clear", enemy_limit=-1)
    assert cur.episodes[2] == 61
    assert cur.clear_rate(2) == 1.0
    assert cur.ema[2] == pytest.approx(0.1)
    for _ in range(29):
        cur.record_episode(2, "level_clear")
    assert cur.unlocked == 3


def test_curriculum_trunc_rate_window_and_legacy_state() -> None:
    cur = Curriculum()
    for i in range(30):
        reason = "truncated" if i < 6 else ("level_clear" if i % 2 == 0 else "death")
        cur.record_episode(3, reason)
    assert cur.trunc_rate(3) == pytest.approx(0.2)
    assert cur.clear_rate(3) == pytest.approx(0.4)
    cur.record_episode(3, "truncated", enemy_limit=0)
    assert cur.trunc_rate(3) == pytest.approx(0.2)
    assert cur.clear_rate(3) == pytest.approx(0.4)
    for _ in range(30):
        cur.record_episode(3, "level_clear")
    assert cur.trunc_rate(3) == 0.0
    assert cur.clear_rate(3) == 1.0
    mixed = Curriculum()
    mixed.record_episode(2, "truncated")
    mixed.record_episode(2, "level_clear")
    restored = Curriculum()
    restored.load_state_dict(mixed.state_dict())
    assert restored.trunc_rate(2) == pytest.approx(0.5)
    assert restored.clear_rate(2) == pytest.approx(0.5)
    legacy = Curriculum()
    legacy.load_state_dict({
        "unlocked": 2, "recent": {"2": [1, 0, 1]}, "ema": {"2": 0.5}, "episodes": {"2": 3},
    })
    assert legacy.clear_rate(2) == pytest.approx(2 / 3)
    assert legacy.trunc_rate(2) == 0.0


def test_progress_columns_include_level_trunc_rate() -> None:
    cols = _progress_columns()
    for lv in range(1, 11):
        assert f"l{lv}_clear_rate" in cols
        assert f"l{lv}_trunc_rate" in cols
        assert f"l{lv}_ema" in cols
        assert f"l{lv}_episodes" in cols
    for column in ("steps", "wall_seconds", "sps", "policy_loss", "value_loss", "entropy",
                   "approx_kl", "explained_var", "attack_rate", "unlocked", "total_episodes",
                   "ep_return", "ep_kills", "ep_damage_dealt", "ep_damage_taken", "ep_seconds",
                   "death_frac", "trunc_frac", "clear_frac", "move_cells", "drill_clear_rate",
                   "drill_l3", "drill_l6", "drill_l9",
                   "teach_coef", "teach_frac", "teach_agree", "teach_loss"):
        assert column in cols


def test_progress_path_avoids_mixing_headers(tmp_path: Path) -> None:
    old = tmp_path / "progress.csv"
    old.write_text("steps,old_column\n1,2\n", encoding="utf-8")
    path = _progress_path(tmp_path, ["steps", "sps"])
    assert path == tmp_path / "progress_2.csv"
    assert path.read_text(encoding="utf-8") == "steps,sps\n"
    assert old.read_text(encoding="utf-8") == "steps,old_column\n1,2\n"
    means = _episode_means([])
    assert means["ep_return"] == 0.0 and means["clear_frac"] == 0.0
    assert means["move_cells"] == 0.0


def test_checkpoint_roundtrip_and_mismatch(tmp_path: Path) -> None:
    torch.manual_seed(0)
    policy = Policy(FEATURE_LEN)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    obs_norm = RunningNorm(FEATURE_LEN)
    obs_norm.update(np.random.default_rng(0).normal(size=(8, FEATURE_LEN)).astype(np.float32))
    scaler = ReturnScaler()
    for value in [1.0, -0.5, 2.0]:
        scaler.update(value)
    curriculum = Curriculum()
    curriculum.record_episode(1, "level_clear")
    meta = {
        "protocol": PROTOCOL,
        "obs_schema": OBS_SCHEMA,
        "layout_hash": "hash-a",
        "observation_config": {"obs_grid": False},
        "feature_version": FEATURE_VERSION,
        "frame_skip": 4,
        "git_commit": "test",
        "args": {},
    }
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path, policy=policy, optimizer=optimizer, obs_norm=obs_norm,
        reward_scaler=scaler, curriculum=curriculum, step=123, metadata=meta,
    )
    raw = load_checkpoint(path, expected_layout_hash="hash-a")
    restored = Policy(FEATURE_LEN)
    opt2 = torch.optim.Adam(restored.parameters(), lr=1e-3)
    norm2 = RunningNorm(FEATURE_LEN)
    scaler2 = ReturnScaler()
    cur2 = Curriculum()
    restore_checkpoint(
        raw, policy=restored, optimizer=opt2, obs_norm=norm2,
        reward_scaler=scaler2, curriculum=cur2,
    )
    assert raw["step"] == 123
    assert np.allclose(norm2.mean, obs_norm.mean)
    assert scaler2.count == pytest.approx(3.0)
    assert cur2.episodes[1] == 1
    x = torch.randn(4, FEATURE_LEN)
    mask = torch.ones(4, 11, dtype=torch.bool)
    with torch.no_grad():
        a = policy.eval()(x, mask)
        b = restored.eval()(x, mask)
    for left, right in zip(a, b, strict=False):
        assert torch.allclose(left, right)
    with pytest.raises(CheckpointError):
        load_checkpoint(path, expected_layout_hash="hash-b")
    with pytest.raises(CheckpointError):
        load_checkpoint(path, expected_layout_hash="hash-a", expected_feature_version="v0")
    bad_meta = dict(meta, feature_version="v0")
    bad_path = tmp_path / "bad.pt"
    save_checkpoint(
        bad_path, policy=policy, optimizer=optimizer, obs_norm=obs_norm,
        reward_scaler=scaler, curriculum=curriculum, step=1, metadata=bad_meta,
    )
    with pytest.raises(CheckpointError):
        load_checkpoint(bad_path, expected_layout_hash="hash-a")


def test_elite_drill_sampling_ignores_enemy_ramp() -> None:
    rng = np.random.default_rng(7)
    cur = Curriculum(elite_drill=1.0, enemy_ramp=0.0)
    limits, selects = set(), set()
    for _ in range(100):
        limit, select = cur.sample_enemy_selection(3, 10_000_000, "level", rng)
        limits.add(limit)
        selects.add(select)
    assert selects == {"elite"}
    assert limits <= {1, 2, 4}
    assert {1, 2, 4} <= limits
    for level in (6, 9):
        _, select = cur.sample_enemy_selection(level, 10_000_000, "level", rng)
        assert select == "elite"
    assert cur.sample_enemy_selection(3, 0, "run", rng)[1] == "near"
    assert cur.sample_enemy_selection(1, 0, "level", rng) == (-1, "near")
    no_drill = Curriculum(elite_drill=0.0)
    assert no_drill.sample_enemy_selection(3, 0, "level", rng)[1] == "near"


def test_elite_drill_window_is_separate_and_persisted() -> None:
    cur = Curriculum()
    for i in range(30):
        cur.record_episode(
            3, "level_clear" if i % 2 == 0 else "truncated",
            enemy_limit=1, enemy_select="elite")
    assert cur.unlocked == 2
    assert cur.clear_rate(3) == 0.0
    assert cur.trunc_rate(3) == 0.0
    assert cur.ema[3] == 0.0
    assert cur.drill_clear_rate() == pytest.approx(0.5)
    for _ in range(30):
        cur.record_episode(3, "level_clear", enemy_limit=2, enemy_select="elite")
    assert cur.drill_clear_rate() == pytest.approx(1.0)
    restored = Curriculum()
    restored.load_state_dict(cur.state_dict())
    assert restored.drill_clear_rate() == pytest.approx(1.0)
    legacy = Curriculum()
    legacy.load_state_dict({"unlocked": 2, "recent": {}, "ema": {}, "episodes": {}})
    assert legacy.drill_clear_rate() == 0.0


def test_elite_drill_cli_default() -> None:
    args = build_parser().parse_args([])
    assert args.elite_drill == pytest.approx(0.4)
    custom = build_parser().parse_args(["--elite-drill", "0.75"])
    assert custom.elite_drill == pytest.approx(0.75)


def test_curriculum_sampling_and_unlock() -> None:
    rng = np.random.default_rng(1)
    cur = Curriculum(enemy_ramp=1000.0)
    assert cur.unlocked == 2
    samples = [cur.sample_level(rng) for _ in range(200)]
    assert set(samples) <= {1, 2}
    assert cur.sampling_weight(1) == pytest.approx(1.15)
    for _ in range(10):
        cur.record_episode(1, "level_clear")
    assert cur.sampling_weight(1) == pytest.approx(0.15)
    assert cur.unlocked == 2
    for i in range(30):
        cur.record_episode(2, "level_clear" if i % 2 == 0 else "death")
    assert cur.clear_rate(2) == pytest.approx(0.5)
    assert cur.unlocked == 3
    assert set(cur.sample_level(rng) for _ in range(200)) <= {1, 2, 3}
    assert Curriculum(unlock_all=True).unlocked == 10
    assert is_level_clear(9, "level_clear")
    assert not is_level_clear(9, "victory")
    assert is_level_clear(10, "victory")
    assert not is_level_clear(10, "level_clear")
    assert level_max_ticks(1) == 10_800
    assert level_max_ticks(5) == 18_000
    assert level_max_ticks(6) == 10_800
    assert level_max_ticks(10) == 18_000
    limits = {cur.sample_enemy_limit(1, 0, "level", rng) for _ in range(300)}
    assert limits <= {0, 1, 2, 4, -1}
    assert -1 in limits and len(limits) > 1
    assert {cur.sample_enemy_limit(1, 1000, "level", rng) for _ in range(50)} == {-1}
    assert cur.sample_enemy_limit(5, 0, "level", rng) == -1
    assert cur.sample_enemy_limit(10, 0, "level", rng) == -1
    assert cur.sample_enemy_limit(1, 0, "run", rng) == -1


def _godot_bin() -> str | None:
    found = find_godot()
    if found:
        return found
    fallback = Path.home() / "tools" / "godot"
    return str(fallback) if fallback.is_file() else None


def test_fleet_reset_payload_always_sends_sticky_fields() -> None:
    fleet = Fleet.__new__(Fleet)
    fleet.mode, fleet.character = "level", "warrior"
    client = SimpleNamespace(hello={
        "observation_config": {
            "obs_grid": False, "obs_grid_radius": 8, "perception_px": 500.0,
            "expose_portal": False, "obs_blocked": True, "obs_compass": True,
        },
    })
    fleet._slots = [SimpleNamespace(client=client)]

    drill = fleet._reset_payload(
        0, level=3, enemy_limit=1, enemy_select="elite", merchant_policy="auto_heal")
    assert drill["enemy_select"] == "elite"
    assert drill["merchant_policy"] == "auto_heal"
    assert drill["enemy_limit"] == 1
    assert drill["seed"] == -1
    assert "max_ticks" not in drill

    defaults = fleet._reset_payload(0, level=5)
    assert defaults["enemy_select"] == "near"
    assert defaults["merchant_policy"] == "none"
    assert defaults["enemy_limit"] == -1
    assert defaults["seed"] == -1
    assert "max_ticks" not in defaults

    explicit = fleet._reset_payload(0, level=1, seed=123, max_ticks=600)
    assert explicit["seed"] == 123
    assert explicit["max_ticks"] == 600


@pytest.mark.integration
def test_fleet_reset_does_not_inherit_sticky_config() -> None:
    godot = _godot_bin()
    if godot is None:
        pytest.skip("godot binary unavailable")
    fleet = Fleet(
        1, mode="level", character="warrior", godot_bin=godot,
        timeout=30.0, request_timeout=60.0, install_signals=False,
    )
    try:
        def reset_and_wait(level: int, *, seed: int, enemy_limit: int = -1,
                           enemy_select: str | None = None) -> dict:
            kwargs = {"seed": seed, "level": level, "enemy_limit": enemy_limit}
            if enemy_select is not None:
                kwargs["enemy_select"] = enemy_select
            fleet.reset(0, **kwargs)
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                for ev in fleet.poll(timeout=0.1):
                    if ev.kind == "error":
                        pytest.fail(f"fleet error: {ev.error}")
                    if ev.kind == "reset":
                        return ev.info
            pytest.fail(f"timed out waiting for level {level} reset")

        elite = reset_and_wait(3, seed=101, enemy_limit=1, enemy_select="elite")
        assert elite["level"] == 3
        level5 = reset_and_wait(5, seed=102)
        assert level5["level"] == 5
        level10 = reset_and_wait(10, seed=103)
        assert level10["level"] == 10
        normal = reset_and_wait(3, seed=104)
        assert normal["level"] == 3
        assert int(normal["enemies_alive"]) > 1
    finally:
        fleet.close()


@pytest.mark.integration
def test_fleet_async_collection() -> None:
    godot = _godot_bin()
    if godot is None:
        pytest.skip("godot binary unavailable")
    fleet = Fleet(
        2, mode="level", character="warrior", godot_bin=godot,
        timeout=30.0, request_timeout=60.0, install_signals=False,
    )
    try:
        layout = fleet.layout
        builder = FeatureBuilder(layout)
        rng = np.random.default_rng(0)
        mem_moves = np.zeros((2, 4), dtype=np.int64)
        mem_attacks = np.zeros((2, 4), dtype=np.float32)
        steps = 0
        for i in range(2):
            fleet.reset(i, seed=5000 + i, level=1, character="warrior", max_ticks=6000)

        def send_action(env: int, obs: np.ndarray) -> None:
            raw = builder.build(obs[None, :], mem_moves[env : env + 1], mem_attacks[env : env + 1])
            assert raw.shape == (1, FEATURE_LEN)
            mask = action_mask(obs[None, :], layout)[0]
            allowed = np.flatnonzero(mask[:9])
            move = int(rng.choice(allowed))
            attack = int(rng.choice(np.flatnonzero(mask[9:11])))
            mem_moves[env, :-1] = mem_moves[env, 1:]
            mem_moves[env, -1] = move
            mem_attacks[env, :-1] = mem_attacks[env, 1:]
            mem_attacks[env, -1] = attack
            fleet.step(env, move, attack)

        deadline = 60.0
        start = __import__("time").monotonic()
        while steps < 250 and __import__("time").monotonic() - start < deadline:
            events = fleet.poll(timeout=0.1)
            for ev in events:
                if ev.kind == "error":
                    assert ev.error
                    continue
                if ev.kind == "ready" and fleet.is_idle(ev.env):
                    fleet.reset(ev.env, seed=6000 + ev.env, level=1, max_ticks=6000)
                    continue
                if ev.kind == "reset":
                    send_action(ev.env, ev.obs)
                    continue
                if ev.kind == "step":
                    steps += 1
                    if ev.terminated or ev.truncated:
                        fleet.reset(ev.env, seed=7000 + steps + ev.env, level=1, max_ticks=6000)
                    else:
                        send_action(ev.env, ev.obs)
        assert steps >= 250
    finally:
        fleet.close()


@pytest.mark.integration
def test_untrained_policy_explores_level_one() -> None:
    godot = _godot_bin()
    if godot is None:
        pytest.skip("godot binary unavailable")
    torch.manual_seed(0)
    policy = Policy(FEATURE_LEN).eval()
    obs_norm = RunningNorm(FEATURE_LEN)
    fleet = Fleet(
        1, mode="level", character="warrior", godot_bin=godot,
        timeout=30.0, request_timeout=60.0, install_signals=False,
    )
    try:
        layout = fleet.layout
        builder = FeatureBuilder(layout)
        mem_moves = np.zeros((1, 4), dtype=np.int64)
        mem_attacks = np.zeros((1, 4), dtype=np.float32)
        rng = np.random.default_rng(0)
        cells: set[tuple[int, int]] = set()

        def remember(info: dict) -> None:
            cell = info.get("player_cell")
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                cells.add((int(round(float(cell[0]))), int(round(float(cell[1])))))

        def send_action(obs: np.ndarray, info: dict) -> None:
            remember(info)
            raw = builder.build(obs[None, :], mem_moves, mem_attacks)
            norm = obs_norm.normalize(raw)
            mask = action_mask(obs[None, :], layout)
            with torch.no_grad():
                move_logits, attack_logits, _ = policy(
                    torch.from_numpy(norm), torch.from_numpy(mask))
                logits = torch.cat((move_logits, attack_logits), dim=1).cpu().numpy()
            u = rng.random((1, 2))
            move, _ = sample_logits(logits[:, :9], u[:, 0])
            attack, _ = sample_logits(logits[:, 9:], u[:, 1])
            mem_moves[0, :-1] = mem_moves[0, 1:]
            mem_moves[0, -1] = move[0]
            mem_attacks[0, :-1] = mem_attacks[0, 1:]
            mem_attacks[0, -1] = attack[0]
            fleet.step(0, int(move[0]), int(attack[0]))

        steps = 0
        fleet.reset(0, seed=5000, level=1, character="warrior", max_ticks=12000)
        deadline = 60.0
        start = __import__("time").monotonic()
        while steps < 300 and __import__("time").monotonic() - start < deadline:
            for ev in fleet.poll(timeout=0.1):
                if ev.kind == "error":
                    assert ev.error
                    continue
                if ev.kind == "ready" and fleet.is_idle(0):
                    fleet.reset(0, seed=5000, level=1, max_ticks=12000)
                    continue
                if ev.kind == "reset":
                    send_action(ev.obs, ev.info)
                    continue
                if ev.kind == "step":
                    steps += 1
                    remember(ev.info)
                    if ev.terminated or ev.truncated:
                        fleet.reset(0, seed=5000, level=1, max_ticks=12000)
                    else:
                        send_action(ev.obs, ev.info)
        assert steps >= 300
        assert len(cells) >= 5
    finally:
        fleet.close()


def test_policy_cpu_cuda_matches_if_available() -> None:
    if not torch.cuda.is_available():
        pytest.skip("cuda unavailable")
    torch.manual_seed(0)
    cpu = Policy(FEATURE_LEN).eval()
    gpu = Policy(FEATURE_LEN).to("cuda").eval()
    gpu.load_state_dict(cpu.state_dict())
    x = torch.randn(8, FEATURE_LEN)
    mask = torch.ones(8, 11, dtype=torch.bool)
    mask[:, [1, 3, 5, 7]] = False
    mask[:, 10] = False
    with torch.no_grad():
        cpu_out = cpu(x, mask)
        gpu_out = gpu(x.cuda(), mask.cuda())
    for left, right in zip(cpu_out, gpu_out, strict=False):
        assert torch.allclose(left, right.cpu(), atol=1e-3)
