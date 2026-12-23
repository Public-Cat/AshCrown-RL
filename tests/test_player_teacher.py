"""Unit tests for the scripted teacher and teacher-guided PPO kickstarting."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ashcrown_rl.player.features import COMPASS_FIELDS, FEATURE_LEN
from ashcrown_rl.player.ppo import (
    Curriculum,
    Policy,
    TeachSchedule,
    Trainer,
    Transition,
    build_parser,
    load_checkpoint,
    restore_checkpoint,
)
from ashcrown_rl.player.teacher import ENEMY_PARAMS, Teacher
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


def screen_to_rel_cells(px: float, py: float) -> tuple[float, float]:
    sx = px / 128.0
    sy = py / 128.0
    return sx * 0.5 + sy, sy - sx * 0.5


def base_obs(layout: Layout, *, facing: tuple[float, float] = (1.0, 0.0),
             player_state: str = "idle") -> np.ndarray:
    obs = np.zeros(layout.obs_len, dtype=np.float32)
    for name in ("idle", "walk", "attack", "dead"):
        obs[layout.offset("player", f"state_{name}")] = 1.0 if name == player_state else 0.0
    obs[layout.offset("player", "facing_cos")] = facing[0]
    obs[layout.offset("player", "facing_sin")] = facing[1]
    for move in range(1, 9):
        obs[layout.offset("compass", f"move_clear_{move}")] = 1.0
    obs[layout.offset("compass", "goal_dir_x")] = 1.0
    obs[layout.offset("compass", "goal_dir_y")] = 0.0
    return obs


def put_enemy(obs: np.ndarray, layout: Layout, slot: int, *, px: float, py: float,
              kind: str = "elite_skeleton", state: str = "chase",
              facing: tuple[float, float] = (-1.0, 0.0), windup_s: float = 0.0,
              progress: float = 0.0, cooldown_s: float = 0.0,
              reach_px: float = 74.0, asleep: bool = False) -> None:
    eb = layout.block("enemies")
    width = eb.shape[1]
    base = eb.offset + slot * width
    index = {name: i for i, name in enumerate(eb.fields)}
    obs[base + index["present"]] = 1.0
    obs[base + index[f"type_{kind}"]] = 1.0
    gx, gy = screen_to_rel_cells(px, py)
    scale = layout.rel_cell_scale
    obs[base + index["rel_x"]] = gx / scale
    obs[base + index["rel_y"]] = gy / scale
    obs[base + index["distance"]] = np.hypot(gx, gy) / scale
    for name in ("idle", "chase", "windup", "attack", "recover", "stagger", "dead"):
        obs[base + index[f"state_{name}"]] = 1.0 if state == name else 0.0
    obs[base + index["state_progress"]] = progress
    obs[base + index["windup_remaining"]] = windup_s / 3.0
    obs[base + index["attack_cooldown"]] = cooldown_s / 5.0
    obs[base + index["attack_reach"]] = reach_px / 200.0
    obs[base + index["facing_cos"]] = facing[0]
    obs[base + index["facing_sin"]] = facing[1]
    obs[base + index["is_elite"]] = 1.0 if kind.startswith("elite_") else 0.0
    obs[base + index["is_boss"]] = 1.0 if kind == "demonlord" else 0.0
    obs[base + index["asleep"]] = 1.0 if asleep else 0.0
    obs[base + index["move_speed"]] = (80.0 if kind == "elite_skeleton" else 90.0) / 500.0


def test_teacher_table_has_required_constants() -> None:
    p = ENEMY_PARAMS["elite_skeleton"]
    assert p.windup == pytest.approx(0.5)
    assert p.bait_distance == pytest.approx(58.0)
    assert p.punish_distance == pytest.approx(34.0)
    assert p.reach > 0 and p.half_width > 0


def test_teacher_retreats_when_elite_winds_up_with_player_in_box() -> None:
    layout = player_layout()
    teacher = Teacher(layout)
    obs = base_obs(layout)
    # Elite 60 px right of the player, facing left toward the player (in box),
    # about to strike (ttl = 0.3 s).
    put_enemy(obs, layout, 0, px=60.0, py=0.0, state="windup", facing=(-1.0, 0.0),
              windup_s=0.1)
    move, attack, valid = teacher.label(obs)
    assert valid is True
    assert attack == 0
    assert move == 5  # screen -X, directly away from the elite


def test_teacher_attacks_recovering_elite_next_to_player() -> None:
    layout = player_layout()
    teacher = Teacher(layout)
    obs = base_obs(layout)
    put_enemy(obs, layout, 0, px=40.0, py=0.0, state="recover", progress=0.1,
              facing=(1.0, 0.0))
    move, attack, valid = teacher.label(obs)
    assert valid is True
    assert attack == 1
    assert move == 1  # aimed at the elite on +X


def test_teacher_navigation_when_nothing_is_close() -> None:
    layout = player_layout()
    teacher = Teacher(layout)
    obs = base_obs(layout)
    obs[layout.offset("compass", "goal_dir_x")] = -1.0
    obs[layout.offset("compass", "goal_dir_y")] = 0.0
    move, attack, valid = teacher.label(obs)
    assert (move, attack, valid) == (5, 0, False)


def test_teacher_invalid_without_elite_crowd_or_during_swing() -> None:
    layout = player_layout()
    teacher = Teacher(layout)

    empty = base_obs(layout)
    assert teacher.label(empty)[2] is False

    asleep = base_obs(layout)
    put_enemy(asleep, layout, 0, px=40.0, py=0.0, state="recover", asleep=True)
    assert teacher.label(asleep)[2] is False

    crowd = base_obs(layout)
    put_enemy(crowd, layout, 0, px=40.0, py=0.0, state="recover")
    for slot, (px, py) in enumerate(((120.0, 0.0), (-120.0, 0.0), (0.0, 120.0)), start=1):
        put_enemy(crowd, layout, slot, px=px, py=py, kind="skeleton_normal",
                  state="chase", facing=(1.0, 0.0))
    assert teacher.label(crowd)[2] is False

    swinging = base_obs(layout, player_state="attack")
    put_enemy(swinging, layout, 0, px=40.0, py=0.0, state="recover")
    move, attack, valid = teacher.label(swinging)
    assert (move, attack, valid) == (0, 0, False)


def test_teacher_valid_false_when_move_is_masked() -> None:
    layout = player_layout()
    teacher = Teacher(layout)
    obs = base_obs(layout)
    put_enemy(obs, layout, 0, px=40.0, py=0.0, state="recover")
    for move in range(1, 9):
        obs[layout.offset("compass", f"move_clear_{move}")] = 0.0
    move, attack, valid = teacher.label(obs)
    assert attack == 1  # attack is still allowed, but the proposed move is not
    assert move == 1
    assert valid is False


def test_elite_skeleton_labels_are_byte_identical_regression() -> None:
    """Expected labels were captured from the pre-change Teacher."""
    layout = player_layout()
    teacher = Teacher(layout)

    def en(px: float, py: float, kind: str = "elite_skeleton", **kw) -> dict:
        return {"px": px, "py": py, "kind": kind, **kw}

    cases = [
        dict(goal=(1.0, 0.0), enemies=[]),
        dict(goal=(-1.0, 0.0), enemies=[]),
        dict(enemies=[en(60, 0)]),
        dict(enemies=[en(40, 0, state="recover", progress=0.1, facing=(1.0, 0.0))]),
        dict(enemies=[en(60, 0, state="windup", windup_s=0.1)]),
        dict(enemies=[en(90, 0, state="windup", windup_s=0.3)]),
        dict(enemies=[en(70, 0, state="attack")]),
        dict(enemies=[en(80, 0, state="attack", progress=0.4)]),
        dict(enemies=[en(100, 0, state="recover", progress=0.8)]),
        dict(enemies=[en(35, 0, state="stagger")]),
        dict(enemies=[en(130, 20, cooldown_s=0.2)]),
        dict(enemies=[en(40, 30)]),
        dict(enemies=[en(40, 0, state="recover", asleep=True)]),
        dict(enemies=[en(250, 0, state="recover", facing=(1.0, 0.0))]),
        dict(enemies=[en(300, 0, state="recover")]),
        dict(enemies=[
            en(45, 0, state="recover", facing=(1, 0)),
            en(100, 0, "skeleton_normal"),
            en(-100, 0, "skeleton_normal"),
        ]),
        dict(enemies=[
            en(45, 0, state="recover", facing=(1, 0)),
            en(100, 0, "skeleton_normal"),
            en(-100, 0, "skeleton_normal"),
            en(0, 100, "skeleton_normal"),
        ]),
        dict(enemies=[en(60, 0, "skeleton_normal"), en(-60, 0, "skeleton_normal")]),
        dict(enemies=[
            en(60, 0, state="chase"),
            en(95, 10, "slime_red", state="chase", facing=(1, 0)),
        ]),
        dict(enemies=[
            en(55, 15, state="recover", facing=(1, 0)),
            en(-70, 50, "demonlord", state="chase", facing=(1, 0)),
        ]),
        dict(player_state="attack", enemies=[en(40, 0, state="recover")]),
        dict(moves=set(), enemies=[en(40, 0, state="recover")]),
        dict(enemies=[en(40, 0, state="recover", facing=(1, 0), reach_px=120)]),
        dict(enemies=[en(60, 0, reach_px=55)]),
        dict(player_facing=(0.6, 0.8), enemies=[en(60, 30)]),
        dict(enemies=[
            en(45, 0, state="recover", facing=(1, 0)),
            en(-45, 0, state="windup", facing=(1, 0), windup_s=0.2),
        ]),
        dict(enemies=[
            en(45, 0, state="recover", facing=(1, 0)),
            en(95, 5, "slime_red"),
            en(-70, 40, "skeleton_swift"),
        ]),
        dict(goal=(-0.6, 0.8), enemies=[]),
        dict(enemies=[en(60, 0, state="windup", windup_s=0.45)]),
        dict(enemies=[en(150, 0, cooldown_s=0.85)]),
    ]
    expected = [
        (1, 0, False), (5, 0, False), (0, 0, True), (1, 1, True), (5, 0, True),
        (5, 0, True), (1, 0, True), (1, 0, True), (1, 0, True), (3, 0, True),
        (1, 0, True), (0, 0, True), (1, 0, False), (1, 0, True), (1, 0, False),
        (1, 1, True), (1, 1, False), (1, 0, False), (0, 0, True), (8, 0, True),
        (0, 0, False), (1, 1, False), (1, 1, True), (0, 0, True), (3, 0, True),
        (1, 0, True), (0, 0, True), (4, 0, False), (3, 0, True), (1, 0, True),
    ]
    assert len(cases) == len(expected)
    for spec, want in zip(cases, expected, strict=True):
        obs = base_obs(layout, facing=spec.get("player_facing", (1.0, 0.0)),
                       player_state=spec.get("player_state", "idle"))
        goal = spec.get("goal", (1.0, 0.0))
        obs[layout.offset("compass", "goal_dir_x")] = goal[0]
        obs[layout.offset("compass", "goal_dir_y")] = goal[1]
        if spec.get("moves") is not None:
            for move in range(1, 9):
                obs[layout.offset("compass", f"move_clear_{move}")] = (
                    1.0 if move in spec["moves"] else 0.0)
        for slot, enemy in enumerate(spec.get("enemies", [])):
            put_enemy(obs, layout, slot, **enemy)
        assert teacher.label(obs) == want, spec


def test_elite_slime_table_matches_lunge_facts() -> None:
    p = ENEMY_PARAMS["elite_slime"]
    assert p.windup == pytest.approx(0.45)
    assert p.cooldown == pytest.approx(0.65)
    assert p.post_hit_remainder == pytest.approx(0.0)
    assert p.reach == pytest.approx(117.0)
    assert p.reach_cap == pytest.approx(117.0)
    assert p.half_width == pytest.approx(36.0)
    assert p.half_width_is_absolute is True
    assert p.bait_distance == pytest.approx(52.0)
    assert p.recover == pytest.approx(0.45)
    assert p.swing_safety == pytest.approx(0.85)


def test_teacher_handles_elite_slime_and_ignores_split_label_targets() -> None:
    layout = player_layout()
    teacher = Teacher(layout, types=("elite_skeleton", "elite_slime"))
    obs = base_obs(layout)
    put_enemy(obs, layout, 0, px=40.0, py=0.0, kind="elite_slime", state="recover",
              progress=0.1, facing=(1.0, 0.0))
    move, attack, valid = teacher.label(obs)
    assert (move, attack, valid) == (1, 1, True)

    split = base_obs(layout)
    put_enemy(split, layout, 0, px=40.0, py=0.0, kind="slime_red", state="recover",
              progress=0.1, facing=(1.0, 0.0))
    move, attack, valid = teacher.label(split)
    assert valid is False  # fightable cleanup, but not a label target


def _trainer(layout: Layout, extra: list[str], *, seed: int = 0) -> Trainer:
    fleet = SimpleNamespace(num_envs=1, layout=layout, layout_hash="hash-a",
                            protocol=PROTOCOL, obs_schema=OBS_SCHEMA)
    args = build_parser().parse_args(extra + ["--device", "cpu", "--seed", str(seed),
                                              "--minibatch", "8", "--epochs", "2",
                                              "--target-kl", "0"])
    return Trainer(args, fleet)


def _transition(feat: np.ndarray, mask: np.ndarray, *, move: int = 0, attack: int = 0,
                logp: float = 0.0, teach_move: int = 0, teach_attack: int = 0,
                teach_valid: bool = False) -> Transition:
    return Transition(feat=feat, mask=mask, move=move, attack=attack, logp=logp,
                      value=0.0, reward=0.0, terminated=True, cut_before=True,
                      teach_move=teach_move, teach_attack=teach_attack,
                      teach_valid=teach_valid)


def _policy_logp(policy: Policy, feat: np.ndarray, mask: np.ndarray,
                 move: int, attack: int) -> float:
    with torch.no_grad():
        ml, al, _ = policy(torch.from_numpy(feat[None]), torch.from_numpy(mask[None]))
        lpm, lpa = torch.log_softmax(ml, -1), torch.log_softmax(al, -1)
        return float(lpm[0, move] + lpa[0, attack])


def _label_probs(policy: Policy, feat: np.ndarray, mask: np.ndarray,
                 move: int, attack: int) -> float:
    with torch.no_grad():
        ml, al, _ = policy(torch.from_numpy(feat[None]), torch.from_numpy(mask[None]))
        p = torch.softmax(ml, -1)[0, move] * torch.softmax(al, -1)[0, attack]
        return float(p)


def test_teacher_loss_ignores_invalid_samples_and_raises_label_probability() -> None:
    torch.manual_seed(0)
    layout = player_layout()
    rng = np.random.default_rng(1)
    feats = rng.normal(size=(8, FEATURE_LEN)).astype(np.float32)
    masks = np.ones((8, 11), dtype=bool)
    args = ["--teach-types", "elite_skeleton", "--teach-coef", "1.0",
            "--teach-steps", "1000000", "--lr", "0.01", "--entropy", "0.0",
            "--vf", "0.0", "--target-kl", "0"]

    # All-invalid batch: teacher term must not change the update at all.
    def run(coef: str) -> Policy:
        torch.manual_seed(7)
        trainer = _trainer(layout, [
            "--teach-types", "elite_skeleton", "--teach-coef", coef,
            "--teach-steps", "1000000", "--lr", "0.01", "--entropy", "0.0",
            "--vf", "0.0", "--target-kl", "0"])
        batch = [[_transition(feats[i], masks[i], teach_move=2, teach_attack=1,
                              teach_valid=False) for i in range(8)]]
        trainer.update(batch)
        return trainer.policy

    p_on, p_off = run("1.0"), run("0.0")
    for a, b in zip(p_on.state_dict().values(), p_off.state_dict().values(), strict=True):
        assert torch.allclose(a, b)

    # Valid samples: the label's probability increases over a few updates.
    # Identical feats keep the PPO advantage (and policy loss) exactly zero.
    torch.manual_seed(0)
    trainer = _trainer(layout, args)
    feat = feats[0]
    mask = masks[0]
    initial = _label_probs(trainer.policy, feat, mask, 2, 1)
    batch = [[_transition(feat, mask, teach_move=2, teach_attack=1,
                          teach_valid=True) for _ in range(8)]]
    # Set old action/logp to the label under the initial policy.
    for t in batch[0]:
        t.move, t.attack = 2, 1
        t.logp = _policy_logp(trainer.policy, t.feat, t.mask, 2, 1)
    stats: dict[str, float] = {}
    teach_losses = []
    for _ in range(5):
        stats = trainer.update(batch)
        teach_losses.append(stats["teach_loss"])
    final = _label_probs(trainer.policy, feat, mask, 2, 1)
    assert final > initial + 0.05
    assert stats["teach_frac"] == pytest.approx(1.0)
    assert stats["teach_agree"] == pytest.approx(1.0)
    assert stats["teach_coef"] == pytest.approx(1.0)
    assert teach_losses[0] > 0.0


def test_kl_for_early_stop_excludes_teach_valid_samples() -> None:
    layout = player_layout()
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    feats = rng.normal(size=(8, FEATURE_LEN)).astype(np.float32)
    masks = np.ones((8, 11), dtype=bool)

    def make_batch(policy: Policy) -> list[list[Transition]]:
        batch = []
        for i in range(8):
            move, attack = (2, 1) if i < 4 else (0, 0)
            logp = _policy_logp(policy, feats[i], masks[i], move, attack)
            valid = i < 4
            if valid:
                logp -= 5.0  # stale valid-sample logp => huge ratio if included
            batch.append([_transition(
                feats[i], masks[i], move=move, attack=attack, logp=logp,
                teach_move=2, teach_attack=1, teach_valid=valid)])
        return batch

    def run(coef: str) -> dict[str, float]:
        torch.manual_seed(3)
        trainer = _trainer(layout, [
            "--teach-types", "elite_skeleton", "--teach-coef", coef,
            "--teach-steps", "1000000", "--lr", "0.001", "--epochs", "1",
            "--minibatch", "8", "--target-kl", "0.0001"])
        torch.manual_seed(11)
        return trainer.update(make_batch(trainer.policy))

    excluded = run("1.0")
    included = run("0.0")
    assert included["kl"] > 0.0001  # unmasked KL triggers the threshold
    assert excluded["kl"] < 1e-4     # valid samples are excluded from KL


def test_teach_coef_decay_and_checkpoint_persistence(tmp_path: Path) -> None:
    sched = TeachSchedule()
    assert sched.coef(0, 0.5, 100) == 0.0  # not started yet
    sched.start_step = 1000
    assert sched.coef(1000, 0.5, 1000) == pytest.approx(0.5)
    assert sched.coef(1500, 0.5, 1000) == pytest.approx(0.25)
    assert sched.coef(2000, 0.5, 1000) == 0.0
    assert sched.coef(9000, 0.5, 1000) == 0.0

    layout = player_layout()
    trainer = _trainer(layout, ["--teach-types", "elite_skeleton", "--teach-coef", "0.5",
                                "--teach-steps", "1000"])
    feats = np.zeros((4, FEATURE_LEN), dtype=np.float32)
    masks = np.ones((4, 11), dtype=bool)
    batch = [[_transition(feats[i], masks[i], teach_valid=True) for i in range(4)]]
    trainer.total_steps = 200
    assert trainer.update(batch)["teach_coef"] == pytest.approx(0.5)
    assert trainer.teach_start_step == 200
    trainer.total_steps = 700
    assert trainer.update(batch)["teach_coef"] == pytest.approx(0.25)
    trainer.total_steps = 1200
    assert trainer.update(batch)["teach_coef"] == pytest.approx(0.0)
    assert trainer.teach_start_step == 200

    ckpt = tmp_path / "ckpt.pt"
    trainer.save(ckpt, 1200)
    raw = load_checkpoint(ckpt, expected_layout_hash="hash-a")
    assert raw["teach_start_step"] == 200
    restored = _trainer(layout, ["--teach-types", "elite_skeleton", "--teach-coef", "0.5",
                                 "--teach-steps", "1000"])
    restore_checkpoint(raw, policy=restored.policy, teach=restored.teach)
    assert restored.teach_start_step == 200

    # Old checkpoint without teach_start_step / drill_by_level loads fine.
    raw.pop("teach_start_step")
    raw["curriculum"].pop("drill_by_level", None)
    old_cur = Curriculum()
    restore_checkpoint(raw, policy=restored.policy, curriculum=old_cur,
                       teach=restored.teach)
    assert restored.teach_start_step is None
    assert old_cur.drill_clear_rate(3) == 0.0


def test_unlock_all_survives_checkpoint_load() -> None:
    cur = Curriculum(unlock_all=True)
    cur.load_state_dict({"unlocked": 2, "recent": {}, "ema": {}, "episodes": {}})
    assert cur.unlocked == 10
    normal = Curriculum()
    normal.load_state_dict({"unlocked": 7, "recent": {}, "ema": {}, "episodes": {}})
    assert normal.unlocked == 7


def test_drill_stats_per_level_window_and_persistence() -> None:
    cur = Curriculum()
    for i in range(30):
        cur.record_episode(3, "level_clear" if i < 12 else "death",
                           enemy_limit=1, enemy_select="elite")
    for i in range(30):
        cur.record_episode(6, "level_clear" if i < 24 else "death",
                           enemy_limit=2, enemy_select="elite")
    assert cur.drill_clear_rate(3) == pytest.approx(12 / 30)
    assert cur.drill_clear_rate(6) == pytest.approx(24 / 30)
    assert cur.drill_clear_rate(9) == 0.0
    assert cur.drill_clear_rate() == pytest.approx(24 / 30)
    restored = Curriculum()
    restored.load_state_dict(cur.state_dict())
    assert restored.drill_clear_rate(3) == pytest.approx(12 / 30)
    assert restored.drill_clear_rate(6) == pytest.approx(24 / 30)
    assert restored.drill_clear_rate(9) == 0.0
