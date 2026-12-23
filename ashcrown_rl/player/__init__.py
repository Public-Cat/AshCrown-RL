"""Compact PPO player and async evaluation fleet for AshCrown (toy bot)."""

from .features import FEATURE_LEN, FEATURE_VERSION, FeatureBuilder, action_mask
from .fleet import Fleet, FleetEvent
from .reward import RewardConfig, RewardState, compute_reward, init_reward_state
from .teacher import ENEMY_PARAMS, EnemyParams, Teacher

__all__ = [
    "FEATURE_LEN",
    "FEATURE_VERSION",
    "ENEMY_PARAMS",
    "EnemyParams",
    "FeatureBuilder",
    "Fleet",
    "FleetEvent",
    "RewardConfig",
    "RewardState",
    "Teacher",
    "action_mask",
    "compute_reward",
    "init_reward_state",
]
