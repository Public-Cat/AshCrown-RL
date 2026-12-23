# Released agent weights

`warrior_40M.pt` (Git LFS): the PPO agent from run `warrior9` after
40,016,090 steps, warrior class, trained with `ashcrown_rl.player.ppo`.

Results on unseen seeds 6000–6023 (24 maps per level):

| Floors | Cleared |
|---|---|
| 1, 2, 4, 7, 8 | 115/120 |
| 3 (elite) | 15/24 |
| 5 (arena) | 1/24 |
| 6 (elite) | 7/24 |
| 9 (elite), 10 (demonlord) | 0/24 |

In 24 full runs none finished; the best reached level 9.

Watch it play (needs `git lfs pull` and the `train` extra):

```bash
uv run python -m ashcrown_rl.player.watch --mode run --seed 6017 \
  --movie /abs/path/run.avi
```

`--movie` needs an absolute path.
