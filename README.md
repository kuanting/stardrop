# Star Drop

A falling-number game for reinforcement learning, written for the final exam
of our RL course: drop power-of-two tiles into 5 columns, merge equal
neighbours, chain merges, use the stars.

**Exam notebook on Colab:** [open it](https://colab.research.google.com/github/kuanting/stardrop/blob/v1.0.0/notebooks/stardrop_colab.ipynb)
(Runtime → Change runtime type → T4 GPU). The Kaggle version is in
`notebooks/`.

## Install

```
pip install "sb3-contrib>=2.3" "git+https://github.com/kuanting/stardrop@v1.0.0"
```

```python
from stardrop import engine as E                       # the game, many boards at once
from stardrop.env import StarDropEnv, StarDropVecEnv   # Gymnasium env, fast SB3 VecEnv
from stardrop.replay import evaluate, make_submission
```

`StarDropVecEnv(n_envs)` steps all games in compiled code (numba); train with
it, e.g. with `sb3_contrib.MaskablePPO` (the environments give action masks).

## Do not change `stardrop/engine.py`

The grader replays your submission with this exact version (tag
`v1.0.0`). Change observations or rewards in your own code, or in a
subclass of the environment.
