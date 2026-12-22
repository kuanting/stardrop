"""Star Drop as Gymnasium / Stable-Baselines3 environments.

StarDropEnv      one game, a plain gymnasium.Env (check_env, make_vec_env)
StarDropVecEnv   N games stepped together by the fast engine: use this to
                 train. It is an SB3 VecEnv and supports MaskablePPO
                 (action masks).

Observation (float32 vector of OBS_DIM = 594):
    for each of the 35 cells (row 0 = bottom, left to right): 16 numbers,
    a one-hot of the tile's exponent 1..16 (2 .. 65536; bigger tiles count
    as 16), all zero for an empty cell; then the current tile and the next
    tile, each a one-hot of 17 (exponent 1..16, or the star).
Action: the column, 0..4. Illegal columns are masked out.
Reward: the points of the drop (sum of the exponents of the tiles it
    creates), times reward_scale.
"""
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import engine as E

TRAIN_SEED_LOW = 2 ** 50     # training games never use test seeds (< 2**48)


class StarDropEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, reward_scale=0.1):
        super().__init__()
        self.b = E.Batch(1)
        self.reward_scale = reward_scale
        self.observation_space = spaces.Box(0.0, 1.0, (E.OBS_DIM,), np.float32)
        self.action_space = spaces.Discrete(E.N_ACTIONS)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        game = int(self.np_random.integers(TRAIN_SEED_LOW, 2 * TRAIN_SEED_LOW))
        self.b.reset(0, game)
        return self.b.obs()[0], {"score": 0}

    def step(self, action):
        rew, done = self.b.step(np.array([int(action)]))
        info = {"score": int(self.b.score[0]), "drops": int(self.b.drops[0])}
        return (self.b.obs()[0], float(rew[0]) * self.reward_scale,
                bool(done[0]), False, info)

    def action_masks(self):
        return self.b.masks()[0]

    def render(self):
        return E.render(self.b.board[0], self.b.cur[0], self.b.nxt[0])


try:
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv
except ImportError:          # SB3 not installed: only StarDropEnv is available
    VecEnv = object


class StarDropVecEnv(VecEnv):
    """n_envs games in one engine Batch. A finished game restarts at once
    with a new random game; its final observation is in
    info["terminal_observation"] and its score in info["episode"]["r"]."""

    def __init__(self, n_envs=64, seed=0, reward_scale=0.1):
        self.batch = E.Batch(n_envs)
        self.reward_scale = reward_scale
        self.rng = np.random.default_rng(seed)
        super().__init__(n_envs,
                         spaces.Box(0.0, 1.0, (E.OBS_DIM,), np.float32),
                         spaces.Discrete(E.N_ACTIONS))
        self.ep_score = np.zeros(n_envs)
        self.ep_len = np.zeros(n_envs, np.int64)
        self.t0 = time.time()
        self._actions = None

    def _new_game(self, i):
        self.batch.reset(i, int(self.rng.integers(TRAIN_SEED_LOW, 2 * TRAIN_SEED_LOW)))
        self.ep_score[i] = 0
        self.ep_len[i] = 0

    def reset(self):
        for i in range(self.num_envs):
            self._new_game(i)
        return self.batch.obs()

    def step_async(self, actions):
        self._actions = np.asarray(actions, np.int64)

    def step_wait(self):
        b = self.batch
        rew, done = b.step(self._actions)
        self.ep_score += rew
        self.ep_len += 1
        obs = b.obs()
        infos = [{} for _ in range(self.num_envs)]
        for i in np.flatnonzero(done):
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = False
            infos[i]["episode"] = {"r": float(self.ep_score[i]),
                                   "l": int(self.ep_len[i]),
                                   "t": time.time() - self.t0}
            self._new_game(i)
        if done.any():
            obs = b.obs()
        return obs, rew.astype(np.float32) * self.reward_scale, done, infos

    def action_masks(self):
        return self.batch.masks()

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks":
            m = self.batch.masks()
            idx = range(self.num_envs) if indices is None else indices
            return [m[i] for i in idx]
        raise NotImplementedError(method_name)

    def get_attr(self, attr_name, indices=None):
        n = self.num_envs if indices is None else len(list(indices))
        return [None] * n

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_is_wrapped(self, wrapper_class, indices=None):
        n = self.num_envs if indices is None else len(list(indices))
        return [False] * n

    def close(self):
        pass

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs
