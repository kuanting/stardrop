"""Star Drop: rules, batched with numba.

Board: ROWS x COLS cells, row 0 at the bottom. A cell holds the exponent k of
the tile 2**k (0 = empty). Each turn the player drops the current tile into a
column. The tile lands on the column's stack and merges with every equal
orthogonal neighbour: k equal neighbours turn it into exponent v + k. After
each merge gravity is applied and moved tiles may merge again (chains).

Twist: the STAR tile. Dropped on a column it raises the column's top tile by
one exponent (then that tile may chain). On an empty column it is wasted.

A drop into a full column is legal only when the top tile equals the current
tile (they merge) or the current tile is a STAR. The game ends when the
current tile has no legal column or after MAX_DROPS drops.

Score: every merge adds the exponent of the tile it creates.

Every function also runs as plain Python (no numba): the grader uses that.
"""
import hashlib

import numpy as np

try:
    from numba import njit
except ImportError:  # the grader runs without numba
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

ROWS = 7
COLS = 5
N_ACTIONS = COLS
STAR = 31            # code of the star tile (never stored on the board)
MAX_EXP = 30
MAX_DROPS = 2000
STAR_ONE_IN = 20     # probability of a star = 1 / STAR_ONE_IN
N_LEVELS = 16        # exponents 1..16 one-hot in the observation (clipped)
OBS_DIM = ROWS * COLS * N_LEVELS + 2 * (N_LEVELS + 1)

M32 = 0xFFFFFFFF


@njit(cache=True)
def rng_next(s):
    """xorshift32 step: same numbers in numba and in plain Python."""
    s ^= (s << 13) & M32
    s ^= s >> 17
    s ^= (s << 5) & M32
    return s & M32


def seed_state(seed):
    """Non-zero 32-bit RNG state from any integer seed (plain Python)."""
    d = hashlib.sha256(f"rng:{int(seed)}".encode()).digest()
    x = int.from_bytes(d[:4], "big")
    return x if x else 0x1234567


@njit(cache=True)
def max_exp(board):
    m = 0
    for r in range(ROWS):
        for c in range(COLS):
            if board[r, c] > m:
                m = board[r, c]
    return m


@njit(cache=True)
def draw_tile(board, rng, g):
    """Next tile from the game's RNG. Range grows with the largest tile."""
    s = rng_next(rng[g])
    rng[g] = s
    if s % STAR_ONE_IN == 0:
        return STAR
    hi = max_exp(board[g]) - 3
    if hi < 3:
        hi = 3
    if hi > 8:
        hi = 8
    s = rng_next(s)
    rng[g] = s
    return 1 + (s >> 3) % hi


@njit(cache=True)
def height(board, c):
    h = 0
    while h < ROWS and board[h, c] != 0:
        h += 1
    return h


@njit(cache=True)
def is_legal(board, cur, c):
    h = height(board, c)
    if cur == STAR:
        return True
    if h < ROWS:
        return True
    return board[ROWS - 1, c] == cur


@njit(cache=True)
def _gravity(board, active):
    """Compact every column downward; moved tiles become active."""
    for c in range(COLS):
        w = 0
        for r in range(ROWS):
            v = board[r, c]
            if v != 0:
                if w != r:
                    board[w, c] = v
                    board[r, c] = 0
                    active[w, c] = True
                    active[r, c] = False
                w += 1


@njit(cache=True)
def _resolve(board, active):
    """Merge chains starting from the active cells. Returns points."""
    pts = 0
    while True:
        found = False
        for r in range(ROWS):
            for c in range(COLS):
                if not active[r, c]:
                    continue
                v = board[r, c]
                if v == 0:
                    active[r, c] = False
                    continue
                k = 0
                if r > 0 and board[r - 1, c] == v:
                    board[r - 1, c] = 0
                    active[r - 1, c] = False
                    k += 1
                if r < ROWS - 1 and board[r + 1, c] == v:
                    board[r + 1, c] = 0
                    active[r + 1, c] = False
                    k += 1
                if c > 0 and board[r, c - 1] == v:
                    board[r, c - 1] = 0
                    active[r, c - 1] = False
                    k += 1
                if c < COLS - 1 and board[r, c + 1] == v:
                    board[r, c + 1] = 0
                    active[r, c + 1] = False
                    k += 1
                if k == 0:
                    active[r, c] = False
                    continue
                nv = v + k
                if nv > MAX_EXP:
                    nv = MAX_EXP
                board[r, c] = nv
                pts += nv
                found = True
                break
            if found:
                break
        if not found:
            return pts
        _gravity(board, active)


@njit(cache=True)
def drop(board, cur, c, active):
    """Drop tile `cur` into column c of one board (must be legal). Points."""
    for r in range(ROWS):
        for cc in range(COLS):
            active[r, cc] = False
    h = height(board, c)
    if cur == STAR:
        if h == 0:
            return 0
        v = board[h - 1, c] + 1
        if v > MAX_EXP:
            v = MAX_EXP
        board[h - 1, c] = v
        active[h - 1, c] = True
        return v + _resolve(board, active)
    if h < ROWS:
        board[h, c] = cur
        active[h, c] = True
        return _resolve(board, active)
    # full column, top tile equals cur: they merge
    v = cur + 1
    board[ROWS - 1, c] = v
    active[ROWS - 1, c] = True
    return v + _resolve(board, active)


@njit(cache=True)
def any_legal(board, cur):
    for c in range(COLS):
        if is_legal(board, cur, c):
            return True
    return False


# ----------------------------------------------------------------- batch state

class Batch:
    """N games stepped together. Arrays are public for agents and tests."""

    def __init__(self, n):
        self.n = n
        self.board = np.zeros((n, ROWS, COLS), np.int64)
        self.cur = np.zeros(n, np.int64)
        self.nxt = np.zeros(n, np.int64)
        self.rng = np.zeros(n, np.int64)
        self.drops = np.zeros(n, np.int64)
        self.score = np.zeros(n, np.int64)
        self.done = np.ones(n, np.bool_)
        self.active = np.zeros((ROWS, COLS), np.bool_)

    def reset(self, i, seed):
        _reset(self.board, self.cur, self.nxt, self.rng, self.drops,
               self.score, self.done, i, seed_state(seed))

    def step(self, actions):
        """Apply one action per game. Returns (rewards, dones). Finished
        games are left alone (reward 0, done stays True)."""
        rew = np.zeros(self.n, np.int64)
        _step(self.board, self.cur, self.nxt, self.rng, self.drops,
              self.score, self.done, np.asarray(actions, np.int64), rew,
              self.active)
        return rew, self.done.copy()

    def masks(self):
        m = np.zeros((self.n, N_ACTIONS), np.bool_)
        _masks(self.board, self.cur, m)
        return m

    def obs(self):
        o = np.zeros((self.n, OBS_DIM), np.float32)
        _obs(self.board, self.cur, self.nxt, o)
        return o


@njit(cache=True)
def _reset(board, cur, nxt, rng, drops, score, done, g, state):
    board[g, :, :] = 0
    rng[g] = state
    drops[g] = 0
    score[g] = 0
    done[g] = False
    cur[g] = draw_tile(board, rng, g)
    while cur[g] == STAR:               # never start with a star
        cur[g] = draw_tile(board, rng, g)
    nxt[g] = draw_tile(board, rng, g)


@njit(cache=True)
def _step(board, cur, nxt, rng, drops, score, done, actions, rew, active):
    for g in range(board.shape[0]):
        if done[g]:
            continue
        c = actions[g]
        if c < 0 or c >= COLS or not is_legal(board[g], cur[g], c):
            done[g] = True              # illegal move ends the game
            continue
        p = drop(board[g], cur[g], c, active)
        score[g] += p
        rew[g] = p
        drops[g] += 1
        cur[g] = nxt[g]
        nxt[g] = draw_tile(board, rng, g)
        if drops[g] >= MAX_DROPS or not any_legal(board[g], cur[g]):
            done[g] = True


@njit(cache=True)
def _masks(board, cur, m):
    for g in range(board.shape[0]):
        for c in range(COLS):
            m[g, c] = is_legal(board[g], cur[g], c)


@njit(cache=True)
def _onehot_tile(o, g, base, v):
    if v == STAR:
        o[g, base + N_LEVELS] = 1.0
    elif v > 0:
        k = v if v <= N_LEVELS else N_LEVELS
        o[g, base + k - 1] = 1.0


@njit(cache=True)
def _obs(board, cur, nxt, o):
    for g in range(board.shape[0]):
        for r in range(ROWS):
            for c in range(COLS):
                v = board[g, r, c]
                if v > 0:
                    k = v if v <= N_LEVELS else N_LEVELS
                    o[g, (r * COLS + c) * N_LEVELS + k - 1] = 1.0
        base = ROWS * COLS * N_LEVELS
        _onehot_tile(o, g, base, cur[g])
        _onehot_tile(o, g, base + N_LEVELS + 1, nxt[g])


def render(board, cur=None, nxt=None):
    """Text picture of one board (top row first)."""
    lines = []
    for r in range(ROWS - 1, -1, -1):
        lines.append(" ".join(f"{2 ** int(v):>5}" if v else "    ." for v in board[r]))
    if cur is not None:
        t = lambda v: "STAR" if v == STAR else str(2 ** int(v))
        lines.append(f"current {t(cur)}   next {t(nxt)}")
    return "\n".join(lines)
