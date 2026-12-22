"""Pictures and GIFs of Star Drop games.

    from stardrop.render import draw, save_game_gif
    draw(board, cur, nxt).show()
    save_game_gif(model, seed, "game.gif")
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import engine as E

BG = (18, 22, 44)
WELL = (30, 36, 68)
EMPTY = (40, 48, 86)
INK = (236, 238, 250)
MUTED = (150, 156, 190)
ARROW = (255, 210, 70)
STAR_FILL = (255, 210, 70)
STAR_INK = (90, 50, 0)
# exponent 1 (2) .. 17+ : teal -> blue -> violet -> magenta -> coral -> gold
TILE = [(64, 190, 176), (54, 160, 200), (60, 126, 220), (86, 98, 226),
        (120, 84, 224), (152, 72, 212), (182, 66, 190), (208, 64, 160),
        (228, 70, 128), (240, 88, 96), (246, 116, 74), (248, 148, 60),
        (246, 180, 54), (236, 206, 70), (214, 226, 96), (180, 236, 140),
        (255, 255, 255)]

_FONTS = {}


def _font(size):
    if size not in _FONTS:
        for name in ("DejaVuSans-Bold.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
            try:
                _FONTS[size] = ImageFont.truetype(name, size)
                break
            except OSError:
                pass
        else:
            try:
                _FONTS[size] = ImageFont.load_default(size)
            except TypeError:
                _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def label(k):
    v = 2 ** int(k)
    if v >= 2 ** 20:
        return f"{v >> 20}M"
    if v >= 10 ** 4:
        return f"{v >> 10}K"
    return str(v)


def _center(d, box, text, f, fill):
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    d.text(((box[0] + box[2] - (r - l)) / 2 - l,
            (box[1] + box[3] - (b - t)) / 2 - t), text, font=f, fill=fill)


def _tile(d, box, k, size):
    if k == E.STAR:
        d.rounded_rectangle(box, 9, fill=STAR_FILL)
        _center(d, box, "STAR", _font(size // 2), STAR_INK)
        return
    if k == 0:
        d.rounded_rectangle(box, 9, fill=EMPTY)
        return
    d.rounded_rectangle(box, 9, fill=TILE[min(int(k), len(TILE)) - 1])
    text = label(k)
    f = _font(size if len(text) <= 3 else int(size * 0.8))
    _center(d, box, text, f, (20, 20, 40) if k >= 13 else INK)


def draw(board, cur=None, nxt=None, score=None, drops=None, column=None,
         cell=64):
    """Image of one board (row 0 at the bottom). `column` draws an arrow."""
    W = E.COLS * cell + 24
    top = 128
    H = top + E.ROWS * cell + 18
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    if score is not None:
        d.text((12, 10), f"{score:,}", font=_font(30), fill=INK)
        d.text((12, 48), "score", font=_font(14), fill=MUTED)
    if drops is not None:
        d.text((12, 70), f"drop {drops}", font=_font(14), fill=MUTED)
    if cur is not None:
        d.text((W - 154, 8), "now", font=_font(14), fill=MUTED)
        _tile(d, (W - 154, 28, W - 94, 88), cur, 18)
    if nxt is not None:
        d.text((W - 78, 8), "next", font=_font(14), fill=MUTED)
        _tile(d, (W - 78, 28, W - 18, 88), nxt, 18)
    if column is not None:
        x = 12 + column * cell + cell // 2
        d.polygon([(x - 12, top - 26), (x + 12, top - 26), (x, top - 10)], fill=ARROW)
    d.rounded_rectangle((6, top - 6, W - 6, H - 6), 12, fill=WELL)
    for r in range(E.ROWS):
        for c in range(E.COLS):
            x = 12 + c * cell
            y = top + (E.ROWS - 1 - r) * cell
            _tile(d, (x + 3, y + 3, x + cell - 3, y + cell - 3), board[r, c], 22)
    return im


def record_game(model, seed):
    """Frames of one game played by an SB3 model (most likely action)."""
    b = E.Batch(1)
    b.reset(0, int(seed))
    frames = []
    while not b.done[0]:
        a, _ = model.predict(b.obs(), action_masks=b.masks(), deterministic=True)
        a = int(np.asarray(a)[0])
        frames.append(draw(b.board[0], b.cur[0], b.nxt[0], int(b.score[0]),
                           int(b.drops[0]), a))
        b.step(np.array([a]))
    frames.append(draw(b.board[0], b.cur[0], b.nxt[0], int(b.score[0]),
                       int(b.drops[0])))
    return frames, int(b.score[0])


def save_gif(frames, path, max_frames=600, ms=80, hold_ms=3000):
    """Write frames as a GIF, keeping at most max_frames (evenly spaced)."""
    step = max(1, int(np.ceil((len(frames) - 1) / max_frames)))
    keep = frames[:-1:step] + [frames[-1]]
    keep = [f.convert("P", palette=Image.ADAPTIVE, colors=96) for f in keep]
    keep[0].save(path, save_all=True, append_images=keep[1:], loop=0,
                 duration=[ms] * (len(keep) - 1) + [hold_ms], optimize=True)
    return path


def save_game_gif(model, seed, path, **kw):
    frames, score = record_game(model, seed)
    save_gif(frames, path, **kw)
    return score
