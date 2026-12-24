"""Takes the brain out of the glass head.

For each frame: find the brain by colour, fill its place smoothly from the glass around it, and keep the
white glass lines (ear, reflections) that pass in front of it.
head.py clip.mp4 head.npz
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import timing as T

W, H = 1920, 1080
X0, X1, Y0, Y1 = 680, 1320, 130, 690  # the part of the picture that is worked on


def decode(path, first, last):
    """Frames first..last (inclusive) as uint8 RGB, using the same colour matrix as browsers do for HD video."""
    vf = f'select=between(n\\,{first}\\,{last}),scale=in_color_matrix=bt709:out_color_matrix=bt709,format=rgb24'
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-vf', vf, '-fps_mode', 'passthrough', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    for _ in range(last - first + 1):
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close()
    p.wait()


def spread(a, r, op):
    """Grow (np.maximum) or shrink (np.minimum) by r pixels, with a roughly round shape."""
    for i in range(r):
        b = a.copy()
        b[1:] = op(b[1:], a[:-1])
        b[:-1] = op(b[:-1], a[1:])
        if i % 2 == 0:
            a = b.copy()
        c = b.copy()
        c[:, 1:] = op(c[:, 1:], a[:, :-1])
        c[:, :-1] = op(c[:, :-1], a[:, 1:])
        a = c
    return a


def close_holes(m):
    """Everything the outside cannot reach belongs to the mask."""
    small = m[::4, ::4].astype(bool)
    out = np.zeros_like(small)
    out[0], out[-1], out[:, 0], out[:, -1] = True, True, True, True
    out &= ~small
    while True:
        grown = spread(out, 1, np.maximum) & ~small
        if (grown == out).all():
            break
        out = grown
    inner = spread((~out & ~small).astype(np.uint8), 1, np.maximum)
    return np.maximum(m, np.repeat(np.repeat(inner, 4, 0), 4, 1)[: m.shape[0], : m.shape[1]])


def blur(a, r):
    """Three box blurs, close to a gaussian."""
    for _ in range(3):
        for ax in (0, 1):
            p = np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge')
            c = np.cumsum(p, ax, dtype=np.float64)
            n = a.shape[ax]
            a = ((np.take(c, range(2 * r + 1, 2 * r + 1 + n), ax) - np.take(c, range(n), ax)) / (2 * r + 1)).astype(np.float32)
    return a


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fill(img, hole):
    """Smooth fill of the hole from its edge (solves the heat equation, coarse to fine)."""
    pyr = [(img * ~hole[..., None], (~hole).astype(np.float32))]
    while min(pyr[-1][1].shape) > 8:
        c, w = pyr[-1]
        h2, w2 = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
        pool = lambda a: (a[:h2:2, :w2:2] + a[1:h2:2, :w2:2] + a[:h2:2, 1:w2:2] + a[1:h2:2, 1:w2:2]) / 4
        pyr.append((pool(c), pool(w)))
    x = None
    for c, w in reversed(pyr):
        known = w > 0
        y = c / np.maximum(w, 1e-6)[..., None]
        if x is None:
            x = np.where(known[..., None], y, y[known].mean(0))
        else:
            up = np.repeat(np.repeat(x, 2, 0), 2, 1)
            up = np.pad(up, ((0, max(0, c.shape[0] - up.shape[0])), (0, max(0, c.shape[1] - up.shape[1])), (0, 0)), mode='edge')
            x = np.where(known[..., None], y, up[: c.shape[0], : c.shape[1]])
        for _ in range(60):
            p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode='edge')
            x = np.where(known[..., None], y, (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4)
    return x.astype(np.float32)


def work(frame):
    f = frame[Y0:Y1, X0:X1].astype(np.float32)
    red = f[..., 0] - f[..., 1]
    core = ((red > 45) & (f[..., 1] < 140)).astype(np.uint8)
    core = spread(spread(core, 2, np.minimum), 2, np.maximum)
    solid = spread(spread(core, 12, np.maximum), 12, np.minimum)
    solid = close_holes(solid)  # one piece, without the gaps left by white lines and pale reflections
    hole = spread(solid, 13, np.maximum)
    # Bright thin lines would smear into the fill, so take them out of its edge first.
    g = f[..., 1]
    opened = spread(spread(g, 4, np.minimum), 4, np.maximum)
    line = g - opened
    calm = np.where((line > 12)[..., None], spread(spread(f, 4, np.minimum), 4, np.maximum), f)
    glass = fill(calm, hole.astype(bool))
    # White glass lines in front of the brain: much brighter than their surroundings, and less red than the brain's own rims.
    shine = np.clip(line / 105, 0, 1) * step(line, 26, 70) * step(red, 148, 112) * hole
    shine *= step(blur((shine > 0.25).astype(np.float32), 5), 0.05, 0.11)  # drops lone specks
    ys, xs = np.nonzero(solid)
    # How strongly the pale reflection on the glass veils the brain, read from its darkest parts.
    low = blur(spread(np.where(solid, g, 255), 9, np.minimum), 14)
    return dict(
        glass=np.clip(glass, 0, 255).astype(np.uint8),
        hole=blur(spread(solid, 9, np.maximum).astype(np.float32), 2).astype(np.float16),
        brain=blur(spread(solid, 1, np.maximum).astype(np.float32), 1).astype(np.float16),
        shine=(0.88 * shine).astype(np.float16),
        veil=np.clip(low, 0, 255).astype(np.uint8),
        box=np.array([xs.min(), xs.max(), ys.min(), ys.max(), xs.mean(), ys.mean(), len(xs)], np.float32),
    )


if __name__ == '__main__':
    clip, out = sys.argv[1:3]
    with ProcessPoolExecutor(7) as pool:
        res = list(pool.map(work, list(decode(clip, T.FIRST, T.LAST)), chunksize=2))
    data = {k: np.stack([r[k] for r in res]) for k in res[0]}
    c = (data['box'][:, 0] + data['box'][:, 1]) / 2 + X0
    x = np.linspace(-1, 1, len(c))
    np.savez(out, centres=np.polyval(np.polyfit(x, c, 5), x), **data)  # centres: a smooth path of the brain's middle
