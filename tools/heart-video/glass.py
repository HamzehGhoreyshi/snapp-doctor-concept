"""Builds the loop: the glass head from the clip, a modelled glass chest under it, and the heart in its place.

glass.py work_dir out.mp4        or, for a look at single frames, glass.py work_dir out.jpg 190,226
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import scene as T
from pixels import H, W, box, frames, grow, read, rise, save

WORK, OUT = sys.argv[1:3]
BX0, BX1, BY0, BY1 = T.BODY_BOX
HX0, HX1, HY0, HY1 = T.HEART_BOX
XX, YY = np.arange(BX0, BX1, dtype=np.float32), np.arange(BY0, BY1, dtype=np.float32)
SEAM = (1004, 1070)  # rows: the clip above, the modelled chest below, blended in between
STRIP, EXTRA = 260, 240  # plain background at the right edge, and how much wider it gets
PLATE, EDGE, RIM, PAL = (np.load(f'{WORK}/{f}') for f in ('plate.npy', 'edges.npz', 'rims.npz', 'palette.npz'))
EL, ER = EDGE['L'], EDGE['R']
RIM, RAMPS, RANKS = {s: RIM[s] for s in 'LR'}, PAL['ramps'], PAL['ranks']

# The chest's own colours: rows of the body, and places from its left to its right edge.
PLACES, ROWS = [0, 0.08, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92, 1], [1060, 1330, 1620, 1940]
TONES = np.array([
    [(128, 156, 230), (130, 157, 230), (134, 161, 233), (154, 168, 233), (152, 167, 232), (127, 162, 230), (113, 167, 230), (115, 167, 228), (115, 167, 228)],
    [(122, 154, 231), (126, 157, 232), (138, 164, 235), (152, 172, 237), (150, 173, 237), (132, 168, 235), (114, 166, 232), (110, 165, 231), (110, 165, 231)],
    [(104, 151, 231), (106, 153, 232), (114, 160, 235), (124, 167, 237), (124, 168, 237), (114, 164, 235), (102, 160, 233), (98, 158, 232), (98, 158, 232)],
    [(90, 150, 230), (90, 151, 230), (94, 156, 233), (98, 160, 234), (98, 160, 234), (94, 158, 233), (88, 155, 231), (86, 154, 230), (86, 154, 230)]], np.float32)


def rgb(*c):
    return np.array(c, np.float32)


def fit(n, a):
    """Moves each row sideways so that the modelled edges meet the clip's edges at the seam."""
    cov, k, x = a[..., 3] > 0.5, 1074 - BY0, np.arange(BX1 - BX0, dtype=np.float32)
    l = np.where(cov.any(1), cov.argmax(1), 0).astype(np.float32)
    r = (cov.shape[1] - 1 - cov[:, ::-1].argmax(1)).astype(np.float32)
    t = np.arange(k + 1, BY1 - BY0) - k

    def offsets(want, have):
        d = box(want - BX0 - have[: k + 1], 6, (0,))
        return np.concatenate([d, (d[-1] + (d[-1] - d[-25]) / 24 * t * np.exp(-t / 60)) * np.exp(-((t / 330) ** 2))]).astype(np.float32)

    dl, dr = offsets(EL[n, BY0:1075] + 1, l), offsets(ER[n, BY0:1075] - 1, r)
    out = np.zeros_like(a)
    for i in np.where(cov.any(1))[0]:
        l1, r1 = l[i] + dl[i], r[i] + dr[i]
        s = np.interp(x, [l1, r1], [l[i], r[i]]) if r[i] > l[i] else x
        s = np.where(x < l1, x - dl[i], np.where(x > r1, x - dr[i], s))
        j = np.clip(s.astype(int), 0, len(x) - 2)
        f = (s - j)[:, None]
        out[i] = a[i, j] * (1 - f) + a[i, j + 1] * f
    return out


def heart(n):
    """Colour (0-255) and coverage of the heart, in the brain's own colours."""
    a = read(f'{WORK}/h_{n:03d}.exr')
    cov = np.clip(a[..., 3], 0, 1)
    v = np.where(cov > 1e-3, a[..., 0] / np.maximum(cov, 1e-3), 0)
    rank = np.interp(v, RANKS, np.linspace(0, 1, len(RANKS))) ** 1.35
    # Like the brain: pinker at the top, purer red at the bottom.
    t = (np.clip((np.arange(HY1 - HY0, dtype=np.float32) - 42) / 520, 0, 1) * 2)[:, None, None]
    pos = np.linspace(0, 1, RAMPS.shape[1])
    c = [np.stack([np.interp(rank, pos, z[:, k]) for k in range(3)], -1) for z in RAMPS]
    col = np.where(t < 1, c[0] * (1 - t) + c[1] * t, c[1] * (2 - t) + c[2] * (t - 1))
    grey = col.mean(-1, keepdims=True)
    col = grey + (col - grey) * 1.16  # averaging the palette dulled it a little
    size = (BY1 - BY0, BX1 - BX0)
    full, alpha = np.zeros((*size, 3), np.float32), np.zeros(size, np.float32)
    s = slice(HY0 - BY0, HY1 - BY0), slice(HX0 - BX0, HX1 - BX0)
    full[s], alpha[s] = np.clip((col - 96) * 1.12 + 92 + 12 * T.beat(n), 0, 255), cov
    return full, alpha


def chest(n):
    """The modelled chest as glass: its colour, the light it reflects, its edge lines and its coverage."""
    a = fit(n, read(f'{WORK}/b_{n:03d}.exr'))
    cov = np.clip(a[..., 3], 0, 1)
    c, on = np.maximum(cov, 1e-3), cov > 0.02
    nx, nz = np.where(on, a[..., 0] / c * 2 - 1, 0), np.where(on, a[..., 1] / c * 2 - 1, 0)  # facing sideways, facing up
    ny, far = np.sqrt(np.clip(1 - nx**2 - nz**2, 0, 1)), (a[..., 2] / c - 0.5) * 16

    u = np.clip((XX - EL[n, 1060]) / (ER[n, 1060] - EL[n, 1060]), 0, 1)
    tones = np.stack([np.stack([np.interp(u, PLACES, t[:, j]) for j in range(3)], -1) for t in TONES])
    p = np.interp(YY, ROWS, np.arange(4))
    i = np.minimum(p.astype(int), 2)
    f = (p - i)[:, None, None]
    col = tones[i] * (1 - f) + tones[i + 1] * f + (-0.42 * nx + 0.50 * nz + 0.76 * ny - 0.76)[..., None] * rgb(34, 26, 12)

    spot = lambda x0, z0, sx, sz: np.exp(-(((nx - x0) / sx) ** 2) - ((nz - z0) / sz) ** 2)[..., None]
    glint = lambda x0, w, y0, y1: (np.exp(-(((nx - x0) / w) ** 2)) * (rise(YY, y0, y0 + 70) * (1 - rise(YY, y1 - 110, y1)))[:, None])[..., None]
    light = spot(-0.34, 0.40, 0.20, 0.13) * rgb(44, 36, 14) + spot(0.36, 0.36, 0.20, 0.12) * rgb(38, 22, 12)
    light = light + (rise(-nz, 0.10, 0.75) * rise(ny, 0.1, 0.6))[..., None] * rgb(46, 6, 8)  # pink from below, as on the collarbones
    light = light + (glint(-0.80, 0.022, 1190, 1450) + 0.7 * glint(0.66, 0.018, 1240, 1400)) * rgb(92, 78, 24)  # thin, as on the neck

    # Edge lines: how far is the nearest pixel that lies clearly behind this one?
    near = np.where(cov > 0.5, far, 9.0)
    g, dist, outer = near.copy(), np.full(near.shape, 99, np.float32), np.zeros(near.shape, bool)
    for q in range(1, 27):
        g = grow(g)
        hit = (dist > 98) & (g - near > 0.42 + 0.012 * q)
        dist[hit] = q
        outer |= hit & (g > 8)
    side, inside = rise(nx, -0.25, 0.25)[..., None], (dist < 98).astype(np.float32)
    d = np.where(inside > 0, box(np.minimum(dist, 48) * inside, 1) / np.maximum(box(inside, 1), 1e-3), 48)
    at = lambda s, o: np.stack([np.interp(d + o, np.arange(-8, 49), RIM[s][:, j]) for j in range(3)], -1)
    line = (at('L', 1.5) * (1 - side) + at('R', 3.0) * side) * (inside * np.where(outer, 1.0, 0.62))[..., None]
    line = box(line, 1)
    fold = np.gradient(box(nx, 2), axis=1) - np.gradient(box(nz, 2), axis=0)  # creases are a little darker
    line = line + np.clip(-fold - 0.004, 0, 0.03)[..., None] * rgb(-900, -620, -260) * (dist > 8)[..., None]
    return col, light, line, cov


def body(n, full):
    """The modelled part with the heart inside, in the clip's colours where the two meet."""
    col, light, line, cov = chest(n)
    red, a = heart(n)
    g = col + light + line
    s, mid, half = slice(1034 - BY0, 1072 - BY0), (EL[n, 1053] + ER[n, 1053]) / 2, (ER[n, 1053] - EL[n, 1053]) / 2
    ok = (cov[s] > 0.98) & (np.abs(XX - mid) < half - 26)
    dif = np.where(ok[..., None], full[1034:1072, BX0:BX1] - g[s], 0).sum(0) / np.maximum(ok.sum(0), 1)[:, None]
    have = np.where(ok.sum(0) > 8)[0]
    dif = np.stack([np.interp(np.arange(len(XX)), have, dif[have, j]) for j in range(3)], -1)
    dif = box(box(dif, 14, (0,)), 14, (0,))
    g = g + dif * np.exp(-((np.maximum(YY - 1053, 0) / 170) ** 1.3))[:, None, None]
    halo = (box(a, 8) * 0.34 + box(a, 34) * (0.20 + 0.10 * T.beat(n)))[..., None] * (1 - a[..., None])
    g = g * (1 - halo) + rgb(240, 92, 140) * halo
    a = a[..., None] * 0.97
    white = np.clip(light.max(-1, keepdims=True), 0, 255) * rgb(0.50, 0.50, 0.56)  # reflections in front of the heart
    return g * (1 - a) + (red * 0.94 + col * 0.06 + white) * a, cov


def sample(a, at, ax):
    """Reads a along one axis at fractional positions; zero outside."""
    i = np.floor(at).astype(int)
    f = (at - i).astype(np.float32).reshape([-1 if k == ax else 1 for k in range(a.ndim)])
    n, ok = a.shape[ax], ((i >= 0) & (i < a.shape[ax] - 1)).reshape(f.shape)
    i = np.clip(i, 0, n - 2)
    return (np.take(a, i, ax) * (1 - f) + np.take(a, i + 1, ax) * f) * ok


def frame(n):
    e, full = T.move(n), frames(WORK)[n]
    row, size, axis = T.TOP * e, 1 + (T.ZOOM - 1) * e, T.AXIS + T.SIDE * e
    if row < 0.01:
        return full.copy()
    top, bottom = max(0, int(row) - 40), int(row + H / size) + 40
    C, A = np.zeros((bottom - top, W, 3), np.float32), np.zeros((bottom - top, W), np.float32)
    x, ys = np.arange(W, dtype=np.float32), np.arange(top, H)
    l, r = np.nan_to_num(EL[n, ys], nan=5000)[:, None], np.nan_to_num(ER[n, ys], nan=-5000)[:, None]
    C[: len(ys)], A[: len(ys)] = full[ys], np.clip((x - l + 0.5) / 2, 0, 1) * np.clip((r + 0.5 - x) / 2, 0, 1)
    g, cov = body(n, full.astype(np.float32))
    y = np.arange(max(top, BY0), min(bottom, BY1))
    s, d, w = y - BY0, slice(y[0] - top, y[-1] + 1 - top), np.where(y < H, rise(y.astype(np.float32), *SEAM), 1)[:, None]
    C[d, BX0:BX1] = C[d, BX0:BX1] * (1 - w[..., None]) + g[s] * w[..., None]
    A[d, BX0:BX1] = A[d, BX0:BX1] * (1 - w) + cov[s] * w
    C *= A[..., None]
    blur = int(T.TOP * abs(T.move(n + 0.5) - T.move(n - 0.5)) / 4)  # motion blur, like a real camera
    at_y, at_x = row - top + np.arange(H) / size, T.AXIS + (np.arange(W) - axis) / size
    C, A = (sample(sample(box(v, blur, (0,)), at_y, 0), at_x, 1) for v in (C, A))
    m = rise(row, 0, 5)  # no jump where the move starts and ends
    return np.clip(full * (1 - m) + (PLATE * (1 - A[..., None]) + C) * m + 0.5, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    if OUT.endswith('.jpg'):
        with ProcessPoolExecutor(5) as pool:
            save(OUT, np.hstack(list(pool.map(frame, [int(v) for v in sys.argv[3].split(',')]))))
        sys.exit()
    # Wider background on the right, so the body can stand left of the text.
    vf = (f'split[a][b];[a]crop={W - STRIP}:{H}:0:0[l];[b]crop={STRIP}:{H}:{W - STRIP}:0,scale={STRIP + EXTRA}:{H}:flags=bicubic[r];'
          '[l][r]hstack,scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', '-', '-filter_complex', vf,
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '21', '-movflags', '+faststart',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', OUT]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with ProcessPoolExecutor(4) as pool:  # each needs about half a gigabyte of memory
        for f in pool.map(frame, [(T.START + k) % 240 for k in range(240)]):
            enc.stdin.write(f.tobytes())
    enc.stdin.close()
    sys.exit(enc.wait())
