"""Puts the heart into the glass head and writes the loop.

comp.py clip.mp4 head.npz render_dir out.mp4        or, for a look at single frames, comp.py ... out.jpg 70,150,185
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import OpenImageIO as oiio

import timing as T
from head import H, W, X0, X1, Y0, Y1, blur, decode, step

STRIP, EXTRA = 260, 240  # plain background at the right edge, and how much wider it gets
clip, head_file, hearts, out = sys.argv[1:5]
head = np.load(head_file)
glass, hole, brain, shine, veil, box = (head[k] for k in ('glass', 'hole', 'brain', 'shine', 'veil', 'box'))
ramps = np.load(f'{hearts}/ramps.npy')
ranks = np.load(f'{hearts}/ranks.npy')
RH, RW = Y1 - Y0, X1 - X0
YY = np.arange(RH, dtype=np.float32)[:, None]


def heart_layer(n):
    """Colour (0-255, not multiplied) and coverage of the heart, placed in the working area."""
    a = oiio.ImageBuf(f'{hearts}/h_{n:03d}.exr').get_pixels(oiio.FLOAT)
    cov = np.clip(a[..., 3], 0, 1)
    v = np.where(cov > 1e-3, a[..., 0] / np.maximum(cov, 1e-3), 0)
    rank = np.interp(v, ranks, np.linspace(0, 1, len(ranks))) ** 1.35
    size = v.shape[0]
    # Same palette as the brain: pinker at the top, purer red at the bottom.
    t = np.clip((np.arange(size, dtype=np.float32)[:, None] - size * 0.09) / (size * 0.82), 0, 1) * 2
    pos = np.linspace(0, 1, ramps.shape[1])
    c = [np.stack([np.interp(rank, pos, z[:, k]) for k in range(3)], -1) for z in ramps]
    t = t[..., None]
    col = np.where(t < 1, c[0] * (1 - t) + c[1] * t, c[1] * (2 - t) + c[2] * (t - 1))
    grey = col.mean(-1, keepdims=True)
    col = grey + (col - grey) * 1.16  # averaging the palette dulled it a little
    col = np.clip((col - 96) * 1.12 + 92 + 12 * T.beat(n), 0, 255)
    full_c, full_a = np.zeros((RH, RW, 3), np.float32), np.zeros((RH, RW), np.float32)
    y, x = T.CENTRE_Y - size // 2 - Y0, W // 2 + 20 - size // 2 - X0  # the render already holds the fine offset
    sy, sx = max(0, -y), max(0, -x)
    ey, ex = min(size, RH - y), min(size, RW - x)
    full_c[y + sy : y + ey, x + sx : x + ex] = col[sy:ey, sx:ex]
    full_a[y + sy : y + ey, x + sx : x + ex] = cov[sy:ey, sx:ex]
    return full_c, full_a


def zoom(a, k, cx, cy):
    ys = np.clip((np.arange(RH) - cy) / k + cy, 0, RH - 1.001)
    xs = np.clip((np.arange(RW) - cx) / k + cx, 0, RW - 1.001)
    y, x = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y)[:, None], (xs - x)[None, :]
    if a.ndim == 3:
        fy, fx = fy[..., None], fx[..., None]
    p = lambda i, j: a[y + i][:, x + j]
    return ((p(0, 0) * (1 - fx) + p(0, 1) * fx) * (1 - fy) + (p(1, 0) * (1 - fx) + p(1, 1) * fx) * fy).astype(np.float32)


def composite(args):
    n, f = args
    i, s = n - T.FIRST, T.share(n)
    f = f.astype(np.float32)
    h = hole[i].astype(np.float32)[..., None]
    empty = f * (1 - h) + glass[i] * h
    col, cov = heart_layer(n)
    # The pale reflection that lies over the brain also lies over the heart.
    v = np.clip((veil[i].astype(np.float32) - 46) / 210, 0, 0.30) * blur(brain[i].astype(np.float32), 10)
    col = col * (1 - v[..., None]) + np.array([196, 200, 236], np.float32) * v[..., None]
    a_h, p_h = cov * 0.96, col * (cov * 0.96)[..., None]
    a, p = a_h, p_h
    if s < 1:  # switching: the brain shrinks into a soft glow, and the heart grows out of it
        a_b = brain[i].astype(np.float32)
        p_b = f * a_b[..., None]
        cy, cx = T.CENTRE_Y - Y0 - 20, box[i][4]
        r_b, r_h = round(15 * step(s, 0.0, 0.8)), round(15 * step(1 - s, 0.0, 0.8))
        k = 1 - 0.24 * s
        a_b, p_b = zoom(a_b, k, cx, cy), zoom(p_b, k, cx, cy)
        if r_b:
            a_b, p_b = blur(a_b, r_b), blur(p_b, r_b)
        if r_h:
            a_h, p_h = blur(a_h, r_h), blur(p_h, r_h)
        w_b, w_h = 1 - step(s, 0.30, 0.90), step(s, 0.10, 0.70)
        a = 1 - (1 - a_b * w_b) * (1 - a_h * w_h)
        p = p_b * (w_b * (1 - a_h * w_h))[..., None] + p_h * w_h
        p = p * (1 + 0.16 * np.sin(np.pi * s))
    halo = blur(a, 9)[..., None] * (1 - a[..., None]) * 0.32
    base = empty * (1 - halo) + np.array([236, 74, 122], np.float32) * halo
    res = base * (1 - a[..., None]) + p
    w = shine[i].astype(np.float32) * step(YY, 285, 305)
    res = res * (1 - w[..., None]) + np.array([238, 240, 252], np.float32) * w[..., None]
    if s < 1:  # no jump at either end: start and finish on the untouched clip
        m = step(np.float32(s), 0, 0.10)
        res = f * (1 - m) + res * m
    return np.clip(res + 0.5, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    if out.endswith('.jpg'):
        want = [int(v) for v in sys.argv[5].split(',')]
        src = {n: f.copy() for n, f in enumerate(decode(clip, 0, max(want))) if n in want}
        done = [composite((n, src[n][Y0:Y1, X0:X1])) if T.FIRST <= n <= T.LAST else src[n][Y0:Y1, X0:X1] for n in want]
        img = np.ascontiguousarray(np.hstack(done))
        b = oiio.ImageBuf(oiio.ImageSpec(img.shape[1], img.shape[0], 3, oiio.UINT8))
        b.set_pixels(oiio.ROI(), img)
        b.write(out)
        sys.exit()
    frames = [f.copy() for f in decode(clip, 0, 240)]
    todo = [(n, frames[n][Y0:Y1, X0:X1]) for n in range(T.FIRST, T.LAST + 1)]
    with ProcessPoolExecutor(7) as pool:
        for (n, _), res in zip(todo, pool.map(composite, todo, chunksize=3)):
            frames[n][Y0:Y1, X0:X1] = res
    # Wider background on the right, so the head can sit left of centre next to the text.
    vf = (f'split[a][b];[a]crop={W - STRIP}:{H}:0:0[l];[b]crop={STRIP}:{H}:{W - STRIP}:0,scale={STRIP + EXTRA}:{H}:flags=bicubic[r];'
          '[l][r]hstack,scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv,format=yuv420p')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', '-', '-filter_complex', vf,
           '-c:v', 'libx264', '-preset', 'slow', '-crf', '21', '-movflags', '+faststart',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        enc.stdin.write(f.tobytes())
    enc.stdin.close()
    sys.exit(enc.wait())
