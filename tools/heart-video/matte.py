"""Separates the turning glass body from the still background behind it.

matte.py brain.mp4 work_dir
Writes to work_dir: frames.rgb (every frame, unpacked), plate.npy (the background without the body), edges.npz (left and
right edge of the body per frame and row) and rims.npz (how the glass changes colour towards those edges).
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pixels import H, W, box, fill, frames

CLIP, WORK = sys.argv[1:3]
TURN = 240  # frames in one full turn
A, B = 330, 1660  # the body never leaves these columns
LINE = 1247  # the thin vertical line in the background; the horizontal one is at rows 199-206
XX = np.arange(W, dtype=np.float32)
BANDS = range(0, H, 20)


def everywhere(job, items):
    with ProcessPoolExecutor(6) as pool:
        return list(pool.map(job, items))


def settle(y):
    """First guess: the value each pixel keeps coming back to."""
    a, k = np.array(frames(WORK)[:TURN, y : y + 20]), 28
    out, z = a[::8].astype(np.float32).mean(0), a[:, :, A:B]
    s = z[..., 0].astype(np.int16) + 2 * z[..., 1].astype(np.int16) + z[..., 2]
    o = np.sort(s, 0)
    i = (o[k - 1 :] - o[: -k + 1]).argmin(0)[None]
    m = (s >= np.take_along_axis(o, i, 0)[0] - 4) & (s <= np.take_along_axis(o, i + k - 1, 0)[0] + 4)
    out[:, A:B] = np.stack([(z[..., c] * m).sum(0, dtype=np.float32) for c in range(3)], -1) / m.sum(0)[..., None]
    return out


def grown_in(z):
    """Trusts the sides, then works inwards for as long as the picture stays smooth: glass is not."""
    ok = np.zeros(z.shape[:2], bool)
    ok[:, :25] = ok[:, -25:] = ok[:140] = True
    line = np.abs(np.arange(A, B) - LINE)[None] <= 3
    for t in range(40):
        g = fill(z, ok & ~line)
        off = np.abs(z - g).max(-1)
        new = ((off < 11) | (line & (off < 120) & (z[..., 0] > 165))) & (box(ok.astype(np.float32), 24) > 0.02)
        if t > 25 and (new == ok).mean() > 0.99995:
            break
        ok = new | (ok & (np.arange(H)[:, None] < 140))
    return fill(z, ok)


def agree(args):
    """Average of the frames that look like the guess."""
    y, guess = args
    z = np.array(frames(WORK)[:TURN, y : y + 20, A:B]).astype(np.float32)
    m = (np.abs(z - guess).max(-1) < 9).astype(np.float32)
    return (z * m[..., None]).sum(0) / np.maximum(m.sum(0), 1)[..., None], m.sum(0)


def trace(n):
    """First and last pixel of each row that differs from the background."""
    m = box(np.abs(frames(WORK)[n].astype(np.float32) - np.load(f'{WORK}/plate.npy')), 1).max(-1) > 7.5
    run = m[:, :-5] & m[:, 1:-4] & m[:, 2:-3] & m[:, 3:-2] & m[:, 4:-1] & m[:, 5:]
    has = run.any(1)
    return (np.where(has, run.argmax(1), np.nan).astype(np.float32),
            np.where(has, run.shape[1] - 1 - run[:, ::-1].argmax(1) + 5, np.nan).astype(np.float32))


def median(a, k, ax):
    return np.nanmedian(np.stack([np.roll(a, s, ax) for s in range(-k, k + 1)]), 0)


def crown(l, r):
    """The top of the skull is almost invisible, so its outline is closed with an ellipse."""
    top, rows, t = 151, np.arange(176, 300), np.arange(151, 186)
    for e in (l, r):  # the horizontal line confuses these rows
        e[196:214] = np.interp(np.arange(196, 214), [193, 217], [np.nanmedian(e[190:196]), np.nanmedian(e[214:220])])
    c, h = (l[rows] + r[rows]) / 2, (r[rows] - l[rows]) / 2
    good = ~np.isnan(h) & (h > 90)
    a = np.stack([np.ones(good.sum()), rows[good]], 1)
    mid = np.linalg.lstsq(a, c[good], rcond=None)[0]
    k = np.linalg.lstsq(a, h[good] ** 2 / (rows[good] - top), rcond=None)[0]  # in these terms an ellipse is a straight line
    half, mid = np.sqrt(np.maximum((k[0] + k[1] * t) * (t - top), 0)), mid[0] + mid[1] * t
    l[:top] = r[:top] = np.nan
    w = np.clip((t - 172) / 12, 0, 1)
    for e, v in ((l, mid - half), (r, mid + half)):
        e[t] = v * (1 - w) + np.where(np.isnan(e[t]), v, e[t]) * w


def behind(y):
    """Average of the frames in which the body is somewhere else. The glass glows a little, hence the margin."""
    e, ys = np.load(f'{WORK}/edges.npz'), np.arange(y, y + 20)
    l, r = e['L'][:, ys, None], e['R'][:, ys, None]
    g = np.interp(ys, [330, 420, 800, 900], [34, 22, 22, 9])[None, :, None]
    no = np.isnan(l)
    out = (no & (ys[None, :, None] < 118)) | (no & (np.abs(XX - 965) > 330)) | (XX < l - g) | (XX > r + g)
    z = np.array(frames(WORK)[:TURN, ys]).astype(np.float32)
    return np.einsum('nyxc,nyx->yxc', z, out.astype(np.float32)) / np.maximum(out.sum(0), 1)[..., None], out.sum(0)


def rim(e, sign):
    """Typical colour change from the edge (8 pixels outside to 48 inside) against the plain glass."""
    f, d = frames(WORK), np.arange(-8, 49)
    rows = [f[n, y, int(e[n, y]) + sign * d].astype(np.float32) for n in (*range(216, 240, 3), *range(0, 40, 3)) for y in range(1010, 1072, 3)]
    return np.median(np.array([r - r[-1] for r in rows]), 0).astype(np.float32)


if __name__ == '__main__':
    vf = 'scale=in_color_matrix=bt709:out_color_matrix=bt709,format=rgb24'  # the colours browsers show for HD video
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', CLIP, '-vf', vf, '-fps_mode', 'passthrough', '-f', 'rawvideo', f'{WORK}/frames.rgb'], check=True)
    plate = np.concatenate(everywhere(settle, BANDS))
    guess = grown_in(plate[:, A:B])
    r = everywhere(agree, [(y, guess[y : y + 20]) for y in BANDS])
    mean, n = np.concatenate([x[0] for x in r]).astype(np.float32), np.concatenate([x[1] for x in r])
    plate[:, A:B] = fill(np.where((n >= 6)[..., None], mean, 0), n >= 6)
    np.save(f'{WORK}/plate.npy', plate)

    r = everywhere(trace, range(TURN))
    L, R = (median(median(np.stack([x[i] for x in r]), 3, 1), 1, 0) for i in (0, 1))
    for k in range(TURN):
        crown(L[k], R[k])
    np.savez(f'{WORK}/edges.npz', L=L, R=R)
    np.savez(f'{WORK}/rims.npz', L=rim(L, 1), R=rim(R, -1))

    r = everywhere(behind, BANDS)
    mean, n = np.concatenate([x[0] for x in r]).astype(np.float32), np.concatenate([x[1] for x in r])
    plate = fill(np.where((n >= 5)[..., None], mean, 0), n >= 5)
    ys = np.arange(197, 209)  # carry the thin horizontal line on behind the head
    t = ((ys - 196) / 13)[:, None, None]
    flat = plate[196] * (1 - t) + plate[209] * t
    plate[ys] = np.where((n[ys] < 5)[..., None], flat + (plate[ys] - flat)[:, 400:700].mean(1, keepdims=True), plate[ys])
    np.save(f'{WORK}/plate.npy', plate.astype(np.float32))
