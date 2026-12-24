"""Chest, shoulders and upper arms as a mesh, built from smooth-blended shapes (signed distance field).

1 unit = 100 pixels of the clip. x = viewer's right, y = away from the viewer, z = up; z 0 is the clip's bottom row.
body_mesh.py body.npz
"""
import sys
import numpy as np
import openvdb as vdb

V = 0.05
LO, HI = np.array([0.0, -4.4, -10.6]), np.array([7.8, 5.0, 2.6])  # the viewer's right half; the left is its mirror image
N = np.round((HI - LO) / V).astype(int) + 1
X, Y, Z = (np.linspace(LO[i], HI[i], N[i], dtype=np.float32).reshape([-1 if k == i else 1 for k in range(3)]) for i in range(3))


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def curve(z, pts):
    """Smooth curve through (z, value) points."""
    p = np.array(sorted(pts), float)
    step = z[1] - z[0]
    pad = np.concatenate([z[0] + step * np.arange(-40, 0), z, z[-1] + step * np.arange(1, 41)])
    v = np.interp(pad, p[:, 0], p[:, 1])
    v[pad < p[0, 0]] += (pad[pad < p[0, 0]] - p[0, 0]) * (p[1, 1] - p[0, 1]) / (p[1, 0] - p[0, 0])
    w = np.exp(-((np.arange(-20, 21) / 8.5) ** 2))
    return np.convolve(v, w / w.sum(), 'same')[40:-40].astype(np.float32)


def capsules(pts, sy=1.0):
    """Tapered tube through points (x, y, z, radius); sy > 1 makes it deeper than wide."""
    d = None
    for (ax, ay, az, ra), (bx, by, bz, rb) in zip(pts[:-1], pts[1:]):
        ux, uy, uz = bx - ax, (by - ay) / sy, bz - az
        px, py, pz = X - ax, (Y - ay) / sy, Z - az
        t = np.clip((px * ux + py * uy + pz * uz) / (ux * ux + uy * uy + uz * uz), 0, 1)
        e = np.sqrt((px - t * ux) ** 2 + (py - t * uy) ** 2 + (pz - t * uz) ** 2) - (ra + t * (rb - ra))
        d = e if d is None else np.minimum(d, e)
    return d.astype(np.float32)


def ellipsoid(c, r, p=2.0):
    q = [np.abs(A - c[i]) / r[i] for i, A in enumerate((X, Y, Z))]
    s = (q[0] ** p + q[1] ** p + q[2] ** p + 1e-9) ** (1 / p)
    g = np.sqrt(sum((q[i] ** (p - 1) / r[i]) ** 2 for i in range(3))) / s ** (p - 1) + 1e-3
    return ((s - 1) / g).astype(np.float32)


def bump(v, c, w):
    return np.exp(-(((v - c) / w) ** 2))


def rise(v, a, b):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


z = Z.ravel()
wide = curve(z, [(2.6, 1.42), (2.0, 1.7), (1.5, 3.1), (1.0, 3.9), (0.4, 4.05), (0, 4.08), (-1, 4.02), (-2, 3.94), (-3, 3.88), (-4, 3.80), (-5, 3.67), (-6, 3.51), (-7, 3.36), (-8, 3.26), (-9, 3.22), (-10.6, 3.35)])
front = curve(z, [(2.6, -0.5), (2.0, -0.65), (1.5, -0.88), (1.0, -1.16), (0.4, -1.46), (0, -1.64), (-1, -1.98), (-2, -2.2), (-3, -2.32), (-4, -2.38), (-5, -2.38), (-6, -2.32), (-7, -2.26), (-8, -2.24), (-9, -2.27), (-10.6, -2.36)])
back = curve(z, [(2.6, 1.9), (2.0, 2.3), (1.5, 2.7), (1.0, 2.95), (0.4, 3.18), (0, 3.3), (-1, 3.55), (-2, 3.68), (-3, 3.62), (-4, 3.45), (-5, 3.2), (-6, 2.93), (-7, 2.68), (-8, 2.5), (-9, 2.42), (-10.6, 2.5)])
mid, P = 0.5, 2.3
ux = np.abs(X) / wide
uy = np.where(Y < mid, (mid - Y) / (mid - front), (Y - mid) / (back - mid))
r = (ux**P + uy**P + 1e-9) ** (1 / P)
gx = (ux ** (P - 1)) / wide / r ** (P - 1)
gy = (uy ** (P - 1)) / np.where(Y < mid, mid - front, back - mid) / r ** (P - 1)
D = ((r - 1) / np.sqrt(gx**2 + gy**2 + 1e-4)).astype(np.float32)

face = rise(mid - Y, 0.0, 1.8)  # only the front gets these forms
fold = curve(X.ravel(), [(0, -4.35), (0.7, -4.62), (1.5, -4.78), (2.3, -4.62), (3.1, -4.05), (3.8, -3.2), (4.4, -2.3), (7.8, 0.5)]).reshape(-1, 1, 1)  # lower edge of the chest muscle
above = Z - fold
D -= face * 0.46 * rise(above, -0.55, 1.75) * (1 - 0.72 * rise(Z, -3.0, 0.9)) * (0.42 + 0.58 * rise(X, 0.0, 1.35))
D -= face * 0.09 * rise(Z + 5.2 + 0.60 * X**1.15, -0.8, 0.8) * rise(-Z, 3.4, 4.6)  # rib cage edge: an upside-down V
D += face * 0.07 * bump(X, 0, 0.42) * rise(-Z, 4.9, 6.2)  # middle line of the belly
D += face * 0.05 * bump(X, 1.95 - 0.03 * (Z + 6), 0.5) * rise(-Z, 6.0, 7.2)

limb = ellipsoid((4.40, 1.12, -1.35), (1.66, 1.95, 2.75), 1.85)
arm = capsules([(4.80, 1.15, -1.2, 1.12), (5.02, 1.1, -3.0, 1.06), (5.30, 1.02, -5.0, 0.98), (5.52, 0.9, -7.0, 0.90), (5.68, 0.72, -8.8, 0.83), (5.76, 0.5, -10.8, 0.85)], 1.14)
limb = smin(limb, arm, 1.1)
D = smin(D, capsules([(2.7, -1.2, -1.75, 0.85), (4.7, 0.1, -1.65, 0.95)]), 1.3)  # chest muscle running into the arm
D = smin(D, limb, 0.26 + 0.95 * rise(Z, -3.4, -1.0))

D = np.concatenate([D[:0:-1], D])  # mirror
for _ in range(2):  # takes the last hard creases out
    for ax in range(3):
        p = np.pad(D, [(1, 1) if i == ax else (0, 0) for i in range(3)], mode='edge')
        s = lambda a, b: p[tuple(slice(a, b) if i == ax else slice(None) for i in range(3))]
        D = (s(None, -2) + s(1, -1) * 2 + s(2, None)) / 4
g = vdb.FloatGrid(1.0)
g.copyFromArray(np.ascontiguousarray(D.astype(np.float32)))
verts, quads = g.convertToQuads(0.0)
verts = verts * V + np.array([-HI[0], LO[1], LO[2]])
np.savez(sys.argv[1], verts=verts.astype(np.float32), quads=quads.astype(np.int32))
