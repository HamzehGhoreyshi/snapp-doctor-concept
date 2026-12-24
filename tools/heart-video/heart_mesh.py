"""Anatomical heart as a mesh, built from smooth-blended tubes and lobes (signed distance field).

Axes: x = viewer's right, y = away from the viewer, z = up. The front of the heart faces -y.
heart_mesh.py heart.npz   (writes the corner points and faces)
"""
import sys
import numpy as np
import openvdb as vdb

V = 0.01  # detail: the heart is about 3.3 units tall
LO, HI = np.array([-1.4, -1.15, -1.5]), np.array([1.4, 1.1, 2.4])
N = np.ceil((HI - LO) / V).astype(int) + 1
AX = [(LO[i] + V * np.arange(N[i])).astype(np.float32) for i in range(3)]
D = np.full(N, 1.0, np.float32)
rng = np.random.default_rng(7)


def region(a, b):
    i0 = np.maximum(np.floor((np.asarray(a) - LO) / V).astype(int), 0)
    i1 = np.minimum(np.ceil((np.asarray(b) - LO) / V).astype(int) + 1, N)
    s = tuple(slice(i0[k], i1[k]) for k in range(3))
    return s, AX[0][s[0]][:, None, None], AX[1][s[1]][None, :, None], AX[2][s[2]][None, None, :]


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def spline(pts, n=14):
    """Catmull-Rom through the points (columns: x, y, z, radius)."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = p[i - 1 : i + 3]
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.array(out + [p[-2]])


def polyline_sdf(p, X, Y, Z):
    d = None
    for (ax, ay, az, ra), (bx, by, bz, rb) in zip(p[:-1], p[1:]):
        ux, uy, uz = bx - ax, by - ay, bz - az
        l2 = ux * ux + uy * uy + uz * uz + 1e-9
        t = np.clip(((X - ax) * ux + (Y - ay) * uy + (Z - az) * uz) / l2, 0, 1).astype(np.float32)
        e = np.sqrt((X - ax - t * ux) ** 2 + (Y - ay - t * uy) ** 2 + (Z - az - t * uz) ** 2) - (ra + t * (rb - ra))
        d = e if d is None else np.minimum(d, e)
    return d


HOLES = []


def tube(pts, k, cut=False, n=14):
    p = spline(pts, n)
    m = p[:, 3].max() + k + 0.16
    s, X, Y, Z = region(p[:, :3].min(0) - m, p[:, :3].max(0) + m)
    d = polyline_sdf(p, X, Y, Z)
    if cut:  # a vessel cut open: flat end with a hole
        u = p[-1, :3] - p[-4, :3]
        u /= np.linalg.norm(u)
        e, r = p[-1, :3], p[-1, 3]
        d = np.maximum(d, (X - e[0]) * u[0] + (Y - e[1]) * u[1] + (Z - e[2]) * u[2])
        HOLES.append((e, u, r))
    D[s] = smin(D[s], d.astype(np.float32), k)


def lobe(c, r, k, rot=0.0, tilt=0.0):
    """Ellipsoid, turned around y by rot and around z by tilt (degrees)."""
    m = max(r) + k + 0.16
    s, X, Y, Z = region(np.array(c) - m, np.array(c) + m)
    x, y, z = X - c[0], Y - c[1], Z - c[2]
    a, b = np.radians(rot), np.radians(tilt)
    x, y = x * np.cos(b) + y * np.sin(b), -x * np.sin(b) + y * np.cos(b)
    x, z = x * np.cos(a) - z * np.sin(a), x * np.sin(a) + z * np.cos(a)
    q0 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
    q1 = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2) + 1e-6
    D[s] = smin(D[s], (q0 * (q0 - 1) / q1).astype(np.float32), k)


# --- muscle -----------------------------------------------------------------
tube([(0.34, 0.10, 0.30, 0.64), (0.47, 0.02, -0.38, 0.50), (0.58, -0.10, -1.00, 0.21)], 0.01, n=8)  # left ventricle
tube([(-0.28, -0.26, 0.20, 0.56), (0.02, -0.33, -0.30, 0.45), (0.38, -0.30, -0.80, 0.25)], 0.16, n=8)  # right ventricle
tube([(-0.06, -0.40, 0.28, 0.38), (0.12, -0.44, 0.80, 0.235)], 0.20)  # outflow to the lungs
lobe((-0.62, 0.06, 0.46), (0.41, 0.42, 0.50), 0.05)  # right atrium
lobe((0.12, 0.52, 0.60), (0.62, 0.36, 0.42), 0.07)  # left atrium

# --- great vessels ----------------------------------------------------------
tube([(0.02, -0.06, 0.55, 0.22), (-0.13, -0.14, 0.95, 0.215), (-0.15, -0.10, 1.28, 0.21), (-0.02, 0.0, 1.55, 0.205),
      (0.22, 0.14, 1.66, 0.20), (0.46, 0.30, 1.54, 0.19), (0.56, 0.42, 1.22, 0.18), (0.56, 0.50, 0.60, 0.17)], 0.05)  # aorta
tube([(-0.05, -0.01, 1.58, 0.11), (-0.12, -0.02, 1.80, 0.10), (-0.21, -0.03, 1.99, 0.098)], 0.07, cut=True)
tube([(0.16, 0.11, 1.72, 0.085), (0.15, 0.10, 1.90, 0.08), (0.11, 0.08, 2.07, 0.078)], 0.07, cut=True)
tube([(0.36, 0.23, 1.68, 0.09), (0.42, 0.23, 1.84, 0.085), (0.52, 0.21, 1.98, 0.083)], 0.07, cut=True)
tube([(0.10, -0.43, 0.72, 0.235), (0.20, -0.38, 1.00, 0.215), (0.36, -0.20, 1.17, 0.20), (0.58, 0.0, 1.22, 0.175),
      (0.84, 0.12, 1.22, 0.155), (1.10, 0.18, 1.17, 0.15)], 0.05, cut=True)  # pulmonary trunk, left branch
tube([(0.38, -0.14, 1.14, 0.16), (0.10, 0.16, 1.12, 0.15), (-0.45, 0.26, 1.10, 0.145), (-1.06, 0.22, 1.05, 0.14)], 0.05, cut=True)
tube([(-0.62, 0.05, 0.75, 0.17), (-0.60, 0.04, 1.20, 0.155), (-0.55, 0.02, 1.68, 0.155)], 0.07, cut=True)  # upper vena cava
tube([(-0.60, 0.20, 0.20, 0.17), (-0.58, 0.26, -0.30, 0.16), (-0.56, 0.28, -0.62, 0.16)], 0.06, cut=True)  # lower vena cava
for side, x0, x1, tilt in ((1, 0.60, 1.14, 0.10), (-1, -0.38, -1.10, 0.04)):
    tube([(x0, 0.58, 0.74, 0.10), ((x0 + x1) / 2, 0.58, 0.80, 0.095), (x1, 0.52, 0.80 + tilt, 0.095)], 0.06, cut=True)
    tube([(x0, 0.60, 0.48, 0.10), ((x0 + x1) / 2, 0.62, 0.46, 0.095), (x1, 0.57, 0.42 - tilt / 2, 0.095)], 0.06, cut=True)

lobe((-0.36, -0.40, 0.74), (0.31, 0.16, 0.19), 0.03, rot=-24, tilt=-18)  # right auricle
tube([(0.78, 0.26, 0.64, 0.20), (0.80, -0.02, 0.70, 0.175), (0.68, -0.27, 0.70, 0.15), (0.47, -0.47, 0.63, 0.085)], 0.045)  # left auricle

# Slow, shallow lumps so the muscle does not look machined.
X, Y, Z = (a.reshape(s) for a, s in zip(AX, ((-1, 1, 1), (1, -1, 1), (1, 1, -1))))
fade = np.clip((0.75 - Z) / 0.4, 0, 1)
D += 0.011 * fade * (np.sin(9 * X + 5 * Z) * np.sin(8 * Y - 6 * Z + 1) + 0.6 * np.sin(17 * X - 11 * Z + 2) * np.sin(15 * Y + 9 * Z))



def soften(a, r):
    for ax in range(3):
        c = np.cumsum(np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in range(3)], mode='edge'), ax, dtype=np.float64)
        n = a.shape[ax]
        a = ((np.take(c, np.arange(n) + 2 * r + 1, ax) - np.take(c, np.arange(n), ax)) / (2 * r + 1)).astype(np.float32)
    return a


keep = np.clip((Z - 0.85) / 0.3, 0, 1)  # the great vessels keep their crisp edges
D = D * keep + soften(soften(D, round(0.035 / V)), round(0.035 / V)) * (1 - keep)
BODY = D.copy()


# --- coronary arteries and veins, grown along the surface --------------------
def sample(p):
    f = (np.asarray(p) - LO) / V
    i = np.clip(np.floor(f).astype(int), 0, N - 2)
    t = f - i
    c = BODY[i[0] : i[0] + 2, i[1] : i[1] + 2, i[2] : i[2] + 2]
    c = c[0] * (1 - t[0]) + c[1] * t[0]
    c = c[0] * (1 - t[1]) + c[1] * t[1]
    return c[0] * (1 - t[2]) + c[1] * t[2]


def normal(p, e=0.02):
    g = np.array([sample(p + e * u) - sample(p - e * u) for u in np.eye(3)])
    return g / (np.linalg.norm(g) + 1e-9)


def settle(p):
    for _ in range(4):
        p = p - 0.8 * sample(p) * normal(p)
    return p


def on_surface(pts, n=10):
    return np.array([settle(q[:3]) for q in spline([(*p, 0) for p in pts], n)])


LAID = []


def lay(path, r0, r1):
    if len(path) < 3:
        return
    LAID.append(path)
    r = np.linspace(r0, r1, len(path))[:, None]
    q = np.hstack([path, r])
    m = r0 + 0.06
    for i in range(0, len(q) - 1, 6):  # short runs keep the boxes small
        run = q[i : i + 7]
        s, X, Y, Z = region(run[:, :3].min(0) - m, run[:, :3].max(0) + m)
        D[s] = smin(D[s], polyline_sdf(run, X, Y, Z).astype(np.float32), 0.022)


def twig(p, d, length, r, depth):
    path, step, bend = [p], 0.03, rng.normal(0, 1)
    others = np.vstack(LAID)
    others = others[np.linalg.norm(others - p, axis=1) > 0.13]
    for i in range(int(length / step)):
        n = normal(p)
        bend = 0.86 * bend + 0.5 * rng.normal()
        d = d + 0.11 * bend * np.cross(n, d) + 0.035 * np.array([0.3, 0, -1.0])  # drifts towards the tip of the heart
        d -= n * (d @ n)
        d /= np.linalg.norm(d)
        p = settle(p + step * d)
        if p[2] > 0.62 or (i > 2 and len(others) and np.linalg.norm(others - p, axis=1).min() < 0.075):
            break
        path.append(p)
        if depth and i > 3 and i % 5 == 4:
            a = np.radians(rng.uniform(32, 58)) * rng.choice([-1, 1])
            twig(p, d * np.cos(a) + np.cross(normal(p), d) * np.sin(a), length * rng.uniform(0.35, 0.6), r * 0.62, depth - 1)
    lay(np.array(path), r, r * 0.30)


def artery(pts, r0, r1, every=9, length=0.62, sides=(-1, 1), depth=1):
    path = on_surface(pts)
    lay(path, r0, r1)
    for j, i in enumerate(range(6, len(path) - 4, every)):
        d = path[i + 1] - path[i]
        d /= np.linalg.norm(d)
        a = np.radians(rng.uniform(38, 60)) * sides[j % len(sides)]
        r = (r0 + (r1 - r0) * i / len(path)) * 0.68
        twig(path[i], d * np.cos(a) + np.cross(normal(path[i]), d) * np.sin(a), length * rng.uniform(0.75, 1.2), r, depth)


artery([(0.42, -0.50, 0.60), (0.37, -0.72, 0.30), (0.40, -0.74, -0.10), (0.52, -0.66, -0.50), (0.62, -0.45, -0.95), (0.60, -0.10, -1.22)], 0.056, 0.022, every=6, length=0.75, depth=2)
artery([(-0.20, -0.62, 0.52), (-0.44, -0.62, 0.24), (-0.52, -0.52, -0.06), (-0.42, -0.42, -0.34), (-0.16, -0.10, -0.62)], 0.054, 0.026, every=6, length=0.8, sides=(1, 1, -1), depth=2)
artery([(0.56, -0.52, 0.50), (0.86, -0.26, 0.40), (1.00, 0.10, 0.32), (0.86, 0.50, 0.24)], 0.044, 0.028, every=6, length=1.15, sides=(-1,), depth=2)
artery([(0.20, 0.72, 0.10), (0.30, 0.66, -0.30), (0.46, 0.42, -0.75), (0.56, 0.12, -1.10)], 0.044, 0.020, every=7, length=0.7, depth=2)
artery([(-0.30, -0.66, 0.36), (0.00, -0.80, 0.22), (0.18, -0.80, 0.06)], 0.030, 0.012, every=5, length=0.4, depth=1)

for e, u, r in HOLES:
    p = np.array([[*(e - 0.20 * u), r * 0.5], [*(e - 0.05 * u), r * 0.72], [*(e + 0.12 * u), r * 0.74]])
    s, X, Y, Z = region(p[:, :3].min(0) - 0.3, p[:, :3].max(0) + 0.3)
    D[s] = np.maximum(D[s], -polyline_sdf(p, X, Y, Z).astype(np.float32))

g = vdb.FloatGrid(1.0)
g.copyFromArray(D)
verts, quads = g.convertToQuads(0.0)
verts = verts * V + LO
np.savez(sys.argv[1], verts=verts.astype(np.float32), quads=quads.astype(np.int32))
