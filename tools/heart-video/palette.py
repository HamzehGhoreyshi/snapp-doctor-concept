"""The brain's own colours, dark to bright, in three height zones, and the spread of the heart's edge values.

palette.py work_dir
"""
import glob
import sys

import numpy as np

from pixels import frames, grow, read

WORK = sys.argv[1]
v = [a[..., 0][a[..., 3] > 0.98][::7] for a in map(read, sorted(glob.glob(f'{WORK}/h_*.exr'))[::6])]
v = np.sort(np.concatenate(v))
zones = [[], [], []]
for n in (60, 70, 80, 90, 180, 190, 200):
    f = frames(WORK)[n, 176:560, 740:1250].astype(np.float32)
    m = ((f[..., 0] - f[..., 1] > 55) & (f[..., 1] < 125)).astype(np.uint8)
    for op, times in ((np.maximum, 3), (np.minimum, 14)):  # inside only: the rim is pinkish
        for _ in range(times):
            m = grow(m, op)
    for z in range(3):
        s = slice(z * 128, (z + 1) * 128)
        zones[z].append(f[s][m[s].astype(bool)])
ramps = []
for z in map(np.concatenate, zones):
    z = z[np.argsort(z @ [0.45, 0.35, 0.2])]
    ramps.append([c.mean(0) for c in np.array_split(z, 32)])
np.savez(f'{WORK}/palette.npz', ramps=np.array(ramps, np.float32), ranks=v[np.linspace(0, len(v) - 1, 256).astype(int)])
