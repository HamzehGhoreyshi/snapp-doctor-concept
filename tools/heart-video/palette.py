"""The brain's own colours, dark to bright, in three height zones, and the spread of the heart's facing values.

palette.py clip.mp4 render_dir
"""
import sys

import numpy as np
import OpenImageIO as oiio
from head import decode, spread

clip, hearts = sys.argv[1:3]
v = []
for n in range(112, 238, 6):
    a = oiio.ImageBuf(f'{hearts}/h_{n:03d}.exr').get_pixels(oiio.FLOAT)
    v.append(a[..., 0][a[..., 3] > 0.98][::7])
v = np.sort(np.concatenate(v))
np.save(f'{hearts}/ranks.npy', v[np.linspace(0, len(v) - 1, 256).astype(int)])
zones = [[], [], []]
for f in (*list(decode(clip, 60, 90))[::10], *list(decode(clip, 180, 200))[::10]):
    f = f[176:560, 740:1250].astype(np.float32)
    m = ((f[..., 0] - f[..., 1] > 55) & (f[..., 1] < 125)).astype(np.uint8)
    m = spread(spread(spread(m, 3, np.maximum), 3, np.minimum), 11, np.minimum).astype(bool)  # inside only: the rim is pinkish
    for z in range(3):
        zones[z].append(f[z * 128 : (z + 1) * 128][m[z * 128 : (z + 1) * 128]])
ramps = []
for z in zones:
    z = np.concatenate(z)
    z = z[np.argsort(z @ [0.45, 0.35, 0.2])]
    ramps.append([c.mean(0) for c in np.array_split(z, 32)])
np.save(f'{hearts}/ramps.npy', np.array(ramps, np.float32))
print(np.array(ramps)[:, ::10].astype(int).tolist())
