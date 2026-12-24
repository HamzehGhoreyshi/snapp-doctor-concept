"""Small picture helpers shared by the steps."""
import numpy as np
import OpenImageIO as oiio

W, H = 1920, 1080


def frames(work):
    return np.memmap(f'{work}/frames.rgb', np.uint8, 'r').reshape(-1, H, W, 3)


def read(path):
    return oiio.ImageBuf(path).get_pixels(oiio.FLOAT)


def save(path, img):
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    b = oiio.ImageBuf(oiio.ImageSpec(img.shape[1], img.shape[0], 3, oiio.UINT8))
    b.set_pixels(oiio.ROI(), img)
    b.write(path)


def box(a, r, axes=(0, 1)):
    """Box blur over 2r + 1 pixels."""
    if r < 1:
        return a
    for ax in axes:
        p = np.pad(a, [(r + 1, r) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge')
        c, n = np.cumsum(p, ax, dtype=np.float64), a.shape[ax]
        a = ((np.take(c, range(2 * r + 1, 2 * r + 1 + n), ax) - np.take(c, range(n), ax)) / (2 * r + 1)).astype(np.float32)
    return a


def grow(a, op=np.maximum):
    """The largest value (np.minimum: the smallest) among each pixel and its neighbours."""
    b = a.copy()
    b[1:], b[:-1] = op(b[1:], a[:-1]), op(b[:-1], a[1:])
    c = b.copy()
    c[:, 1:], c[:, :-1] = op(c[:, 1:], b[:, :-1]), op(c[:, :-1], b[:, 1:])
    return c


def rise(v, a, b):
    """0 below a, 1 above b, smooth in between."""
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def fill(img, ok):
    """Fills the unknown pixels smoothly from the known ones, coarse to fine."""
    if min(ok.shape) <= 6 or ok.all():
        return np.where(ok[..., None], img, img[ok].mean(0) if ok.any() else 0)
    h, w = ok.shape
    odd = ((0, h % 2), (0, w % 2))
    p, q = np.pad(img * ok[..., None], (*odd, (0, 0)), mode='edge'), np.pad(ok.astype(np.float32), odd, mode='edge')
    four = lambda a: a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]
    n = four(q)
    low = fill((four(p) / np.maximum(n, 1)[..., None]).astype(np.float32), n > 0)
    out = np.where(ok[..., None], img, np.repeat(np.repeat(low, 2, 0), 2, 1)[:h, :w])
    for _ in range(12):
        a = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode='edge')
        out = np.where(ok[..., None], img, (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4)
    return out.astype(np.float32)
