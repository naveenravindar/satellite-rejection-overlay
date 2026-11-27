"""Linear-add (Photoshop "Linear Dodge (Add)") the trails overlay onto a finished image."""
import numpy as np

from . import geometry as G

DEFAULT_ADJUST = dict(rot90=0, mirror_h=False, mirror_v=False, fine_deg=0.0, scale_pct=100.0, dx=0.0, dy=0.0)


def placement(ov_shape, ov_geo, im_shape, im_meta, mode='auto', adjust=None):
    """-> (A 2x3 overlay->image array coords, method, detail)."""
    A, method, detail = G.auto_transform(ov_geo, ov_shape, im_meta, im_shape, mode)
    a = dict(DEFAULT_ADJUST, **(adjust or {}))
    A = G.user_adjust(A, im_shape, **a)
    return A, method, detail


def add(image, ov_warped, opacity=1.0, color=(1.0, 1.0, 1.0)):
    """result = image + opacity * colour * trails, clipped (Linear Dodge (Add))."""
    c = np.asarray(color, np.float32).reshape(1, 1, 3) * float(opacity)
    return np.clip(image + ov_warped[..., None] * c, 0, 1).astype(np.float32)


def composite(image, overlay, A, opacity=1.0, color=(1.0, 1.0, 1.0)):
    return add(image, G.warp(overlay, A, image.shape[:2]), opacity, color)


# ---- fast preview at reduced resolution ------------------------------------------------------
def block_mean(a, k):
    if k <= 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).mean(axis=(1, 3))


def pyr_down(a, q):
    """Shrink by q (power of 2) with a mean/max blend so thin trails stay continuous."""
    while q > 1:
        h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
        b = a[:h, :w].reshape(h // 2, 2, w // 2, 2)
        a = 0.5 * b.mean(axis=(1, 3)) + 0.5 * b.max(axis=(1, 3))
        q //= 2
    return a


def rescale_affine(A, q_in, k_out):
    """A maps full-res overlay -> full-res image. Return the map from an overlay shrunk by q_in
    to an image shrunk by k_out (block-mean centres: x_full = q*x + (q-1)/2)."""
    S_in = np.array([[q_in, 0, (q_in - 1) / 2], [0, q_in, (q_in - 1) / 2], [0, 0, 1]])
    S_out = np.array([[1 / k_out, 0, -(k_out - 1) / (2 * k_out)], [0, 1 / k_out, -(k_out - 1) / (2 * k_out)], [0, 0, 1]])
    A3 = np.vstack([A, [0, 0, 1]])
    return (S_out @ A3 @ S_in)[:2]


class PreviewCache:
    """Holds shrunken copies so the live preview stays fast while sliders move."""

    def __init__(self, image, overlay, max_side=1600):
        H, W = image.shape[:2]
        self.k = max(1, int(np.ceil(max(H, W) / max_side)))
        self.img = block_mean(image, self.k)
        q = 1
        while q * 2 <= self.k:
            q *= 2
        self.q = q
        self.ov = pyr_down(overlay, q)

    def render(self, A_full, opacity, color):
        A = rescale_affine(A_full, self.q, self.k)
        return add(self.img, G.warp(self.ov, A, self.img.shape[:2]), opacity, color)
