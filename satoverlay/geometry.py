"""Placing the trails overlay (stack geometry) onto a finished image.

Coordinates: transforms map *array* coordinates (x = column, y = row, pixel centres at
integers) of the overlay into array coordinates of the finished image, as a 2x3 affine matrix
A:  [x2, y2] = A[:, :2] @ [x1, y1] + A[:, 2].

Auto placement, best available first:
  astrometric  both have a plate solution (PixInsight AstrometricSolution control points, or
               FITS TAN WCS keywords) -> exact mapping incl. crop / rotation / flip / rescale
  scale        both have a pixel scale (XPIXSZ*binning/FOCALLEN, or from the solution)
               -> rescale, centres aligned
  centre       same scale assumed, centres aligned (e.g. a centred crop)
"""
import numpy as np
from scipy import ndimage as ndi

MODES = {
    'auto': 'Auto (best available)',
    'astrometric': 'Plate solution',
    'scale': 'Pixel scale, centred',
    'centre': 'Same scale, centred',
    'none': 'None (top-left corners)',
}


# ---- metadata helpers ----------------------------------------------------------------------
def _f(v):
    try:
        return float(str(v).strip().strip("'"))
    except (TypeError, ValueError):
        return None


def kw(meta, name):
    """FITS keyword value (str) from a meta dict, or None."""
    return (meta or {}).get('keywords', {}).get(name)


def pixscale(meta):
    """arcsec/px or None."""
    if not meta:
        return None
    if meta.get('pixscale'):
        return float(meta['pixscale'])
    px, fl = _f(kw(meta, 'XPIXSZ')), _f(kw(meta, 'FOCALLEN'))
    b = _f(kw(meta, 'XBINNING')) or 1.0
    if px and fl:
        return 206.264806 * px * b / fl
    for k in ('SCALE', 'PIXSCALE', 'SECPIX'):
        v = _f(kw(meta, k))
        if v:
            return v
    ast = astrometry(meta)
    if ast is not None:
        return _scale_from_points(*ast)
    return None


def _tan_project(ra, dec, ra0, dec0):
    """Gnomonic projection (degrees in, standard coordinates in degrees out)."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / c
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.degrees(xi), np.degrees(eta)


def _tan_deproject(xi, eta, ra0, dec0):
    xi, eta, ra0, dec0 = np.radians(xi), np.radians(eta), np.radians(ra0), np.radians(dec0)
    rho = np.hypot(xi, eta)
    cc = np.arctan(rho)
    with np.errstate(invalid='ignore', divide='ignore'):
        dec = np.arcsin(np.cos(cc) * np.sin(dec0) + np.where(rho > 0, eta * np.sin(cc) * np.cos(dec0) / rho, 0))
        ra = ra0 + np.arctan2(xi * np.sin(cc), rho * np.cos(dec0) * np.cos(cc) - eta * np.sin(dec0) * np.sin(cc))
    return np.degrees(ra) % 360, np.degrees(dec)


def _scale_from_points(img, sky):
    ra0, dec0 = np.mean(sky[:, 0]), np.mean(sky[:, 1])
    xi, eta = _tan_project(sky[:, 0], sky[:, 1], ra0, dec0)
    M, *_ = np.linalg.lstsq(np.c_[img, np.ones(len(img))], np.c_[xi, eta], rcond=None)
    return float(np.sqrt(abs(np.linalg.det(M[:2]))) * 3600)


def astrometry(meta):
    """(img Nx2 array coords, sky Nx2 deg) control points, or None."""
    if not meta:
        return None
    if meta.get('astrometry'):                           # saved in our overlay files
        a = meta['astrometry']
        img, sky = np.asarray(a['img'], float), np.asarray(a['sky'], float)
        if len(img) >= 6:
            return img, sky
    props = meta.get('props', {})
    pi_img = props.get('AstrometricSolution:ControlPoints:Image')
    pi_sky = props.get('AstrometricSolution:ControlPoints:Celestial')
    if pi_img is not None and pi_sky is not None:
        img = np.asarray(pi_img, float).reshape(-1, 2) - 0.5      # PixInsight: pixel centres at +0.5
        sky = np.asarray(pi_sky, float).reshape(-1, 2)
        if len(img) >= 6:
            return img, sky
    return _fits_wcs_points(meta)


def _fits_wcs_points(meta):
    """Synthesise control points from FITS TAN WCS keywords (CRVAL/CRPIX + CD or CDELT/PC/CROTA)."""
    k = lambda n: _f(kw(meta, n))
    if k('CRVAL1') is None or k('CRPIX1') is None or not meta.get('shape'):
        return None
    ctype = str(kw(meta, 'CTYPE1') or 'RA---TAN')
    if 'TAN' not in ctype.upper() and 'RA' not in ctype.upper():
        return None
    if k('CD1_1') is not None:
        CD = np.array([[k('CD1_1'), k('CD1_2') or 0.0], [k('CD2_1') or 0.0, k('CD2_2')]])
    elif k('CDELT1') is not None:
        c1, c2 = k('CDELT1'), k('CDELT2')
        if k('PC1_1') is not None:
            PC = np.array([[k('PC1_1'), k('PC1_2') or 0.0], [k('PC2_1') or 0.0, k('PC2_2')]])
        else:
            r = np.radians(k('CROTA2') or 0.0)
            PC = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        CD = np.diag([c1, c2]) @ PC
    else:
        return None
    H, W = meta['shape']
    xs, ys = np.meshgrid(np.linspace(0, W - 1, 12), np.linspace(0, H - 1, 12))
    xs, ys = xs.ravel(), ys.ravel()
    # FITS pixel indices follow storage order; our arrays may be row-flipped relative to it
    stored_row = (H - 1 - ys) if meta.get('flipped') else ys
    du, dv = xs + 1 - k('CRPIX1'), stored_row + 1 - k('CRPIX2')
    # SIP distortion (astrometry.net / TAN-SIP): u' = u + sum A_p_q u^p v^q, same for v with B
    if '-SIP' in ctype.upper() or k('A_ORDER') is not None:
        au, bv = du.copy(), dv.copy()
        for P_, Q_ in ((p_, q_) for p_ in range(10) for q_ in range(10) if 2 <= p_ + q_ <= 9):
            a_c, b_c = k(f'A_{P_}_{Q_}'), k(f'B_{P_}_{Q_}')
            if a_c:
                au = au + a_c * du ** P_ * dv ** Q_
            if b_c:
                bv = bv + b_c * du ** P_ * dv ** Q_
        du, dv = au, bv
    u, v = CD @ np.vstack([du, dv])
    ra, dec = _tan_deproject(u, v, k('CRVAL1'), k('CRVAL2'))
    return np.c_[xs, ys], np.c_[ra, dec]


# ---- fitting ---------------------------------------------------------------------------------
def _poly_terms(x, y, order):
    return np.stack([x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)], -1)


def _fit_poly(src, dst, order):
    """Least-squares polynomial map src(Nx2) -> dst(Nx2); returns callable."""
    mu = src.mean(0); sd = src.std(0) + 1e-12
    s = (src - mu) / sd
    order = min(order, max(1, int(np.sqrt(len(src))) - 2))
    T = _poly_terms(s[:, 0], s[:, 1], order)
    C, *_ = np.linalg.lstsq(T, dst, rcond=None)
    return lambda p: _poly_terms((p[:, 0] - mu[0]) / sd[0], (p[:, 1] - mu[1]) / sd[1], order) @ C


def fit_affine(src, dst):
    M, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)
    A = M.T                                              # 2x3
    res = np.c_[src, np.ones(len(src))] @ M - dst
    return A, float(np.sqrt((res ** 2).sum(1).mean()))


def astrometric_affine(ov_meta, ov_shape, im_meta, im_shape):
    """Affine overlay->image from both plate solutions. Returns (A, rms_px) or None."""
    a1, a2 = astrometry(ov_meta), astrometry(im_meta)
    if a1 is None or a2 is None:
        return None
    (i1, s1), (i2, s2) = a1, a2
    ra0, dec0 = np.mean(s1[:, 0]), np.mean(s1[:, 1])
    p1 = np.c_[_tan_project(s1[:, 0], s1[:, 1], ra0, dec0)]
    p2 = np.c_[_tan_project(s2[:, 0], s2[:, 1], ra0, dec0)]
    img1_to_plane = _fit_poly(i1, p1, 3)
    plane_to_img2 = _fit_poly(p2, i2, 3)
    H1, W1 = ov_shape; H2, W2 = im_shape
    gx, gy = np.meshgrid(np.linspace(0, W1 - 1, 24), np.linspace(0, H1 - 1, 24))
    g1 = np.c_[gx.ravel(), gy.ravel()]
    g2 = plane_to_img2(img1_to_plane(g1))
    inside = (g2[:, 0] > -0.05 * W2) & (g2[:, 0] < 1.05 * W2) & (g2[:, 1] > -0.05 * H2) & (g2[:, 1] < 1.05 * H2)
    if inside.sum() >= 12:
        g1, g2 = g1[inside], g2[inside]
    return fit_affine(g1, g2)


def _centre_affine(ov_shape, im_shape, s=1.0):
    H1, W1 = ov_shape; H2, W2 = im_shape
    c1 = np.array([(W1 - 1) / 2, (H1 - 1) / 2]); c2 = np.array([(W2 - 1) / 2, (H2 - 1) / 2])
    A = np.zeros((2, 3)); A[:, :2] = np.eye(2) * s; A[:, 2] = c2 - s * c1
    return A


def auto_transform(ov_meta, ov_shape, im_meta, im_shape, mode='auto'):
    """Returns (A 2x3, method key, human-readable detail)."""
    if mode in ('auto', 'astrometric'):
        r = astrometric_affine(ov_meta, ov_shape, im_meta, im_shape)
        if r is not None:
            A, rms = r
            sc = np.sqrt(abs(np.linalg.det(A[:, :2])))
            flip = np.linalg.det(A[:, :2]) < 0
            rot = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
            return A, 'astrometric', (f'Plate solutions in both files: scale ×{sc:.3f}, rotation {rot:.1f}°'
                                      f'{", mirrored" if flip else ""}, fit {rms:.2f} px')
        if mode == 'astrometric':
            mode = 'auto'
            note = 'No plate solution in both files; '
        else:
            note = ''
    else:
        note = ''
    if mode in ('auto', 'scale'):
        p1, p2 = pixscale(ov_meta), pixscale(im_meta)
        if p1 and p2:
            s = p1 / p2
            return _centre_affine(ov_shape, im_shape, s), 'scale', (
                note + f'Pixel scale {p1:.3f}″ → {p2:.3f}″/px (×{s:.3f}), centres aligned')
        if mode == 'scale':
            note += 'No pixel scale in both files; '
    if mode == 'none':
        return np.array([[1.0, 0, 0], [0, 1.0, 0]]), 'none', 'Top-left corners aligned, no scaling'
    same = tuple(ov_shape) == tuple(im_shape)
    return _centre_affine(ov_shape, im_shape), 'centre', (
        note + ('Same size: placed 1:1' if same else 'Same scale assumed, centres aligned'))


def user_adjust(A, im_shape, rot90=0, mirror_h=False, mirror_v=False, fine_deg=0.0, scale_pct=100.0,
                dx=0.0, dy=0.0):
    """Apply manual corrections in the finished image's frame, about its centre:
    orientation (k*90 deg clockwise + mirrors, e.g. the image was flipped in processing),
    fine rotation (deg, clockwise), scale, then x/y offset in pixels."""
    H, W = im_shape
    c = np.array([(W - 1) / 2, (H - 1) / 2])
    # order matches the UI wording "the image was rotated ..., then mirrored ...":
    # rotation first, mirrors applied after it
    t = np.radians(90 * (rot90 % 4) + fine_deg)       # clockwise on screen (y down)
    M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    if mirror_h:
        M = np.diag([-1.0, 1.0]) @ M
    if mirror_v:
        M = np.diag([1.0, -1.0]) @ M
    M = (scale_pct / 100.0) * M
    L = A[:, :2]; t0 = A[:, 2]
    L2 = M @ L
    t2 = M @ (t0 - c) + c + np.array([dx, dy])
    return np.c_[L2, t2]


def warp(overlay, A, out_shape, order=1):
    """Resample a 2-D overlay into the finished image's frame."""
    L = A[:, :2]; t = A[:, 2]
    Li = np.linalg.inv(L)
    # ndimage works in (row, col): input = Minv @ output + off
    P = np.array([[0, 1], [1, 0]])                       # swap x,y <-> row,col
    Mi = P @ Li @ P
    off = P @ (-Li @ t)
    return ndi.affine_transform(overlay, Mi, offset=off, output_shape=tuple(out_shape), order=order,
                                mode='constant', cval=0.0, prefilter=False)
