"""Satellite trail extraction from a linear rejection map.

Pipeline (see CLAUDE.md for the reasoning):
  1. 4x4 block-mean downsample, coarse median background, local robust sigma -> z-score map.
     The nebula plateau is removed here, so trails crossing it stay detectable.
  2. Oriented line filter at 1 deg steps: min over 4 quarter-segment means (a star only lights
     up one quarter, so stars are suppressed). Best angle kept per pixel.
  3. Iterative Hough on strong pixels, each voting only near its own orientation.
  4. Per candidate (in parallel threads): fit the line along its whole length (block centroids
     + robust straight-line fit), measure along-line intensity with running medians (kills star
     bumps), test significance against the identical statistic on parallel offset lines,
     find segments (gap bridging), measure the perpendicular profile.
  5. Sequentially, strongest first: drop geometric duplicates and lines whose signal is already
     explained by drawn trails, then draw from the measured profile and smoothed intensity.
Output is in the input's units (rejection fraction above local background).
"""
import os
import numpy as np
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor


class Cancelled(Exception):
    pass


DEFAULTS = dict(
    detect_sigma=1.0,     # line-filter threshold (z units, after quarter-min)
    min_votes=30,         # Hough votes to accept a candidate line
    max_lines=600,
    real_sigma=3.0,       # along-line significance vs the offset-line null
    gap_px=500,           # bridge gaps up to this many full-res px in normal sky
    bright_gap_px=3000,   # ...but gaps running through a nebula region (anomalously bright or
                          # dark background, where a trail can't register) are bridged up to this
    min_seg_px=300,       # minimum trail segment length (full-res px)
)

F = 4                      # detection downsample factor
QL = 12                    # quarter length (ds px); full line filter = 4*QL
OFF = np.arange(-8, 8.01, 0.5)                 # perpendicular sample offsets (px)
TSCALE = 4000.0                                # trail curvature polynomial variable u = t / TSCALE
NULL_SHIFTS = (-19.0, -12.0, 12.0, 19.0)       # parallel null lines (cleanest one is used,
                                               # so dense bundles of trails still work)

# "Look" for the stretched PNG: fitted to the user's Photoshop edit of the prototype output
# (Orion30-rejected.png): gaussian blur sigma ~1.0 px, then this tone curve (RMSE 0.005).
LOOK_BLUR = 1.0
LOOK_X = np.linspace(0, 1, 21)
LOOK_Y = np.array([0.0, 0.0145, 0.0271, 0.0396, 0.051, 0.0608, 0.0733, 0.0898, 0.1145, 0.1408,
                   0.1725, 0.211, 0.2498, 0.3004, 0.3588, 0.4216, 0.4871, 0.551, 0.6067, 0.6549,
                   0.67])


def trail_points(rho, a, poly, t0, t1, n=9):
    """Points (x, y array coords) along a detected trail segment: base line (rho, a) plus the
    curvature polynomial, from t0 to t1."""
    t = np.linspace(float(t0), float(t1), n)
    r = rho + (np.polyval(poly, t / TSCALE) if poly is not None else 0.0)
    c, s_ = np.cos(a), np.sin(a)
    return np.c_[r * c - t * s_, r * s_ + t * c]


def _up(x, k, shape):
    y = ndi.zoom(x, k, order=1, grid_mode=True, mode='nearest')
    y = y[:shape[0], :shape[1]]
    return np.pad(y, ((0, shape[0] - y.shape[0]), (0, shape[1] - y.shape[1])), mode='edge')


def _block_mean(a, k):
    h, w = a.shape[0] // k, a.shape[1] // k
    return a[:h * k, :w * k].reshape(h, k, w, k).mean(axis=(1, 3))


def extract_trails(img, params=None, progress=None, cancel=None):
    """img: (H, W) float32 linear rejection map. Returns (trails float32 (H, W), info dict)."""
    p = dict(DEFAULTS, **(params or {}))
    prog = progress or (lambda frac, msg: None)

    def check():
        if cancel is not None and cancel():
            raise Cancelled()

    H, W = img.shape
    nthreads = max(1, (os.cpu_count() or 2))

    # ---- 1. background + noise normalisation ---------------------------------------------
    prog(0.02, 'Normalising background')
    q = _block_mean(img, F)
    h, w = q.shape
    bg_q = _up(ndi.median_filter(_block_mean(q, 2), 7), 2, q.shape)
    r = q - bg_q
    # Nebula regions where trails can't register reliably, so long gaps there are bridged:
    #  - bright plateau (> 1.75x frame median): e.g. M42 core in a separately saved rejection map
    #  - dark hole (< 1/1.75x): e.g. the nebula in maps embedded in WBPP masters (bright subs ->
    #    noisier -> sigma clipping rejects less, trails fade out there)
    # Large connected regions only (dense trail bundles / single stars don't count), dilated.
    sbg = ndi.gaussian_filter(bg_q, 8)
    med_bg = float(np.median(sbg))
    bright = (sbg > 1.75 * med_bg) | (sbg < med_bg / 1.75)
    lab, nlab = ndi.label(bright)
    if nlab:
        sizes = ndi.sum(bright, lab, np.arange(1, nlab + 1))
        keep = np.zeros(nlab + 1, bool); keep[1:] = sizes > 2000
        bright = ndi.binary_dilation(keep[lab], iterations=10)
    s = _up(1.4826 * ndi.median_filter(np.abs(r[::4, ::4]), 15), 4, q.shape)
    s = np.maximum(s, max(float(np.median(s)) * 0.2, 1e-12))
    z = np.clip(r / s, -3, 6).astype(np.float32)
    check()

    # ---- 2. oriented line filter --------------------------------------------------------
    prog(0.05, 'Line filter')
    P = 2 * QL + 2
    zp = np.pad(z, P)

    def line_filter(ang):
        c, sn = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        out = None
        for qi in range(4):
            acc = np.zeros_like(z)
            for k in range((qi - 2) * QL, (qi - 1) * QL):
                dx = int(round(k * c)); dy = int(round(k * sn))
                acc += zp[P + dy:P + dy + h, P + dx:P + dx + w]
            out = acc if out is None else np.minimum(out, acc)
        return out / QL

    angs = np.arange(0, 180, 1.0)
    best = np.full((h, w), -np.inf, np.float32)
    bang = np.zeros((h, w), np.int16)
    with ThreadPoolExecutor(nthreads) as ex:
        for i, res in enumerate(ex.map(line_filter, angs)):
            m = res > best
            best[m] = res[m]; bang[m] = i
            if i % 15 == 0:
                check(); prog(0.05 + 0.10 * i / len(angs), 'Line filter')

    # ---- 3. orientation-restricted iterative Hough ---------------------------------------
    prog(0.16, 'Finding lines')
    ys, xs = np.nonzero(best > p['detect_sigma'])
    wts = np.minimum(best[ys, xs], 4.0)
    pang = bang[ys, xs].astype(np.float64)
    TS = 0.1
    NT = int(round(180 / TS))
    thetas = np.deg2rad(np.arange(NT) * TS)
    ct, st = np.cos(thetas), np.sin(thetas)
    D = int(np.ceil(np.hypot(h, w))) + 2
    base = (np.rint(((pang + 90.0) % 180.0) / TS)).astype(np.int64)
    WIN = np.arange(-25, 26)                    # +-2.5 deg around each pixel's own orientation
    A = np.zeros((2 * D + 1) * NT, np.float64)

    def vote(sel, sign):
        idx_all = np.nonzero(sel)[0]
        for i0 in range(0, len(idx_all), 20000):
            ii = idx_all[i0:i0 + 20000]
            ti = (base[ii, None] + WIN) % NT
            rr = np.rint(xs[ii, None] * ct[ti] + ys[ii, None] * st[ti]).astype(np.int64) + D
            A[:] += np.bincount((rr * NT + ti).ravel(), weights=sign * np.repeat(wts[ii], len(WIN)),
                                minlength=A.size)

    alive = np.ones(len(xs), bool)
    vote(alive, 1.0)
    check()
    cands = []
    while len(cands) < p['max_lines']:
        j = int(A.argmax())
        if A[j] < p['min_votes']:
            break
        ri, ti = divmod(j, NT)
        d = xs * ct[ti] + ys * st[ti] - (ri - D)
        sel = alive & (np.abs(d) <= 1.5)
        alive &= ~sel
        if sel.any():
            vote(sel, -1.0)
        A[j] = 0
        if sel.sum() < 20:
            continue
        # weighted least-squares line through the inliers (full-res coords)
        X = xs[sel] * F + (F - 1) / 2.0; Y = ys[sel] * F + (F - 1) / 2.0; Wt = wts[sel]
        mx, my = np.average(X, weights=Wt), np.average(Y, weights=Wt)
        cxx = np.average((X - mx) ** 2, weights=Wt); cyy = np.average((Y - my) ** 2, weights=Wt)
        cxy = np.average((X - mx) * (Y - my), weights=Wt)
        _, evec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
        nx, ny = evec[:, 0]                        # normal = smallest-variance direction
        a = float(np.arctan2(ny, nx))
        cands.append((float(Wt.sum()), mx * np.cos(a) + my * np.sin(a), a))
        if len(cands) % 25 == 0:
            check(); prog(0.16 + 0.06 * min(1, len(cands) / 300), f'Finding lines ({len(cands)})')
    cands.sort(key=lambda c: -c[0])
    del best, bang, z, zp, A

    # ---- 4. full-res measurement (parallel) ---------------------------------------------
    rf = img - _up(bg_q, F, (H, W))
    LL = int(np.hypot(H, W)) + 10
    tt_all = np.arange(-LL, LL, 1.0)
    ci = len(OFF) // 2
    left = (OFF <= -5); right = (OFF >= 5)


    def offs(poly, tt):
        return np.polyval(poly, tt / TSCALE) if poly is not None else 0.0

    def pos(rho, a, poly, tt, o=0.0):
        """Points on the (possibly gently curved) trail: base line + polynomial offset."""
        c, s_ = np.cos(a), np.sin(a)
        r = rho + offs(poly, tt) + o
        return r * c - tt * s_, r * s_ + tt * c

    def sample(rho, a, step=1, poly=None):
        tt = tt_all[::step]
        X, Y = pos(rho, a, poly, tt)
        ok = (X >= 1) & (X < W - 2) & (Y >= 1) & (Y < H - 2)
        tt = tt[ok]
        return tt, sample_fixed(rho, a, tt, poly)

    def sample_fixed(rho, a, tt, poly=None):
        c, s_ = np.cos(a), np.sin(a)
        X, Y = pos(rho, a, poly, tt)
        PX = X[None] + OFF[:, None] * c; PY = Y[None] + OFF[:, None] * s_
        return ndi.map_coordinates(rf, [PY.ravel(), PX.ravel()], order=1, mode='nearest').reshape(PX.shape)

    def along(Pv, step=1):
        k = max(3, 9 // step) | 1
        m = max(5, 61 // step) | 1
        return ndi.median_filter(ndi.uniform_filter1d(Pv, k, axis=1, mode='nearest'), size=(1, m), mode='nearest')

    def floor_of(Pm):
        """Background under the trail: the lower of the two side medians, so a neighbouring
        trail on one side can't raise it."""
        return np.minimum(np.median(Pm[left], axis=0), np.median(Pm[right], axis=0))

    def stat(Pm):
        return ndi.median_filter(Pm[ci - 1:ci + 2].max(axis=0) - floor_of(Pm), 151, mode='nearest')

    def block_offsets(rho, a, poly, win):
        """Per-block sub-pixel position of the trail relative to the current model."""
        tt, Pv = sample(rho, a, step=2, poly=poly)
        if len(tt) < 100:
            return None
        Pm = along(Pv, step=2)
        floor = floor_of(Pm)
        B = int(np.clip(len(tt) // 4, 25, 100))       # block = 50..200 px (short corner trails too)
        nb = len(tt) // B
        if nb < 3:
            return None
        cand = np.abs(OFF) <= win
        refrow = Pm[2]
        noise = 1.4826 * np.median(np.abs(refrow - np.median(refrow))) / np.sqrt(B / 15) + 1e-12
        ts, ds, ws = [], [], []
        for b in range(nb):
            sl = slice(b * B, (b + 1) * B)
            prof = np.median(Pm[:, sl], axis=1) - np.median(floor[sl])
            k = int(np.argmax(np.where(cand, prof, -np.inf)))
            hgt = prof[k]
            if hgt < 4 * noise or k == 0 or k == len(OFF) - 1:
                continue
            y0, y1, y2 = prof[k - 1], prof[k], prof[k + 1]
            den = (y0 - 2 * y1 + y2)
            sub = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            ts.append(tt[sl].mean()); ds.append(OFF[k] + np.clip(sub, -0.5, 0.5) * 0.5); ws.append(hgt)
        return np.array(ts), np.array(ds), np.array(ws), (len(tt) * 2.0)

    def robust_polyfit(ts, ds, ws, deg):
        keep = np.ones(len(ts), bool)
        coef = None
        for _ in range(4):
            if keep.sum() < deg + 2:
                break
            coef = np.polyfit(ts[keep] / TSCALE, ds[keep], deg, w=ws[keep])
            res = np.abs(ds - np.polyval(coef, ts / TSCALE))
            keep = res < max(1.0, 2.5 * np.median(res[keep]))
        return coef

    def refine(rho, a):
        """Fit the trail along its whole length. Stage 1: straight line (block centroids +
        robust line fit). Stage 2: gentle curvature (lens/registration distortion bows long
        trails by several px), as a low-order polynomial offset from that line."""
        for it in range(3):
            r = block_offsets(rho, a, None, 4.0 if it == 0 else 2.0)
            if r is None or len(r[0]) < 3:
                if it == 0:
                    return None
                break
            ts, ds, ws, _ = r
            coef = robust_polyfit(ts, ds, ws, 1)
            if coef is None:
                break
            d1, d0 = coef[0] / TSCALE, coef[1]
            phi = -np.arctan(d1)
            rho = (rho + d0) * np.cos(phi); a = a + phi
            if abs(d0) < 0.1 and abs(d1) * 3000 < 0.1:
                break
        poly = None
        for it in range(4):
            r = block_offsets(rho, a, poly, 4.0 if it < 2 else 3.0)
            if r is None:
                break
            ts, ds, ws, length = r
            deg = 3 if length > 3000 else (2 if length > 1500 else 1)
            if len(ts) < deg + 3:
                break
            total = ds + (offs(poly, ts) if poly is not None else 0.0)
            coef = robust_polyfit(ts, total, ws, deg)
            if coef is None:
                break
            tspan = np.linspace(ts.min(), ts.max(), 50)
            if np.abs(np.polyval(coef, tspan / TSCALE)).max() > 30:   # implausible bend
                break
            change = np.abs(np.polyval(coef, tspan / TSCALE) - offs(poly, tspan)).max() if poly is not None \
                else np.abs(np.polyval(coef, tspan / TSCALE)).max()
            poly = coef
            if change < 0.2:
                break
        return rho, a, poly

    def measure(cand):
        _, rho, a = cand
        if cancel is not None and cancel():
            return None
        rr = refine(rho, a)
        if rr is None:
            return ('refine', rho, a)
        rho2, a2, poly = rr
        tt, Pv = sample(rho2, a2, poly=poly)
        if len(tt) < 200:
            return ('short', rho, a)
        Pm = along(Pv)
        floor = floor_of(Pm)
        I = stat(Pm)
        # Null: the IDENTICAL statistic on parallel offset curves (cleanest one) -> no bias.
        Iref = min((stat(along(sample_fixed(rho2 + sh, a2, tt, poly))) for sh in NULL_SHIFTS),
                   key=lambda x: float(np.median(x)))
        sig = 1.4826 * np.median(np.abs(Iref - np.median(Iref))) + 1e-12
        real = I > np.median(Iref) + p['real_sigma'] * sig
        if real.sum() < 0.75 * p['min_seg_px']:
            return ('notreal', rho, a)
        # which samples lie on a bright nebula plateau?
        Xs, Ys = pos(rho2, a2, poly, tt)
        inb = bright[np.clip((Ys // F).astype(int), 0, h - 1), np.clip((Xs // F).astype(int), 0, w - 1)]
        idx = np.nonzero(real)[0]
        segs = []; s0 = idx[0]; pv = idx[0]
        for i in idx[1:]:
            gap = i - pv
            if gap > p['gap_px'] and not (gap <= p['bright_gap_px'] and inb[pv:i].mean() >= 0.7):
                segs.append((s0, pv)); s0 = i
            pv = i
        segs.append((s0, pv))
        on = real | inb                      # plateau samples count as bridgeable, not as gaps
        segs = [g for g in segs if g[1] - g[0] >= p['min_seg_px']
                and on[g[0]:g[1] + 1].mean() > 0.35 and real[g[0]:g[1] + 1].sum() >= 0.75 * p['min_seg_px']]
        if not segs:
            return ('noseg', rho, a)
        # perpendicular profile, normalised; keep only the connected central lobe
        prof = np.median(Pm[:, real], axis=1) - np.median(floor[real])
        prof = np.clip(prof / max(prof[ci - 1:ci + 2].max(), 1e-12), 0, 1)
        prof[prof < 0.15] = 0
        lab, _ = ndi.label(prof > 0)
        if lab[ci] == 0:
            return ('lobe', rho, a)
        prof[lab != lab[ci]] = 0
        # brightness along the trail: a rejection-map trail is ~constant, so smooth heavily
        # (normalised convolution over the significant samples; gaps take the local level)
        lvl = float(np.median(I[real]))
        num = ndi.gaussian_filter1d(np.where(real, I, 0.0), 400, mode='nearest')
        den = ndi.gaussian_filter1d(real.astype(np.float64), 400, mode='nearest')
        Is = np.maximum(np.where(den > 1e-3, num / np.maximum(den, 1e-12), lvl), 0).astype(np.float32)
        return dict(rho=rho2, a=a2, poly=poly, tt=tt, real=real, segs=segs, prof=prof, Is=Is, lvl=lvl)

    n_c = len(cands)
    meas = [None] * n_c
    with ThreadPoolExecutor(nthreads) as ex:
        futs = [ex.submit(measure, c) for c in cands]
        for i, f in enumerate(futs):
            meas[i] = f.result()
            if i % 4 == 0:
                check(); prog(0.22 + 0.68 * (i + 1) / max(1, n_c), f'Measuring trails ({i + 1}/{n_c})')
    check()

    # ---- 5. sequential dedupe + drawing (strongest first) --------------------------------
    prog(0.92, 'Drawing trails')
    out = np.zeros((H, W), np.float32)
    coremask = np.zeros((H, W), bool)          # cores of trails already drawn (+2 px)
    kept = []; rejected = []
    for m in meas:
        if m is None:
            continue
        if isinstance(m, tuple):
            rejected.append((m[1], m[2], m[0])); continue
        rho2, a2, poly, tt, real, segs, prof, Is = (m['rho'], m['a'], m['poly'], m['tt'], m['real'],
                                                    m['segs'], m['prof'], m['Is'])
        c, s_ = np.cos(a2), np.sin(a2)
        onall = np.zeros(len(tt), bool)
        for g0, g1 in segs:
            onall[g0:g1 + 1] = True
        Xc, Yc = pos(rho2, a2, poly, tt[onall])
        # geometric duplicate of a kept trail? (distance to its curve)
        dup = False
        for kr, ka, _, _, kpoly in kept:
            if abs(np.sin(ka - a2)) < 0.02:
                kc, ks = np.cos(ka), np.sin(ka)
                tk = -Xc * ks + Yc * kc
                d = np.abs(Xc * kc + Yc * ks - (kr + offs(kpoly, tk)))
                if np.mean(d < 2.5) > 0.6:
                    dup = True; break
        if dup:
            rejected.append((rho2, a2, 'dup')); continue
        # signal already explained by drawn trails? (fans of near-duplicates)
        rsel = real[onall]
        rx = np.rint(Xc[rsel]).astype(int).clip(0, W - 1); ry = np.rint(Yc[rsel]).astype(int).clip(0, H - 1)
        if rx.size and coremask[ry, rx].mean() > 0.4:
            rejected.append((rho2, a2, 'explained')); continue
        core_off = OFF[prof >= 0.5]
        for g0, g1 in segs:
            Ig = Is[g0:g1 + 1]
            for sub in (0.0, 0.5):
                T = tt[g0:g1 + 1] + sub
                X, Y = pos(rho2, a2, poly, T)
                for oj, pv_ in enumerate(prof):
                    if pv_ == 0:
                        continue
                    px = np.rint(X + OFF[oj] * c).astype(int).clip(0, W - 1)
                    py = np.rint(Y + OFF[oj] * s_).astype(int).clip(0, H - 1)
                    np.maximum.at(out, (py, px), Ig * np.float32(pv_))
            T = tt[g0:g1 + 1]
            for o in np.arange(core_off.min() - 2, core_off.max() + 2.01, 1.0):
                X, Y = pos(rho2, a2, poly, T, o)
                coremask[np.rint(Y).astype(int).clip(0, H - 1), np.rint(X).astype(int).clip(0, W - 1)] = True
        kept.append((rho2, a2, m['lvl'], [(int(tt[g0]), int(tt[g1])) for g0, g1 in segs], poly))
    prog(0.97, f'{len(kept)} trails')
    return out, dict(candidates=n_c, trails=len(kept), lines=kept, rejected=rejected)


def finish(combined, look='curve', soft_sigma=1.6, cut=0.04):
    """Scale the combined trail image to [0, 1] (float32).

    Base (both outputs, as in the accepted prototype): 99.5th pct of trail pixels -> 1,
    soft edges max(v, gauss(v, 1.6)), 4% background cut, then a gaussian blur (sigma 1.0)
    for smooth trails.
    look='curve' (stretched PNG): + the user's tone curve, so bright trails stay bright and
    faint trails are visible but subdued. look='linear' (TIFF): no curve.
    """
    nz = combined[combined > 0]
    if nz.size == 0:
        return np.zeros_like(combined)
    v = np.clip(combined / np.percentile(nz, 99.5), 0, 1).astype(np.float32)
    if soft_sigma > 0:
        v = np.maximum(v, ndi.gaussian_filter(v, soft_sigma))
    v = np.clip((v - cut) / (1 - cut), 0, 1)
    if LOOK_BLUR > 0:
        v = ndi.gaussian_filter(v, LOOK_BLUR)
    if look == 'curve':
        v = np.interp(v, LOOK_X, LOOK_Y).astype(np.float32)
    return v.astype(np.float32)
