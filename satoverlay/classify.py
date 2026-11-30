"""Satellite classification from the polar angle (sky position angle) of each streak.

A satellite's direction across a fixed patch of sky is set by its orbit. For a circular orbit
of altitude h and inclination i, the point P where the line of sight meets the orbit shell has
geocentric declination d_p, and the orbit's heading there obeys  sin(A) = cos(i) / cos(d_p)
(A from north toward east; northbound or southbound pass). The streak direction relative to
the stars is the satellite velocity minus the observer's velocity (Earth rotation), projected
across the line of sight. So for every orbit class, the date range and the site give a set of
predicted position angles; each streak is matched against them.

Only times when the field was above the horizon, the sky was dark, and the satellite was
sunlit (outside Earth's shadow) are considered.
"""
import datetime as dt
import numpy as np

from . import geometry as G

R_E = 6378.137              # km
MU = 398600.4418            # km^3/s^2
OMEGA = 7.2921159e-5        # rad/s


def _shells(alts, incs):
    return [(float(h), float(i)) for h in np.atleast_1d(alts) for i in np.atleast_1d(incs)]


# orbit classes: (key, name, colour, shells [(altitude km, inclination deg)])
CLASSES = [
    ('starlink53', 'Starlink 53°', (90, 170, 255), _shells([540, 550, 560], [53.0, 53.2])),
    ('starlink43', 'Starlink 43°', (150, 130, 255), _shells([525, 535, 560], 43.0)),
    ('starlink70', 'Starlink 70°', (40, 210, 210), _shells(570, 70.0)),
    ('starlink97', 'Starlink polar 97.6°', (40, 150, 190), _shells(560, 97.6)),
    ('oneweb', 'OneWeb 87.9°', (255, 165, 50), _shells(1200, 87.9)),
    ('kuiper', 'Amazon Kuiper', (255, 110, 190), _shells([590, 610, 630], [33.0, 42.0, 51.9])),
    ('qianfan', 'Qianfan (G60) 89°', (235, 75, 75), _shells(1066, 89.0)),
    ('sso', 'Sun-synchronous / polar', (160, 230, 80), _shells([500, 700, 850], [97.4, 98.2, 98.8])),
    ('stations', 'Space stations (ISS, Tiangong)', (255, 225, 80), _shells([400, 420], [51.64, 41.47])),
    ('gnss', 'GNSS (GPS, Galileo, GLONASS, BeiDou)', (190, 140, 255),
     [(20200., 55.), (23222., 56.), (19100., 64.8), (21528., 55.)]),
    ('geo', 'Geostationary (station-kept)', (255, 255, 255), _shells(35786, [0.05, 0.3, 0.6, 1.0])),
    ('gso_incl', 'Inclined GSO (drifting)', (200, 200, 200), _shells(35786, np.arange(1.5, 15.01, 0.5))),
]
CLASS_INFO = {k: (name, col) for k, name, col, _ in CLASSES}

# Rough number of objects in each family (2026, order of magnitude), used only to pick the most
# likely class when several fit the angle equally well (e.g. Starlink 53 deg vs the ISS).
PRIOR = {'starlink53': 4200, 'starlink43': 2600, 'starlink70': 500, 'starlink97': 300, 'oneweb': 650,
         'kuiper': 400, 'qianfan': 100, 'sso': 2500, 'stations': 2, 'gnss': 130, 'geo': 550,
         'gso_incl': 250}
UNKNOWN = ('unknown', 'Unclassified', (120, 120, 120))


# ---- time, Sun, Earth rotation -----------------------------------------------------------------
def parse_utc(s):
    return dt.datetime.fromisoformat(str(s).strip().rstrip('Z')[:19])


def time_grid(start, end, step_min=4.0):
    """UTC datetimes start..end -> Julian dates (array)."""
    t0, t1 = parse_utc(start), parse_utc(end)
    if t1 < t0:
        t0, t1 = t1, t0
    n = max(2, int((t1 - t0).total_seconds() / 60 / step_min) + 1)
    jd0 = (t0 - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545.0
    span = (t1 - t0).total_seconds() / 86400
    return jd0 + np.linspace(0, span, n)


def gmst_rad(jd):
    return np.radians((280.46061837 + 360.98564736629 * (jd - 2451545.0)) % 360)


def sun_vector(jd):
    """Unit vector to the Sun (ECI, equatorial), low-precision almanac formula."""
    n = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], -1)


def _unit(ra_deg, dec_deg):
    ra, de = np.radians(ra_deg), np.radians(dec_deg)
    return np.array([np.cos(de) * np.cos(ra), np.cos(de) * np.sin(ra), np.sin(de)])


def observing_times(jd, lat, lon, ra, dec, min_alt=15.0, max_sun_alt=-10.0):
    """Times (JD) when the field was up and the sky dark at the site."""
    lst = gmst_rad(jd) + np.radians(lon)
    phi = np.radians(lat)
    u = _unit(ra, dec)
    H = lst - np.radians(ra)
    sin_alt = np.sin(phi) * u[2] + np.cos(phi) * np.cos(np.radians(dec)) * np.cos(H)
    s = sun_vector(jd)
    sun_dec = np.arcsin(s[:, 2]); sun_ra = np.arctan2(s[:, 1], s[:, 0])
    sin_sun = np.sin(phi) * np.sin(sun_dec) + np.cos(phi) * np.cos(sun_dec) * np.cos(lst - sun_ra)
    ok = (sin_alt > np.sin(np.radians(min_alt))) & (sin_sun < np.sin(np.radians(max_sun_alt)))
    return jd[ok]


# ---- predicted position angles -----------------------------------------------------------------
def predict_pa(ra, dec, jd, lat, lon, elev_m, shells):
    """Position angles (deg, 0..180, north through east) that satellites on `shells` would show
    crossing the sky point (ra, dec) at times jd. Vectorised over shells x times.
    Returns (pa array, shell index array) for every reachable, sunlit case."""
    if len(jd) == 0 or not shells:
        return np.zeros(0), np.zeros(0, int)
    u = _unit(ra, dec)
    phi = np.radians(lat)
    lst = gmst_rad(jd) + np.radians(lon)
    Ro = R_E + (elev_m or 0) / 1000.0
    O = Ro * np.stack([np.cos(phi) * np.cos(lst), np.cos(phi) * np.sin(lst), np.full_like(lst, np.sin(phi))], -1)
    vO = OMEGA * np.stack([-O[:, 1], O[:, 0], np.zeros(len(O))], -1)              # N x 3
    S = sun_vector(jd)
    N_sky = np.array([0.0, 0.0, 1.0]) - u[2] * u; N_sky /= np.linalg.norm(N_sky)
    E_sky = np.array([-u[1], u[0], 0.0]); E_sky /= np.linalg.norm(E_sky)
    sh = np.asarray(shells, float)                                                # K x 2
    rs = (R_E + sh[:, 0])[:, None]                                                # K x 1
    cos_i = np.cos(np.radians(sh[:, 1]))[:, None]
    b = (O @ u)[None, :]                                                           # 1 x N
    r = -b + np.sqrt(b * b - (Ro * Ro - rs * rs))                                  # K x N
    P = O[None] + r[..., None] * u                                                 # K x N x 3
    pn = P / rs[..., None]
    cos_dp = np.sqrt(np.maximum(1e-12, 1 - np.clip(pn[..., 2], -1, 1) ** 2))
    sinA = cos_i / cos_dp
    Ps = np.einsum('knj,nj->kn', P, S)
    lit = (Ps > 0) | (np.linalg.norm(P - Ps[..., None] * S[None], axis=-1) > R_E)
    ok = (np.abs(sinA) <= 1.0) & lit
    if not ok.any():
        return np.zeros(0), np.zeros(0, int)
    kk, nn_ = np.nonzero(ok)
    pn, sinA, vO_ok = pn[kk, nn_], sinA[kk, nn_], vO[nn_]
    v = np.sqrt(MU / rs[kk, 0])
    ee = np.stack([-pn[:, 1], pn[:, 0], np.zeros(len(pn))], -1)
    ee /= np.maximum(np.linalg.norm(ee, axis=1, keepdims=True), 1e-12)
    no = np.cross(pn, ee)
    cosA = np.sqrt(np.maximum(0, 1 - sinA ** 2))
    pas, idx = [], []
    for sgn in (1.0, -1.0):                                   # northbound / southbound pass
        d = (sgn * cosA)[:, None] * no + sinA[:, None] * ee
        w = v[:, None] * d - vO_ok
        w = w - (w @ u)[:, None] * u
        pas.append(np.degrees(np.arctan2(w @ E_sky, w @ N_sky)) % 180.0)
        idx.append(kk)
    return np.concatenate(pas), np.concatenate(idx)


def _angdiff(a, b):
    """Axial difference (deg) between position angles, 0..90."""
    d = np.abs((np.asarray(a) - b + 90.0) % 180.0 - 90.0)
    return d


# ---- measuring the streaks -----------------------------------------------------------------
class SkyMapper:
    """Image (array coords) -> RA/Dec, from plate-solve control points."""

    def __init__(self, geo):
        ast = G.astrometry(geo)
        if ast is None:
            raise ValueError('no plate solution')
        img, sky = ast
        self.ra0, self.dec0 = float(np.mean(sky[:, 0])), float(np.mean(sky[:, 1]))
        xi, eta = G._tan_project(sky[:, 0], sky[:, 1], self.ra0, self.dec0)
        self.f = G._fit_poly(img, np.c_[xi, eta], 3)

    def __call__(self, pts):
        p = self.f(np.asarray(pts, float))
        return G._tan_deproject(p[:, 0], p[:, 1], self.ra0, self.dec0)


def position_angle(ra1, dec1, ra2, dec2):
    """Position angle (deg, north through east) of point 2 seen from point 1."""
    a1, d1, a2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    da = a2 - a1
    return np.degrees(np.arctan2(np.sin(da) * np.cos(d2), np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(da)))


def measure_trails(geo):
    """-> list of dicts: index, file, filter, mid (x, y), ra, dec, pa (0..180)."""
    mapper = SkyMapper(geo)
    out = []
    for n, tr in enumerate(geo.get('trails', [])):
        pts = np.asarray(tr['pts'], float)
        m = len(pts) // 2
        a, b = pts[max(0, m - 1)], pts[min(len(pts) - 1, m + 1)]
        ra, dec = mapper(np.vstack([a, pts[m], b]))
        pa = position_angle(ra[0], dec[0], ra[2], dec[2]) % 180.0
        out.append({'index': n + 1, 'file': tr.get('file'), 'filter': tr.get('filter'),
                    'mid': tuple(pts[m]), 'ra': float(ra[1]), 'dec': float(dec[1]), 'pa': float(pa),
                    'pts': pts})
    return out


def _runs_text(incs, ok):
    if not ok.any():
        return 'none'
    runs, start = [], None
    for k, v in enumerate(ok):
        if v and start is None:
            start = k
        if (not v or k == len(ok) - 1) and start is not None:
            end = k if v else k - 1
            runs.append(f'{incs[start]:.0f}°' if start == end else f'{incs[start]:.0f}-{incs[end]:.0f}°')
            start = None
    return ', '.join(runs)


def inclination_ranges(pa, ra, dec, jd, lat, lon, elev, tol, alt_km=550.0):
    """Which LEO inclinations (at alt_km) fit the streak: text like '52-55°, 96-99°'."""
    incs = np.arange(0.0, 180.01, 1.0)
    shells = [(alt_km, i) for i in incs]
    pr, ix = predict_pa(ra, dec, jd, lat, lon, elev, shells)
    if len(pr) == 0:
        return '-'
    ok = np.zeros(len(incs), bool)
    good = _angdiff(pr, pa) <= tol
    ok[np.unique(ix[good])] = True
    if not ok.any():
        return 'none'
    runs, start = [], None
    for k, v in enumerate(ok):
        if v and start is None:
            start = k
        if (not v or k == len(ok) - 1) and start is not None:
            end = k if v else k - 1
            runs.append(f'{incs[start]:.0f}°' if start == end else f'{incs[start]:.0f}-{incs[end]:.0f}°')
            start = None
    return ', '.join(runs)


def classify(geo, start, end, lat, lon, elev=0.0, tol=2.0, classes=None, step_min=4.0, progress=None):
    """Classify every trail. Returns (results list, summary dict)."""
    prog = progress or (lambda f, m: None)
    classes = [c for c in CLASSES if classes is None or c[0] in classes]
    trails = measure_trails(geo)
    if not trails:
        return [], {'trails': 0}
    ra_c = float(np.mean([t['ra'] for t in trails])); dec_c = float(np.mean([t['dec'] for t in trails]))
    jd_all = time_grid(start, end, step_min)
    jd = observing_times(jd_all, lat, lon, ra_c, dec_c)
    note = ''
    if len(jd) == 0:                       # dates/site don't give a dark, visible window: relax
        jd = observing_times(jd_all, lat, lon, ra_c, dec_c, min_alt=0.0, max_sun_alt=90.0)
        note = 'No dark-sky window with the field up in that date range; used all times the field was above the horizon.'
    if len(jd) == 0:
        raise ValueError('The field was never above the horizon from that site in the date range.')
    if len(jd) > 1500:                     # long ranges: the geometry repeats nightly, subsample
        jd = jd[np.linspace(0, len(jd) - 1, 1500).astype(int)]
    jd_fit = jd[np.linspace(0, len(jd) - 1, min(len(jd), 500)).astype(int)]
    # all classes' shells in one vectorised prediction; predictions are shared by trails in the
    # same 0.25 deg sky cell (they change only by ~0.01 deg over that distance)
    all_shells, shell_cls = [], []
    for c, (key, name, col, shells) in enumerate(classes):
        all_shells += shells; shell_cls += [c] * len(shells)
    shell_cls = np.asarray(shell_cls)
    incs = np.arange(0.0, 180.01, 1.0)
    fit_shells = [(550.0, i) for i in incs]
    cells = {}
    for t in trails:
        key = (int(round(t['ra'] * np.cos(np.radians(t['dec'])) / 0.25)), int(round(t['dec'] / 0.25)))
        cells.setdefault(key, []).append(t)
    results = []
    done = 0
    for cell in cells.values():
        ra_m = float(np.mean([t['ra'] for t in cell])); dec_m = float(np.mean([t['dec'] for t in cell]))
        pr, ix = predict_pa(ra_m, dec_m, jd, lat, lon, elev, all_shells)
        pf, ixf = predict_pa(ra_m, dec_m, jd_fit, lat, lon, elev, fit_shells)
        for t in cell:
            done += 1
            if done % 10 == 0:
                prog(done / len(trails), f'Classifying trail {done}/{len(trails)}')
            best_d = np.full(len(classes), np.inf)
            if len(pr):
                np.minimum.at(best_d, shell_cls[ix], _angdiff(pr, t['pa']))
            matches = []
            for c, (key, name, col, shells) in enumerate(classes):
                d = float(best_d[c])
                if d <= tol:
                    # fit quality x rough population: picks Starlink over the ISS when both fit
                    score = PRIOR.get(key, 100) * np.exp(-(d / max(tol / 2, 1e-6)) ** 2)
                    matches.append((key, d, score))
            matches.sort(key=lambda m: -m[2])
            matches = [(k, d) for k, d, _ in matches]
            best = matches[0][0] if matches else UNKNOWN[0]
            ok = np.zeros(len(incs), bool)
            if len(pf):
                ok[np.unique(ixf[_angdiff(pf, t['pa']) <= tol])] = True
            results.append(dict(t, best=best, matches=matches, incl=_runs_text(incs, ok)))
    results.sort(key=lambda r: r['index'])
    counts = {}
    for r in results:
        counts[r['best']] = counts.get(r['best'], 0) + 1
    prog(1.0, 'Done')
    return results, {'trails': len(results), 'counts': counts, 'times': len(jd), 'note': note,
                     'ra': ra_c, 'dec': dec_c}


def class_bands(geo_ra, geo_dec, start, end, lat, lon, elev=0.0, classes=None, step_min=6.0):
    """Predicted position angles per class at the field centre (for the rose plot)."""
    jd = observing_times(time_grid(start, end, step_min), lat, lon, geo_ra, geo_dec)
    if len(jd) > 2500:
        jd = jd[np.linspace(0, len(jd) - 1, 2500).astype(int)]
    out = {}
    for key, name, col, shells in CLASSES:
        if classes is not None and key not in classes:
            continue
        pr, _ = predict_pa(geo_ra, geo_dec, jd, lat, lon, elev, shells)
        if len(pr):
            hist, _ = np.histogram(pr, bins=180, range=(0, 180))
            out[key] = hist > 0
    return out


def name_of(key):
    return CLASS_INFO.get(key, (UNKNOWN[1], UNKNOWN[2]))[0]


def color_of(key):
    return CLASS_INFO.get(key, (UNKNOWN[1], UNKNOWN[2]))[1]


def class_overlay(gray, results, width=14):
    """Colour the trails overlay by class: each trail's pixels take its class colour, scaled by
    the overlay brightness. Returns float16 HxWx3 (memory: about half of float32)."""
    from PIL import Image, ImageDraw
    H, W = gray.shape[:2]
    keys = [UNKNOWN[0]] + [c[0] for c in CLASSES]
    lut = np.array([(255, 255, 255)] + [color_of(k) for k in keys], np.float32) / 255.0   # 0 = not labelled
    lab = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(lab)
    for r in results:
        d.line([tuple(p) for p in np.asarray(r['pts'], float)], fill=keys.index(r['best']) + 1, width=width)
    lab = np.asarray(lab)
    out = np.empty((H, W, 3), np.float16)
    for c in range(3):
        out[..., c] = (gray * lut[lab, c]).astype(np.float16)
    return out


def class_lines(results, shape, width=3):
    """Fallback overlay when no trail image is available: trails drawn as lines in class colour
    (float16 HxWx3)."""
    from PIL import Image, ImageDraw
    H, W = shape
    im = Image.new('RGB', (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for r in results:
        d.line([tuple(p) for p in np.asarray(r['pts'], float)], fill=color_of(r['best']), width=width)
    return (np.asarray(im, np.float32) / 255.0).astype(np.float16)
