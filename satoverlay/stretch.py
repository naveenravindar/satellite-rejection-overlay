"""Quick auto-stretched preview image built from the masters' integration images, so the
trails can be shown on the target even without a finished/processed image."""
import os
import re
import numpy as np

from . import imageio


def autostretch(x, target=0.25, shadows_mad=2.8):
    """PixInsight STF-style auto stretch of one linear channel: shadows clipped at
    median - 2.8*MAD, midtones balanced so the background lands at `target`."""
    x = np.asarray(x, np.float32)
    s = x[::4, ::4]
    med = float(np.median(s))
    mad = 1.4826 * float(np.median(np.abs(s - med)))
    hi = max(1.0, float(x.max()))              # highlights at 1.0 for normalised data, like PixInsight
    c0 = max(float(x.min()), med - shadows_mad * mad)
    xn = np.clip((x - c0) / max(hi - c0, 1e-12), 0, 1)
    m = (med - c0) / max(hi - c0, 1e-12)                          # normalised median
    m = min(max(m, 1e-6), 0.999)
    mb = m * (target - 1) / (2 * m * target - target - m)       # midtones balance: MTF(m) = target
    return np.clip((mb - 1) * xn / ((2 * mb - 1) * xn - mb), 0, 1).astype(np.float32)


_ALIASES = {'R': 'R', 'RED': 'R', 'G': 'G', 'GREEN': 'G', 'B': 'B', 'BLUE': 'B',
            'L': 'L', 'LUM': 'L', 'LUMINANCE': 'L', 'CLEAR': 'L',
            'HA': 'HA', 'H': 'HA', 'HALPHA': 'HA', 'H-ALPHA': 'HA',
            'OIII': 'OIII', 'O3': 'OIII', 'O': 'OIII', 'SII': 'SII', 'S2': 'SII', 'S': 'SII'}


def filter_of(path, meta=None):
    """Filter name from the FILTER keyword, else from the file name (e.g. FILTER-R)."""
    meta = meta if meta is not None else imageio.read_metadata(path, master=True)
    f = ((meta or {}).get('keywords', {}).get('FILTER') or '').strip().upper()
    if not f:
        m = re.search(r'FILTER[-_ ]?([A-Za-z0-9]+)', os.path.basename(path), re.I)
        f = m.group(1).upper() if m else ''
    f = f.replace(' ', '').replace('_', '')
    return _ALIASES.get(f, f)


def from_masters(paths, progress=None):
    """-> (rgb float32 HxWx3 in [0,1], meta of the first master, description)."""
    prog = progress or (lambda frac, msg: None)
    chans = {}
    for i, p in enumerate(paths):
        prog(i / max(1, len(paths)), f'Stretching {os.path.basename(p)}')
        meta = imageio.read_metadata(p, master=True)
        key = filter_of(p, meta)
        img = imageio.read_image(p, master=False)                   # image #0 = integration
        chans.setdefault(key, []).append(autostretch(img))
        del img
    ch = {k: np.mean(v, axis=0) if len(v) > 1 else v[0] for k, v in chans.items()}
    if all(k in ch for k in 'RGB'):
        rgb = np.stack([ch['R'], ch['G'], ch['B']], -1); desc = 'RGB from the R, G, B masters'
    elif all(k in ch for k in ('SII', 'HA', 'OIII')):
        rgb = np.stack([ch['SII'], ch['HA'], ch['OIII']], -1); desc = 'SHO from the SII, Ha, OIII masters'
    elif all(k in ch for k in ('HA', 'OIII')):
        rgb = np.stack([ch['HA'], ch['OIII'], ch['OIII']], -1); desc = 'HOO from the Ha, OIII masters'
    else:
        mono = np.mean(list(ch.values()), axis=0)
        rgb = np.repeat(mono[..., None], 3, axis=2)
        desc = 'mono from ' + ', '.join(sorted(ch)) + (' master' if len(paths) == 1 else ' masters')
    prog(1.0, 'Done')
    meta = imageio.read_metadata(paths[0], master=True)
    return np.clip(rgb, 0, 1).astype(np.float32), meta, desc
