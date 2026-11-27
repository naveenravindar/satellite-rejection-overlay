"""Reading linear FITS / XISF images and writing 16-bit TIFF / PNG.

Two input modes:
  master=False  the file IS a rejection map -> use its first image.
  master=True   the file is an integrated master with the rejection maps embedded
                (PixInsight ImageIntegration / WBPP with rejection maps enabled) -> use the
                embedded high-rejection map (image id / EXTNAME 'rejection_high').
"""
import os
import numpy as np

FITS_EXT = ('.fit', '.fits', '.fts')
XISF_EXT = ('.xisf',)
INPUT_EXT = FITS_EXT + XISF_EXT
_FITS_DTYPE = {8: '>u1', 16: '>i2', 32: '>i4', 64: '>i8', -32: '>f4', -64: '>f8'}


def _to_mono(a):
    """(H, W) float32. Multi-channel images are combined with a per-pixel max."""
    a = np.asarray(a)
    if a.ndim == 3:
        # channel axis is the smallest one (FITS: (C, H, W); XISF package: (H, W, C))
        ax = int(np.argmin(a.shape))
        a = a.max(axis=ax)
    if a.ndim != 2:
        raise ValueError(f'unsupported image dimensions {a.shape}')
    a = a.astype(np.float32, copy=False)
    if not np.isfinite(a).all():
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a


def _pick_rejection(names):
    """Index of the high-rejection map among image names, or None."""
    low = [(n or '').lower() for n in names]
    for i, n in enumerate(low):
        if n == 'rejection_high':
            return i
    for i, n in enumerate(low):
        if 'rejection' in n and 'high' in n:
            return i
    return None


def _no_map_error(path, names):
    shown = ', '.join(repr(n) for n in names if n) or 'no named images'
    return ValueError(
        f'{os.path.basename(path)}: no embedded high-rejection map found (images in file: {shown}). '
        f'Enable rejection maps in ImageIntegration/WBPP, or load the rejection map file itself '
        f'and untick "Inputs are masters".')


# ---- FITS --------------------------------------------------------------------------------
def _parse_cards(block_bytes):
    cards = {}
    end = False
    for i in range(0, len(block_bytes), 80):
        card = block_bytes[i:i + 80].decode('ascii', errors='replace')
        key = card[:8].strip()
        if key == 'END':
            end = True
            break
        if card[8:10] == '= ':
            raw = card[10:].strip()
            if raw.startswith("'"):
                val = raw[1:].split("'")[0].strip()
            else:
                val = raw.split('/')[0].strip()
            cards.setdefault(key, val)
    return cards, end


def _fits_hdus(path):
    """List of HDUs: dict(cards, data_offset, dims, bitpix, name)."""
    hdus = []
    size = os.path.getsize(path)
    with open(path, 'rb') as f:
        pos = 0
        while pos + 2880 <= size:
            f.seek(pos)
            cards = {}
            hdr_len = 0
            while True:
                block = f.read(2880)
                if len(block) < 2880:
                    return hdus
                hdr_len += 2880
                c, end = _parse_cards(block)
                for k, v in c.items():
                    cards.setdefault(k, v)
                if end:
                    break
            try:
                bitpix = int(cards['BITPIX']); naxis = int(cards.get('NAXIS', 0))
            except (KeyError, ValueError):
                return hdus
            dims = [int(cards.get(f'NAXIS{i}', 0)) for i in range(1, naxis + 1)]
            n = int(np.prod(dims)) if dims else 0
            pcount = int(cards.get('PCOUNT', 0)); gcount = int(cards.get('GCOUNT', 1))
            nbytes = abs(bitpix) // 8 * gcount * (pcount + n)
            hdus.append(dict(cards=cards, data_offset=pos + hdr_len, dims=dims, bitpix=bitpix,
                             name=cards.get('EXTNAME', '' if not hdus else f'HDU{len(hdus)}')))
            pos += hdr_len + (nbytes + 2879) // 2880 * 2880
    return hdus


def _fits_choose(path, master):
    hdus = [h for h in _fits_hdus(path) if len(h['dims']) >= 2 and h['bitpix'] in _FITS_DTYPE]
    if not hdus:
        raise ValueError(f'{os.path.basename(path)}: no 2-D image found in FITS file')
    if not master:
        return hdus[0]
    i = _pick_rejection([h['name'] for h in hdus])
    if i is None:
        raise _no_map_error(path, [h['name'] for h in hdus])
    return hdus[i]


def read_fits(path, master=False):
    h = _fits_choose(path, master)
    cards, dims = h['cards'], h['dims']
    n = int(np.prod(dims))
    with open(path, 'rb') as f:
        f.seek(h['data_offset'])
        data = np.fromfile(f, dtype=_FITS_DTYPE[h['bitpix']], count=n)
    if data.size < n:
        raise ValueError(f'{os.path.basename(path)}: truncated FITS data')
    a = data.reshape(tuple(reversed(dims))).astype(np.float32)   # numpy order (..., NAXIS2, NAXIS1)
    bscale = float(cards.get('BSCALE', 1)); bzero = float(cards.get('BZERO', 0))
    if bscale != 1 or bzero != 0:
        a = a * bscale + bzero
    if a.ndim > 3:
        a = a.reshape((-1,) + a.shape[-2:])
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    # FITS default row order is bottom-up; PixInsight writes ROWORDER='TOP-DOWN'
    if cards.get('ROWORDER', '').upper() == 'BOTTOM-UP':
        a = a[..., ::-1, :]
    return _to_mono(a)


# ---- XISF --------------------------------------------------------------------------------
def _xisf_index(path, master):
    from xisf import XISF
    metas = XISF(path).get_images_metadata()
    if not metas:
        raise ValueError(f'{os.path.basename(path)}: no image in XISF file')
    if not master:
        return 0, metas
    i = _pick_rejection([m.get('id', '') for m in metas])
    if i is None:
        raise _no_map_error(path, [m.get('id', '') for m in metas])
    return i, metas


def read_xisf(path, master=False):
    from xisf import XISF
    i, _ = _xisf_index(path, master)
    return _to_mono(XISF(path).read_image(i))


# ---- common ------------------------------------------------------------------------------
def image_shape(path, master=False):
    """(H, W) of the image that will be used, from headers only."""
    ext = os.path.splitext(path)[1].lower()
    if ext in FITS_EXT:
        d = _fits_choose(path, master)['dims']
        return int(d[1]), int(d[0])
    if ext in XISF_EXT:
        i, metas = _xisf_index(path, master)
        g = metas[i]['geometry']                                  # (width, height, channels)
        return int(g[1]), int(g[0])
    raise ValueError(f'unsupported file type: {ext}')


def has_embedded_rejection(path):
    """True if the file carries an embedded high-rejection map besides its main image
    (i.e. it looks like a master). Used to hint the user."""
    try:
        ext = os.path.splitext(path)[1].lower()
        if ext in FITS_EXT:
            names = [h['name'] for h in _fits_hdus(path) if len(h['dims']) >= 2]
        elif ext in XISF_EXT:
            from xisf import XISF
            names = [m.get('id', '') for m in XISF(path).get_images_metadata()]
        else:
            return False
        i = _pick_rejection(names)
        return i is not None and i != 0
    except Exception:  # noqa: BLE001
        return False


def read_image(path, master=False):
    ext = os.path.splitext(path)[1].lower()
    if ext in FITS_EXT:
        return read_fits(path, master)
    if ext in XISF_EXT:
        return read_xisf(path, master)
    raise ValueError(f'unsupported file type: {ext}')


def write_tiff16(path, img01, description=''):
    import tifffile
    u = (np.clip(img01, 0, 1) * 65535 + 0.5).astype(np.uint16)
    tifffile.imwrite(path, u, photometric='minisblack', compression='zlib',
                     description=description or None, metadata=None)


def write_png16(path, img01):
    from PIL import Image
    u = (np.clip(img01, 0, 1) * 65535 + 0.5).astype(np.uint16)
    Image.fromarray(u).save(path)
