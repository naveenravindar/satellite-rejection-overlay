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


GEOM_KEY = 'satoverlay'      # PNG text chunk / TIFF description carrying the stack geometry


def write_tiff16(path, img01, description='', geometry=None):
    import json, tifffile
    u = (np.clip(img01, 0, 1) * 65535 + 0.5).astype(np.uint16)
    if geometry is not None:
        description = json.dumps({GEOM_KEY: geometry, 'note': description})
    tifffile.imwrite(path, u, photometric='minisblack', compression='zlib',
                     description=description or None, metadata=None)


def write_png16(path, img01, geometry=None):
    import json
    from PIL import Image, PngImagePlugin
    u = (np.clip(img01, 0, 1) * 65535 + 0.5).astype(np.uint16)
    info = None
    if geometry is not None:
        info = PngImagePlugin.PngInfo()
        info.add_text(GEOM_KEY, json.dumps(geometry))
    Image.fromarray(u).save(path, pnginfo=info)


# ---- metadata of the stack (for placing the overlay later) ---------------------------------
def _xisf_meta(path, index):
    from xisf import XISF
    m = XISF(path).get_images_metadata()[index]
    keywords = {k: (v[0]['value'] if v else '') for k, v in m.get('FITSKeywords', {}).items()}
    props = {k: p.get('value') for k, p in m.get('XISFProperties', {}).items()}
    g = m['geometry']
    return dict(keywords=keywords, props=props, shape=(int(g[1]), int(g[0])), flipped=False)


def read_metadata(path, master=False):
    """Metadata of the stack an input belongs to. For masters the integration image (#0) is
    used, since it carries the plate solution and optics keywords; the rejection maps don't."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in XISF_EXT:
            return _xisf_meta(path, 0)
        if ext in FITS_EXT:
            hdus = [h for h in _fits_hdus(path) if len(h['dims']) >= 2]
            h = hdus[0] if master or not hdus else _fits_choose(path, False)
            d = h['dims']
            return dict(keywords=dict(h['cards']), props={}, shape=(int(d[1]), int(d[0])),
                        flipped=h['cards'].get('ROWORDER', '').upper() == 'BOTTOM-UP')
    except Exception:  # noqa: BLE001
        pass
    return None


def _iso(v):
    """Normalise a FITS/XISF date string to ISO 'YYYY-MM-DDTHH:MM:SS' (UTC), or None."""
    if v is None:
        return None
    s = str(v).strip().strip("'").replace(' ', 'T').rstrip('Z')
    return s[:19] if len(s) >= 10 else None


def observation(meta):
    """Observation time span (UTC) and site from metadata, as far as available:
    {'start', 'end', 'lat', 'lon', 'elev', 'filter'} (missing values are None)."""
    if not meta:
        return {}
    p, k = meta.get('props', {}), meta.get('keywords', {})

    def num(*vals):
        for v in vals:
            try:
                if v is not None and str(v).strip() != '':
                    return float(str(v).strip().strip("'"))
            except ValueError:
                pass
        return None
    return {
        'start': _iso(p.get('Observation:Time:Start') or k.get('DATE-OBS')),
        'end': _iso(p.get('Observation:Time:End') or k.get('DATE-END')),
        'lat': num(p.get('Observation:Location:Latitude'), k.get('SITELAT'), k.get('OBSGEO-B'), k.get('LAT-OBS')),
        'lon': num(p.get('Observation:Location:Longitude'), k.get('SITELONG'), k.get('OBSGEO-L'), k.get('LONG-OBS')),
        'elev': num(p.get('Observation:Location:Elevation'), k.get('SITEELEV'), k.get('OBSGEO-H'), k.get('ALT-OBS')),
        'filter': (str(p.get('Instrument:Filter:Name') or k.get('FILTER') or '').strip() or None),
    }


def merge_observations(obs_list):
    """Union time span (earliest start, latest end) and the first known site."""
    out = {'start': None, 'end': None, 'lat': None, 'lon': None, 'elev': None}
    for o in obs_list:
        if not o:
            continue
        if o.get('start') and (out['start'] is None or o['start'] < out['start']):
            out['start'] = o['start']
        if o.get('end') and (out['end'] is None or o['end'] > out['end']):
            out['end'] = o['end']
        for key in ('lat', 'lon', 'elev'):
            if out[key] is None and o.get(key) is not None:
                out[key] = o[key]
    return out


def stack_geometry(meta, shape):
    """Compact, JSON-able geometry saved with an overlay: size, pixel scale, plate solution."""
    from . import geometry as G
    geo = {'version': 1, 'width': int(shape[1]), 'height': int(shape[0])}
    if meta:
        ps = G.pixscale(meta)
        if ps:
            geo['pixscale'] = round(float(ps), 6)
        ast = G.astrometry(meta)
        if ast is not None:
            img, sky = ast
            if len(img) > 400:                           # keep files small
                sel = np.linspace(0, len(img) - 1, 400).astype(int)
                img, sky = img[sel], sky[sel]
            geo['astrometry'] = {'img': np.round(img, 3).tolist(), 'sky': np.round(sky, 8).tolist()}
    return geo


def read_overlay(path):
    """A saved trails overlay -> (float32 HxW in [0,1], geometry meta or None)."""
    import json
    ext = os.path.splitext(path)[1].lower()
    geo = None
    if ext in ('.tif', '.tiff'):
        import tifffile
        with tifffile.TiffFile(path) as t:
            a = t.pages[0].asarray()
            desc = t.pages[0].description or ''
        try:
            geo = json.loads(desc).get(GEOM_KEY)
        except Exception:  # noqa: BLE001
            geo = None
    elif ext in INPUT_EXT:
        a = read_image(path)
        geo = read_metadata(path)
        if geo is not None:
            geo = {'keywords': geo['keywords'], 'props': geo['props']}
    else:
        from PIL import Image
        im = Image.open(path)
        try:
            geo = json.loads(im.text.get(GEOM_KEY, 'null')) if hasattr(im, 'text') else None
        except Exception:  # noqa: BLE001
            geo = None
        a = np.asarray(im)
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., :3].max(axis=2)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255
    elif a.dtype == np.uint16 or a.dtype == np.int32:
        a = a.astype(np.float32) / 65535
    else:
        a = a.astype(np.float32)
        if a.max() > 1.0:
            a /= a.max()
    return np.clip(a, 0, 1), geo


# ---- finished (colour) images ----------------------------------------------------------------
FINISHED_EXT = ('.tif', '.tiff', '.png', '.jpg', '.jpeg') + INPUT_EXT


def _norm_any(a):
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535
    if a.dtype in (np.int16, np.int32, np.uint32):
        return a.astype(np.float32) / float(np.iinfo(a.dtype).max)
    a = a.astype(np.float32)
    mx = float(np.nanmax(a)) if a.size else 1.0
    return a / mx if mx > 1.0 else a


def _to_rgb(a):
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, axis=2)
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[2] not in (1, 3, 4):
        a = np.moveaxis(a, 0, -1)                         # planar -> interleaved
    if a.shape[2] == 1:
        return np.repeat(a, 3, axis=2)
    return a[..., :3]


def read_color(path):
    """Finished image -> (float32 HxWx3 in [0,1], meta dict with keywords/props/shape/icc)."""
    ext = os.path.splitext(path)[1].lower()
    meta = dict(keywords={}, props={}, icc=None, flipped=False)
    if ext in ('.tif', '.tiff'):
        import tifffile
        with tifffile.TiffFile(path) as t:
            p = t.pages[0]
            a = p.asarray()
            tag = p.tags.get(34675)
            meta['icc'] = bytes(tag.value) if tag is not None else None
    elif ext in XISF_EXT:
        from xisf import XISF
        a = XISF(path).read_image(0)
        meta.update(_xisf_meta(path, 0))
    elif ext in FITS_EXT:
        h = _fits_choose(path, False)
        dims, cards = h['dims'], h['cards']
        with open(path, 'rb') as f:
            f.seek(h['data_offset'])
            a = np.fromfile(f, dtype=_FITS_DTYPE[h['bitpix']], count=int(np.prod(dims)))
        a = a.reshape(tuple(reversed(dims))).astype(np.float64)
        bs, bz = float(cards.get('BSCALE', 1)), float(cards.get('BZERO', 0))
        a = a * bs + bz
        if h['bitpix'] == 16 and bz == 32768:
            a = a / 65535
        elif h['bitpix'] == 8:
            a = a / 255
        if a.ndim == 3:
            a = np.moveaxis(a, 0, -1)
        meta['keywords'] = dict(cards)
        if cards.get('ROWORDER', '').upper() == 'BOTTOM-UP':
            a = a[::-1]; meta['flipped'] = True
    else:
        from PIL import Image
        im = Image.open(path)
        meta['icc'] = im.info.get('icc_profile')
        if im.mode not in ('RGB', 'L', 'I;16', 'I', 'F', 'RGBA'):
            im = im.convert('RGB')
        a = np.asarray(im)
        if im.mode == 'I':
            a = a.astype(np.float32) / 65535
    a = np.clip(np.nan_to_num(_to_rgb(_norm_any(a))), 0, 1).astype(np.float32)
    meta['shape'] = a.shape[:2]
    return a, meta


def write_png16_rgb(path, rgb01, icc=None, level=6):
    """16-bit-per-channel RGB PNG (Pillow can't write these). Optional ICC profile (iCCP)."""
    import struct, zlib
    a = (np.clip(rgb01, 0, 1) * 65535 + 0.5).astype('>u2')          # PNG is big-endian
    h, w = a.shape[:2]

    def chunk(tag, data):
        c = struct.pack('>I', len(data)) + tag + data
        return c + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    b = a.reshape(h, w * 3).view(np.uint8)
    rows = np.empty((h, 1 + w * 6), np.uint8)
    rows[:, 0] = 1                                                   # filter: Sub (~10% smaller)
    rows[:, 1:7] = b[:, :6]
    rows[:, 7:] = (b[:, 6:].astype(np.int16) - b[:, :-6]).astype(np.uint8)
    comp = zlib.compressobj(level)
    idat = comp.compress(rows.tobytes()) + comp.flush()
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n')
        f.write(chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, 2, 0, 0, 0)))
        if icc:
            f.write(chunk(b'iCCP', b'ICC profile\x00\x00' + zlib.compress(icc)))
        for i in range(0, len(idat), 1 << 22):                       # 4 MB IDAT chunks
            f.write(chunk(b'IDAT', idat[i:i + (1 << 22)]))
        f.write(chunk(b'IEND', b''))


def write_color(path, rgb01, icc=None):
    """Save a composite: 16-bit TIFF, 16-bit PNG, or 8-bit JPG. Keeps the input's ICC profile."""
    ext = os.path.splitext(path)[1].lower()
    a = np.clip(rgb01, 0, 1)
    if ext in ('.tif', '.tiff'):
        import tifffile
        extratags = [(34675, 'B', len(icc), icc, True)] if icc else None
        tifffile.imwrite(path, (a * 65535 + 0.5).astype(np.uint16), photometric='rgb',
                         compression='zlib', predictor=True, extratags=extratags, metadata=None)
    elif ext == '.png':
        write_png16_rgb(path, a, icc)
    else:
        from PIL import Image
        im = Image.fromarray((a * 255 + 0.5).astype(np.uint8))
        kw_ = {'icc_profile': icc} if icc else {}
        im.save(path, quality=95, subsampling=0, **kw_)
