"""Plate solving through the nova.astrometry.net web API (https://nova.astrometry.net/api_help).

The image (with stars) is downsampled and uploaded as a private 16-bit FITS. The returned TAN WCS is turned
into control points in the full-resolution array coordinates the rest of the app uses.
Solutions are cached under %LOCALAPPDATA%\\satoverlay\\solutions so a file is solved only once.
Standard library only (urllib), so nothing extra is bundled.
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np
from scipy import ndimage as ndi

BASE = 'https://nova.astrometry.net'
MAX_SIDE = 2000


class SolveError(Exception):
    pass


class Cancelled(Exception):
    pass


# ---- HTTP ----------------------------------------------------------------------------------
def _post(path, payload, file_bytes=None, filename='image.fits', timeout=120):
    url = BASE + path
    if file_bytes is None:
        data = urllib.parse.urlencode({'request-json': json.dumps(payload)}).encode()
        req = urllib.request.Request(url, data=data)
    else:
        boundary = uuid.uuid4().hex
        parts = [
            f'--{boundary}\r\nContent-Type: text/plain\r\nMIME-Version: 1.0\r\n'
            f'Content-disposition: form-data; name="request-json"\r\n\r\n{json.dumps(payload)}\r\n'.encode(),
            f'--{boundary}\r\nContent-Type: application/octet-stream\r\nMIME-Version: 1.0\r\n'
            f'Content-disposition: form-data; name="file"; filename="{filename}"\r\n\r\n'.encode(),
            file_bytes, f'\r\n--{boundary}--\r\n'.encode()]
        req = urllib.request.Request(url, data=b''.join(parts))
        req.add_header('Content-Type', f'multipart/form-data; boundary="{boundary}"')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _get(path, raw=False, timeout=60):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        b = r.read()
    return b if raw else json.loads(b.decode())


# ---- image preparation ----------------------------------------------------------------------
def _block_mean(a, k):
    if k <= 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def _fits16(img01):
    """Minimal 16-bit FITS (BZERO 32768). Rows are stored in array order (row 0 first), so the
    solution's FITS pixel y = array row + 1."""
    h, w = img01.shape
    cards = ['SIMPLE  =                    T', 'BITPIX  =                   16', 'NAXIS   =                    2',
             f'NAXIS1  = {w:20d}', f'NAXIS2  = {h:20d}', 'BZERO   =              32768.0', 'BSCALE  =                  1.0', 'END']
    hdr = ''.join(c.ljust(80) for c in cards)
    hdr += ' ' * (-len(hdr) % 2880)
    data = (np.clip(img01, 0, 1) * 65535 + 0.5).astype(np.int32) - 32768
    raw = data.astype('>i2').tobytes()
    raw += b'\0' * (-len(raw) % 2880)
    return hdr.encode('ascii') + raw


def star_image(img, k):
    """Star-field image (linear, e.g. a master's integration image) -> downsampled 0..1."""
    a = _block_mean(np.asarray(img, np.float32), k)
    lo, hi = np.percentile(a, 1.0), np.percentile(a, 99.95)
    return np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)


# ---- caching ---------------------------------------------------------------------------------
def _cache_dir():
    d = os.path.join(os.environ.get('LOCALAPPDATA', os.path.expanduser('~')), 'satoverlay', 'solutions')
    os.makedirs(d, exist_ok=True)
    return d


def cache_key(path, kind):
    st = os.stat(path)
    return hashlib.sha1(f'{os.path.normcase(os.path.abspath(path))}|{st.st_size}|{int(st.st_mtime)}|{kind}'.encode()).hexdigest()


def cached(path, kind):
    try:
        with open(os.path.join(_cache_dir(), cache_key(path, kind) + '.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def store(path, kind, astrometry):
    try:
        with open(os.path.join(_cache_dir(), cache_key(path, kind) + '.json'), 'w') as f:
            json.dump(astrometry, f)
    except OSError:
        pass


# ---- solving ---------------------------------------------------------------------------------
def _wcs_cards(fits_bytes):
    cards = {}
    for i in range(0, len(fits_bytes), 80):
        c = fits_bytes[i:i + 80].decode('ascii', errors='replace')
        key = c[:8].strip()
        if key == 'END':
            break
        if c[8:10] == '= ':
            raw = c[10:].strip()
            cards[key] = raw[1:].split("'")[0].strip() if raw.startswith("'") else raw.split('/')[0].strip()
    return cards


def solve_array(img01, apikey, k, full_shape, scale_arcsec=None, center=None, progress=None, cancel=None,
                timeout_s=900):
    """Upload a prepared (downsampled, 0..1) image and solve it.
    Returns {'img': Nx2 full-res array coords, 'sky': Nx2 deg} control points."""
    from . import geometry as G
    say = progress or (lambda msg: None)

    def check():
        if cancel is not None and cancel():
            raise Cancelled()
    if not apikey:
        raise SolveError('No astrometry.net API key set.')
    say('Logging in to astrometry.net...')
    try:
        r = _post('/api/login', {'apikey': apikey})
    except urllib.error.URLError as e:
        raise SolveError(f'Could not reach astrometry.net: {e}') from e
    if r.get('status') != 'success':
        raise SolveError('astrometry.net rejected the API key.')
    session = r['session']
    req = {'session': session, 'publicly_visible': 'n', 'allow_commercial_use': 'n', 'allow_modifications': 'n',
           'downsample_factor': 1, 'tweak_order': 2, 'crpix_center': True}
    if scale_arcsec:
        req.update(scale_units='arcsecperpix', scale_type='ev', scale_est=float(scale_arcsec) * k, scale_err=25)
    else:
        req.update(scale_units='degwidth', scale_type='ul', scale_lower=0.1, scale_upper=20.0)
    if center:
        req.update(center_ra=float(center[0]), center_dec=float(center[1]), radius=5.0)
    check()
    say('Uploading image to astrometry.net...')
    r = _post('/api/upload', req, _fits16(img01), timeout=300)
    if r.get('status') != 'success':
        raise SolveError(f'Upload failed: {r}')
    subid = r['subid']
    t0 = time.time(); job = None
    while True:
        check()
        if time.time() - t0 > timeout_s:
            raise SolveError('astrometry.net did not finish in time. Try again later.')
        try:
            if job is None:
                sub = _get(f'/api/submissions/{subid}')
                jobs = [j for j in sub.get('jobs', []) if j]
                if jobs:
                    job = jobs[0]
                say(f'Queued at astrometry.net (submission {subid}), {int(time.time() - t0)} s...')
            else:
                st = _get(f'/api/jobs/{job}').get('status')
                if st == 'success':
                    break
                if st == 'failure':
                    raise SolveError('astrometry.net could not solve the image.')
                say(f'Solving (job {job}), {int(time.time() - t0)} s...')
        except urllib.error.URLError:
            pass                                    # transient: keep polling
        for _ in range(10):
            check(); time.sleep(0.5)
    say('Solved. Downloading the solution...')
    cards = _wcs_cards(_get(f'/wcs_file/{job}', raw=True))
    h, w = img01.shape
    pts = G._fits_wcs_points({'keywords': cards, 'shape': (h, w), 'flipped': False})
    if pts is None:
        raise SolveError('The solution has no usable WCS.')
    img_ds, sky = pts
    img_full = img_ds * k + (k - 1) / 2.0                     # downsampled -> full-res array coords
    return {'img': np.round(img_full, 3).tolist(), 'sky': np.round(sky, 8).tolist(), 'job': job}


def solve_file_stack(path, master, apikey, scale_arcsec=None, center=None, progress=None, cancel=None,
                     use_cache=True):
    """Solve the stack a file belongs to by uploading its first image (a master's integration
    image, or the file itself). Cached per file."""
    from . import imageio
    kind = 'master' if master else 'image'
    if use_cache:
        c = cached(path, kind)
        if c:
            return c
    img = imageio.read_image(path, master=False)              # image #0: integration / the image
    k = max(1, int(np.ceil(max(img.shape) / MAX_SIDE)))
    prep = star_image(img, k)
    del img
    ast = solve_array(prep, apikey, k, None, scale_arcsec, center, progress, cancel)
    store(path, kind, ast)
    return ast


def solve_color_image(rgb, apikey, scale_arcsec=None, center=None, progress=None, cancel=None):
    """Solve a finished (colour) image directly."""
    lum = np.asarray(rgb, np.float32).mean(axis=2)
    k = max(1, int(np.ceil(max(lum.shape) / MAX_SIDE)))
    a = _block_mean(lum, k)
    lo, hi = np.percentile(a, 5), np.percentile(a, 99.9)
    return solve_array(np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1), apikey, k, None, scale_arcsec, center,
                       progress, cancel)
