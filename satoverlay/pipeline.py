"""Read files -> extract trails per file -> combine (max/sum) -> finish -> save."""
import os
import time
import numpy as np

from . import imageio, detect
from .detect import Cancelled  # noqa: F401  (re-export)

FORMATS = {
    'tiff': ('16-bit TIFF (linear)', '.tif'),
    'png': ('16-bit PNG (stretched)', '.png'),
}
COMBINE = {'max': 'Max (brightest trail per pixel)', 'sum': 'Sum (add all trails)'}


def default_output(first_input, fmt):
    d = os.path.dirname(os.path.abspath(first_input))
    return os.path.join(d, 'trails_overlay' + FORMATS[fmt][1])


def run(files, out_path, fmt='tiff', params=None, finish_opts=None, combine='max', masters=False,
        progress=None, cancel=None, log=None):
    """Returns (finished float32 image in [0,1], info). Writes out_path.
    masters=True: inputs are integrated masters; their embedded high-rejection map is used."""
    prog = progress or (lambda frac, msg: None)
    say = log or (lambda msg: None)
    if not files:
        raise ValueError('no input files')
    if combine not in COMBINE:
        raise ValueError(f'combine must be one of {list(COMBINE)}')
    n = len(files)
    # per file: use the embedded rejection map? (forced by masters=True; auto-detected otherwise
    # so a master dropped in by mistake isn't processed as if it were a rejection map)
    use_master = {}
    for f in files:
        use_master[f] = masters or imageio.has_embedded_rejection(f)
        if use_master[f] and not masters:
            say(f'{os.path.basename(f)} is a master with an embedded rejection map; using that map.')
    # check every input's size up front (header only) so a mismatch fails immediately
    shapes = [(f, imageio.image_shape(f, use_master[f])) for f in files]
    f0, s0 = shapes[0]
    for f, s in shapes[1:]:
        if s != s0:
            raise ValueError(f'{os.path.basename(f)} is {s[1]}x{s[0]}, but {os.path.basename(f0)} is '
                             f'{s0[1]}x{s0[0]}. All inputs must be the same size (registered to one reference).')
    combined = None
    infos = []
    t0 = time.time()
    for k, f in enumerate(files):
        name = os.path.basename(f)
        prog(k / n, f'[{k + 1}/{n}] Reading {name}')
        img = imageio.read_image(f, use_master[f])
        if img.shape != s0:
            raise ValueError(f'{name}: image is {img.shape[1]}x{img.shape[0]}, expected {s0[1]}x{s0[0]}.')

        def sub(frac, msg, k=k):
            prog((k + frac) / n, f'[{k + 1}/{n}] {name}: {msg}')
        t = time.time()
        trails, info = detect.extract_trails(img, params, sub, cancel)
        del img
        say(f'{name}: {info["trails"]} trails, {time.time() - t:.0f} s')
        infos.append((name, info))
        if combined is None:
            combined = trails
        elif combine == 'sum':
            combined += trails
        else:
            np.maximum(combined, trails, out=combined)
    prog(0.98, 'Finishing')
    fo = dict(finish_opts or {})
    fo['look'] = 'linear' if fmt == 'tiff' else 'curve'
    res = detect.finish(combined, **fo)
    # stack geometry (size, pixel scale, plate solution) travels with the overlay, so the
    # "Add to image" step can place it on a cropped / rotated / resized finished image
    geo = imageio.stack_geometry(imageio.read_metadata(f0, use_master[f0]), s0)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    if fmt == 'tiff':
        desc = (f'Satellite trails overlay (linear). Inputs: {", ".join(nm for nm, _ in infos)}. '
                f'Combined by {combine}. '
                f'Scale: 99.5th pct of trail signal = 1.0, soft edges sigma {fo.get("soft_sigma", 1.6)}, '
                f'background cut {fo.get("cut", 0.04)}, blur sigma {detect.LOOK_BLUR}.')
        imageio.write_tiff16(out_path, res, desc, geometry=geo)
    else:
        imageio.write_png16(out_path, res, geometry=geo)
    say(f'Saved {out_path} ({time.time() - t0:.0f} s total)'
        + ('; plate solution stored with it' if 'astrometry' in geo else ''))
    prog(1.0, 'Done')
    return res, infos, geo
