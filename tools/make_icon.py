"""Generate assets/icon.ico (multi-size) and assets/icon.png.

Concept: a deep-sky astrophoto (stars, nebula, galaxy) with a bright satellite trail slashed
right across it, the satellite at the head of the trail. Small sizes use a simplified, bolder
design so the trail still reads at 16-32 px.
usage: python tools/make_icon.py
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'assets')
rng = np.random.default_rng(6914)


def gauss_blob(S, cx, cy, sx, sy, ang=0.0):
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    c, s = np.cos(ang), np.sin(ang)
    u = (x - cx) * c + (y - cy) * s; v = -(x - cx) * s + (y - cy) * c
    return np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))


def render(S=1024, detail='full'):
    # --- sky background: deep navy gradient
    y = np.linspace(0, 1, S, dtype=np.float32)[:, None]
    img = np.zeros((S, S, 3), np.float32)
    img[...] = (np.array([9, 12, 34]) * (1 - y[..., None]) + np.array([22, 18, 52]) * y[..., None]) / 255
    # --- nebula (magenta/teal), lower-left -> centre
    if detail != 'tiny':
        neb = (0.85 * gauss_blob(S, .38 * S, .62 * S, .22 * S, .13 * S, 0.5) +
               0.55 * gauss_blob(S, .55 * S, .48 * S, .16 * S, .10 * S, -0.3) +
               0.35 * gauss_blob(S, .30 * S, .40 * S, .10 * S, .14 * S, 0.9))
        noise = Image.fromarray((rng.random((24, 24)) * 255).astype(np.uint8)).resize((S, S), Image.BICUBIC)
        noise = noise.filter(ImageFilter.GaussianBlur(S / 40))
        nz = np.asarray(noise, np.float32) / 255
        nz = (nz - nz.min()) / max(1e-6, nz.max() - nz.min())
        neb *= 0.5 + 1.0 * nz
        img += neb[..., None] * np.array([0.55, 0.12, 0.42])[None, None] * 0.75
        img += gauss_blob(S, .47 * S, .55 * S, .12 * S, .07 * S, 0.4)[..., None] * np.array([0.05, 0.30, 0.35]) * 0.6
    # --- galaxy: bright elliptical core, the "target" being ruined
    gal = gauss_blob(S, .44 * S, .56 * S, .075 * S, .028 * S, -0.55) + 0.6 * gauss_blob(S, .44 * S, .56 * S, .02 * S, .012 * S, -0.55)
    img += gal[..., None] * np.array([1.0, 0.86, 0.66]) * (0.9 if detail != 'tiny' else 1.2)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))

    # --- stars
    d = ImageDraw.Draw(im)
    n = {'full': 140, 'mid': 45, 'tiny': 0}[detail]
    for _ in range(n):
        x, yy = rng.random(2) * S
        r = S * (0.0015 + 0.0035 * rng.random() ** 3)
        b = int(160 + 95 * rng.random())
        d.ellipse([x - r, yy - r, x + r, yy + r], fill=(b, b, min(255, b + 20)))
    if detail != 'tiny':
        for (sx, sy, sz) in [(.20, .22, .028), (.78, .70, .022), (.66, .18, .016)]:
            cx, cy, L = sx * S, sy * S, sz * S
            d.line([cx - L, cy, cx + L, cy], fill=(235, 240, 255), width=max(1, S // 300))
            d.line([cx, cy - L, cx, cy + L], fill=(235, 240, 255), width=max(1, S // 300))
            r = L * 0.22
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255))

    # --- satellite trail: bright slash bottom-left -> top-right, with glow
    w_core = {'full': 0.030, 'mid': 0.050, 'tiny': 0.085}[detail] * S
    p0 = (-0.05 * S, 0.98 * S); p1 = (0.80 * S, 0.22 * S)
    glow = Image.new('L', (S, S), 0)
    gd = ImageDraw.Draw(glow)
    gd.line([p0, p1], fill=255, width=int(w_core * 3.2))
    glow = glow.filter(ImageFilter.GaussianBlur(w_core * 1.1))
    core = Image.new('L', (S, S), 0)
    cd = ImageDraw.Draw(core)
    cd.line([p0, p1], fill=255, width=int(w_core))
    core = core.filter(ImageFilter.GaussianBlur(max(0.6, w_core * 0.12)))
    arr = np.asarray(im, np.float32) / 255
    g = np.asarray(glow, np.float32)[..., None] / 255
    c = np.asarray(core, np.float32)[..., None] / 255
    arr = arr + g * np.array([0.55, 0.65, 0.95]) * 0.55
    arr = arr * (1 - c) + c * np.array([1.0, 1.0, 1.0])
    # more, fainter trails crossing the frame at all angles (a real rejection map is full of them)
    # (x0, y0, x1, y1) in units of S, brightness, width in units of S
    extra = {
        'full': [((0.10, -0.02, 0.98, 0.72), 0.55, 0.008),
                 ((-0.02, 0.30, 1.02, 0.12), 0.40, 0.006),
                 ((0.62, -0.02, 0.48, 1.02), 0.45, 0.006),
                 ((-0.02, 0.80, 1.02, 0.95), 0.35, 0.005),
                 ((0.02, 0.05, 0.40, 1.02), 0.30, 0.005),
                 ((0.70, 1.02, 1.02, 0.35), 0.38, 0.006),
                 ((-0.02, 0.55, 0.60, -0.02), 0.28, 0.004),
                 ((0.25, 1.02, 1.02, 0.55), 0.30, 0.004),
                 ((0.86, -0.02, 0.92, 1.02), 0.32, 0.005)],
        'mid': [((0.10, -0.02, 0.98, 0.72), 0.55, 0.014),
                ((-0.02, 0.30, 1.02, 0.12), 0.45, 0.012),
                ((0.62, -0.02, 0.48, 1.02), 0.45, 0.012)],
        'tiny': [((0.10, -0.02, 0.98, 0.72), 0.55, 0.035)],
    }[detail]
    for (x0, y0, x1, y1), bri, wid in extra:
        t2 = Image.new('L', (S, S), 0)
        ImageDraw.Draw(t2).line([(x0 * S, y0 * S), (x1 * S, y1 * S)], fill=255, width=max(1, int(S * wid)))
        t2 = np.asarray(t2.filter(ImageFilter.GaussianBlur(max(0.5, S * wid * 0.25))), np.float32)[..., None] / 255
        arr = arr * (1 - bri * t2) + bri * t2
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))

    # --- the satellite at the head of the trail
    if detail != 'tiny':
        sat = Image.new('RGBA', (S, S), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sat)
        cx, cy = p1[0] + 0.045 * S, p1[1] - 0.042 * S
        u = 0.022 * S if detail == 'full' else 0.035 * S
        panel = (70, 120, 210, 255); frame = (210, 220, 235, 255)
        sd.rectangle([cx - 4.2 * u, cy - 1.1 * u, cx - 1.4 * u, cy + 1.1 * u], fill=panel, outline=frame, width=max(1, int(u * 0.25)))
        sd.rectangle([cx + 1.4 * u, cy - 1.1 * u, cx + 4.2 * u, cy + 1.1 * u], fill=panel, outline=frame, width=max(1, int(u * 0.25)))
        if detail == 'full':
            for k in (1, 2):
                x0 = cx - 4.2 * u + k * (2.8 * u / 3); x1 = cx + 1.4 * u + k * (2.8 * u / 3)
                sd.line([x0, cy - 1.1 * u, x0, cy + 1.1 * u], fill=frame, width=max(1, int(u * 0.15)))
                sd.line([x1, cy - 1.1 * u, x1, cy + 1.1 * u], fill=frame, width=max(1, int(u * 0.15)))
        sd.line([cx - 1.4 * u, cy, cx + 1.4 * u, cy], fill=frame, width=max(1, int(u * 0.35)))
        sd.rectangle([cx - 0.9 * u, cy - 0.9 * u, cx + 0.9 * u, cy + 0.9 * u], fill=(235, 200, 120, 255), outline=frame, width=max(1, int(u * 0.2)))
        ang = -np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        sat = sat.rotate(ang - 90 + 90, center=(cx, cy), resample=Image.BICUBIC)
        im = im.convert('RGBA'); im.alpha_composite(sat); im = im.convert('RGB')

    # --- rounded-square mask + thin rim
    mask = Image.new('L', (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.18), fill=255)
    out = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    rim = Image.new('RGBA', (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(rim).rounded_rectangle([1, 1, S - 2, S - 2], radius=int(S * 0.18), outline=(120, 130, 190, 160),
                                          width=max(1, S // 128))
    out.alpha_composite(rim)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    big = render(1024, 'full')
    big.resize((512, 512), Image.LANCZOS).save(os.path.join(OUT, 'icon.png'))
    mid = render(512, 'mid')
    tiny = render(256, 'tiny')
    frames = []
    for s in (256, 128, 64, 48, 32, 24, 16):
        src = big if s >= 128 else (mid if s >= 48 else tiny)
        frames.append(src.resize((s, s), Image.LANCZOS))
    frames[0].save(os.path.join(OUT, 'icon.ico'), sizes=[f.size for f in frames], append_images=frames[1:])
    # preview sheet
    sheet = Image.new('RGBA', (256 + 128 + 64 + 48 + 32 + 24 + 16 + 80, 256), (40, 40, 40, 255))
    x = 0
    for f in frames:
        sheet.alpha_composite(f, (x, 0)); x += f.size[0] + 10
    sheet.save(os.path.join(OUT, 'icon_preview.png'))
    print('wrote', os.listdir(OUT))


if __name__ == '__main__':
    main()
