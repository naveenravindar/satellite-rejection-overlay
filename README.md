<p align="center"><img src="assets/icon.png" width="128" alt="Satellite Rejection Overlay icon"></p>

# Satellite Rejection Overlay

Turns PixInsight rejection maps into a clean image of **just the satellite trails**: no stars,
no nebula, no noise, on a black background. Use it as an overlay, a mask, or just to see how
many satellites crossed your integration.

**[⬇ Download the latest Windows release](../../releases/latest)**: a single `.exe`, nothing to install.
**[📖 How-to guide](https://naveenravindar.github.io/satellite-rejection-overlay/)**: step-by-step, with examples
and how to overlay the trails on your image in Photoshop.

## What it takes

Linear **FITS** (`.fit` `.fits` `.fts`) or **XISF** (`.xisf`) files, either:

- **Rejection maps** from ImageIntegration (the high-rejection map), or
- **Integrated masters** with the rejection maps embedded. WBPP and ImageIntegration do this
  when *Generate rejection maps* is on. Tick **Inputs are masters** and the high-rejection map
  is pulled out of each master automatically.

Several files (e.g. L, R, G, B) can be combined into one overlay. They must be the same size,
which means registered to the same reference.

## How to use

1. Run `SatelliteRejectionOverlay.exe`.
2. Drag your rejection maps or masters into the window.
3. Choose **Combine**: *Max* (brightest trail per pixel) or *Sum* (add all trails).
4. Choose the output: **16-bit PNG (stretched)**, ready to view, or **16-bit TIFF (linear)**
   for further processing.
5. Click **Run** and pick where to save. It takes roughly 15–40 s per 6248×4176 map.

The preview zooms with the mouse wheel and pans by dragging. Double-click to fit.

### Step 2: add the trails to your finished image

Click **Add to image →** and drop in your finished image (TIFF, PNG, JPG, XISF or FITS). The
trails are linear-added (Photoshop's *Linear Dodge (Add)*) and placed automatically:

- **Both files plate-solved** (e.g. an XISF from PixInsight): exact placement, even after
  cropping, rotating, mirroring or resizing.
- **Pixel scale known in both**: rescaled and centred.
- **Otherwise**: same scale with the centres matched. Set *Image was rotated / mirrored* if you
  flipped it during processing, and use *Advanced* for X/Y offset, fine rotation and scale.

No finished image yet? If step 1 ran on masters, **Use autostretched masters** builds a quick
auto-stretched image from them (R/G/B → colour, Ha/OIII/SII → SHO/HOO, otherwise mono) with
exact placement.

Adjust the opacity and trail colour in the live preview, then save as 16-bit TIFF, 16-bit PNG
or JPG. The original is never overwritten and its colour profile is kept.

> Windows SmartScreen may warn that the app is unrecognised because it isn't code-signed.
> Click **More info → Run anyway**.

### Command line

```
SatelliteRejectionOverlay.exe --cli [--png] [--sum] [--masters] [-o output] file1.xisf file2.xisf ...
```

## How it works

1. Background and noise are normalised, which removes nebula plateaus and gradients.
2. An oriented line filter followed by a Hough transform finds trail candidates. Stars are
   suppressed because they only light up a short part of a line.
3. Each candidate is fitted along its whole length. Gentle curvature from lens distortion is
   allowed. Each trail is tested against parallel offset lines so noise isn't mistaken for a
   trail.
4. Gaps along a trail are bridged up to 500 px, and further where a trail crosses a bright or
   dark nebula region, since trails leave no mark in the rejection map there.
5. Trails are drawn from their measured width and brightness, so no star pixels are copied,
   then given soft edges and a tone curve.

## Building from source

Requires Python 3.12+ on Windows.

```powershell
python -m venv $env:LOCALAPPDATA\satoverlay\venv
& $env:LOCALAPPDATA\satoverlay\venv\Scripts\python.exe -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\build.ps1      # -> dist\SatelliteRejectionOverlay.exe
```

Run without building: `python app.py` (GUI) or `python -m satoverlay.cli --help`.
See [DEVELOPMENT.md](DEVELOPMENT.md) for the code layout and notes.

## License

[MIT](LICENSE)
