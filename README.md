<p align="center"><img src="assets/icon.png" width="128" alt="Satellite Rejection Overlay icon"></p>

# Satellite Rejection Overlay

Shows off every satellite that crossed your integration. It pulls a clean image of
**just the satellite trails** out of PixInsight rejection maps (no stars, no nebula, no noise),
then **adds them onto your finished image**, lined up automatically, and **classifies each
trail** by orbit family (Starlink, OneWeb, Kuiper, geostationary and more).

**[⬇ Download the latest Windows release](../../releases/latest)**: a single `.exe`, nothing to install (Windows 10/11, 64-bit).
If the exe shows a "Failed to start embedded python interpreter" error, download
`SatelliteRejectionOverlay-folder.zip` from the same release instead (see below).
**[📖 How-to guide](https://naveenravindar.github.io/satellite-rejection-overlay/)**: step-by-step, with examples.

<p align="center"><img src="docs/img/photo_add.jpg" width="820" alt="M42 with the satellite trails from its rejection maps added on top"></p>

| Rejection map (input) | Extracted trails (step 1) |
|---|---|
| <img src="docs/img/before.jpg" alt="Raw high-rejection map of M42"> | <img src="docs/img/after.jpg" alt="Extracted satellite trails, white on black"> |

## What it takes

Linear **FITS** (`.fit` `.fits` `.fts`) or **XISF** (`.xisf`) files, either:

- **Rejection maps** from ImageIntegration (the high-rejection map), or
- **Integrated masters** with the rejection maps embedded. WBPP and ImageIntegration do this
  when *Generate rejection maps* is on. Tick **Inputs are masters** and the high-rejection map
  is pulled out of each master automatically.

Several files (e.g. L, R, G, B) can be combined into one overlay. They must be the same size,
which means registered to the same reference.

## Step 1: extract the trails

1. Run `SatelliteRejectionOverlay.exe`.
2. Drag your rejection maps or masters into the window.
3. Choose **Combine**: *Max* (brightest trail per pixel) or *Sum* (add all trails).
4. Choose the output: **16-bit PNG (stretched)**, ready to view, or **16-bit TIFF (linear)**
   for further processing.
5. Click **Run** and pick where to save. It takes roughly 15 to 40 s per 6248×4176 map.

The preview zooms with the mouse wheel and pans by dragging. Double-click to fit.
Saved overlays also store the stack's size, pixel scale and plate solution for step 2.

## Step 2: add the trails to your image

Click **Add to image →** and drop in your finished image (TIFF, PNG, JPG, XISF or FITS). The
trails are linear-added (Photoshop's *Linear Dodge (Add)*) and placed automatically:

| Your files have | Placement |
|---|---|
| ✔ A plate solution in both (e.g. an XISF from PixInsight) | Exact, even after cropping, rotating, mirroring or resizing |
| ◐ A pixel scale in both (XPIXSZ / FOCALLEN) | Rescaled and centred |
| ◯ No metadata (e.g. a TIFF or JPG export) | Same scale, centres matched |

Set **Image was rotated / mirrored** if you flipped the image during processing, and use
**Advanced** for X/Y offset, fine rotation and scale. Adjust the **opacity** and **trail colour**
in the live preview, then save as **16-bit TIFF**, **16-bit PNG** or JPG. The original is never
overwritten and its colour profile is kept.

**No finished image yet?** If step 1 ran on masters, **Use autostretched masters** builds a
quick auto-stretched image from them (R/G/B → colour, Ha/OIII/SII → SHO/HOO, otherwise mono) and
places the trails exactly.

<p align="center"><img src="docs/img/app_overlay.jpg?v=3" width="820" alt="The Add to image tab with a cropped, plate-solved M42 and the trails placed automatically"></p>

## Step 3: classify the satellites

Each satellite family crosses a patch of sky at its own angle, set by its orbit's inclination
and altitude. Tab **3 · Classify** measures every trail's position angle on the sky and compares
it with the angles each family would show over your field during your observing dates (field
above 15°, Sun below −10°, satellite sunlit).

1. **Plate solution**: taken from the files (plate-solved masters), or click
   **Plate-solve with astrometry.net** with your free
   [API key](https://nova.astrometry.net/api_help). The upload is private.
2. **Dates and site (UTC)** fill in from the file metadata when available. Otherwise the date
   fields are outlined in red. Your site is never written into saved files.
3. Click **Classify trails**: a colour-coded trail map, a polar plot of trail angles, and a
   table with the most likely family, the others that also fit, and the matching low-orbit
   inclinations. Export it as CSV.
4. **Overlay on image** adds the class-coloured trails onto your finished image or the
   autostretched masters, right in this tab. They're also offered in step 2 for manual
   alignment.

Families: Starlink (53°, 43°, 70°, polar), OneWeb, Amazon Kuiper, Qianfan, sun-synchronous,
space stations, GNSS, geostationary and drifting GSO. On the M42 masters, the bundle of
parallel east to west trails comes out as geostationary (27 trails at PA 89.1° to 90.0°). Orbits
with nearly the same inclination, such as the near-polar families, can't be told apart by angle
alone, so the table lists every family that fits.

<p align="center"><img src="docs/img/app_classify.jpg?v=1" width="820" alt="The Classify tab: M42 trails coloured by orbit family, a polar plot of trail angles and the results table"></p>

> Windows SmartScreen may warn that the app is unrecognised because it isn't code-signed.
> Click **More info → Run anyway**.

> **The exe won't start?** An error such as *"Failed to start embedded python interpreter:
> Failed to import encodings module"* means the single exe couldn't unpack itself into your
> temp folder. Antivirus software or low disk space on C: is the usual cause. Download
> `SatelliteRejectionOverlay-folder.zip` from the release instead, right-click it,
> **Extract All**, and run `SatelliteRejectionOverlay.exe` inside the extracted folder. It
> doesn't unpack anything at start-up. Keep the exe next to its `_internal` folder.

### Command line (step 1)

```
SatelliteRejectionOverlay.exe --cli [--png] [--sum] [--masters] [-o output] file1.xisf file2.xisf ...
```

## How it works

**Finding trails**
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

**Placing them on your image**: when both files are plate-solved, their control points are
projected onto a common tangent plane and a single affine transform (scale, rotation, mirror,
offset) is fitted between the stack and your image. That's exact for any crop, rotation or
resample of the stack. Without a solution, the pixel scale or image centres are used instead.

**Classifying them**: each trail's direction is turned into a sky position angle through the
plate solution. For each orbit family, a circular orbit crossing that point on the sky has a
known heading. The predicted streak is the satellite's motion minus the observer's (Earth
rotation), projected across the line of sight, evaluated over the observing dates whenever the
field is up, the sky is dark and the satellite is sunlit. A trail matches a family when its angle
falls within the tolerance of a prediction. Ties go to the family with more objects in orbit.

## What's in this repo

```
app.py                  entry point: GUI, or --cli for batch runs
satoverlay/
  detect.py             trail detection and the output look
  pipeline.py           read → extract → combine (max/sum) → save
  imageio.py            FITS / XISF / TIFF / PNG / JPG reading and writing, embedded rejection maps
  geometry.py           placing the trails on an image (plate solution, pixel scale, centring)
  compose.py            linear add (Linear Dodge) and the live preview
  stretch.py            quick autostretch of the masters
  classify.py           trail position angles and orbit-family prediction (step 3)
  astrometry_net.py     plate solving through the astrometry.net API (step 3)
  gui.py                the window: tab 1 Extract trails, tab 2 Add to image, tab 3 Classify
  cli.py                command-line interface
assets/                 app icon (.ico for the exe, .png for the window)
docs/                   the how-to guide (GitHub Pages) and its images
tools/make_icon.py      regenerates the icon
build.ps1               builds dist\SatelliteRejectionOverlay.exe with PyInstaller
requirements.txt        pinned Python dependencies
DEVELOPMENT.md          code notes for contributors
```

## Building from source

Requires Python 3.12+ on Windows.

```powershell
python -m venv $env:LOCALAPPDATA\satoverlay\venv
& $env:LOCALAPPDATA\satoverlay\venv\Scripts\python.exe -m pip install -r requirements.txt
powershell -ExecutionPolicy Bypass -File .\build.ps1      # -> dist\SatelliteRejectionOverlay.exe
powershell -ExecutionPolicy Bypass -File .\build.ps1 -Folder   # also dist\SatelliteRejectionOverlay-folder.zip
```

Run without building: `python app.py` (GUI) or `python -m satoverlay.cli --help`.
See [DEVELOPMENT.md](DEVELOPMENT.md) for the code layout and notes.

## License

[MIT](LICENSE)
