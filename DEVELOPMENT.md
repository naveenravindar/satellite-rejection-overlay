# Development notes

## Layout
| Path | What |
|---|---|
| `app.py` | Entry point: GUI by default, `--cli ...` for headless batch runs |
| `satoverlay/detect.py` | Trail extraction (`extract_trails`) and output scaling/look (`finish`) |
| `satoverlay/pipeline.py` | Size check, then per-file extraction, combine (max/sum), finish, save |
| `satoverlay/imageio.py` | FITS reader (no astropy), XISF via `xisf`, embedded rejection-map lookup, stack metadata and geometry JSON, colour readers, 16-bit TIFF/PNG writers (incl. native 16-bit RGB PNG) |
| `satoverlay/geometry.py` | Overlay→image placement: plate solution (PixInsight control points / FITS TAN WCS), pixel scale, centring; manual adjustments; warp |
| `satoverlay/stretch.py` | STF-style autostretch; quick colour/mono image from the masters' integration images (filter from the FILTER keyword or file name) |
| `satoverlay/compose.py` | Linear add (Linear Dodge), placement plus adjustments, fast preview cache |
| `satoverlay/gui.py` | PySide6 window: tab 1 extracts trails, tab 2 adds them to an image |
| `satoverlay/cli.py` | `python -m satoverlay.cli` |
| `satoverlay/__init__.py` | Version (`__version__`) |
| `assets/icon.ico`, `assets/icon.png` | App icon: embedded in the exe / used for the window and taskbar |
| `docs/index.html`, `docs/img/` | How-to guide served by GitHub Pages (`.nojekyll`); bump `?v=N` on images you replace |
| `tools/make_icon.py` | Generates `assets/icon.ico` / `icon.png` |
| `build.ps1` | PyInstaller single-file build (`-Dist <folder>` to build elsewhere) |
| `requirements.txt` | Pinned dependencies (PySide6_Essentials only, not the full PySide6) |

## Things worth knowing
- **Input values** are rejected-frame fractions (k/N). A one-frame trail is about 1/N, so
  brightness differs between stacks with different frame counts. No normalisation is applied,
  on purpose.
- **Masters**: WBPP masters hold the images `integration`, `rejection_low` and
  `rejection_high`. The high map is used. FITS masters are searched by `EXTNAME`.
- **Nebula regions** (smoothed background over 1.75× or under 1/1.75× the frame median, large
  areas only) allow long gap bridging, because trails don't register there.
- **Curved trails**: long trails bow by several px from distortion, so each trail is a straight
  line plus a low-order polynomial offset. Without this, trail ends get dropped.
- **Significance** is tested against the identical statistic on parallel lines offset ±12/±19 px.
  A simpler reference was biased and let noise lines through.
- **Placement (tab 2)**: saved overlays carry the stack geometry (size, pixel scale, up to 400
  plate-solve control points) as JSON in the PNG text chunk / TIFF description (`satoverlay` key).
  With control points in both files, both sets are projected onto a common tangent plane,
  polynomials are fitted, and a single affine is fitted overlay→image. A finished image is a
  geometric transform of the stack, so an affine is exact. PixInsight control points use
  top-down coordinates with pixel centres at +0.5. Manual orientation applies rotation, then
  mirroring.
- **Threads, not processes**: numpy/scipy release the GIL, and multiprocessing with large
  arrays fails on Windows.
- **PNG look** (`LOOK_*` in detect.py) was fitted to a hand-edited target: σ=1 blur, then a
  tone curve. The TIFF output skips the curve and stays linear.
- **Packaging**: `xisf` needs `--copy-metadata xisf`. Install only `PySide6_Essentials`
  (uninstalling the `PySide6` metapackage breaks QtWidgets).

## Verifying changes
Run on a few maps, then do the **residual test**: black out the detected trails (dilated a few
px) in the raw map and look for leftover lines. Anything still visible is a miss. Also check a
full-res crop through a nebula for continuity, and a dense parallel bundle to make sure lines
aren't merged.
