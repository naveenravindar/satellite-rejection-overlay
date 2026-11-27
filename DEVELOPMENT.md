# Development notes

## Layout
| Path | What |
|---|---|
| `app.py` | Entry point: GUI by default, `--cli ...` for headless batch runs |
| `satoverlay/detect.py` | Trail extraction (`extract_trails`) and output scaling/look (`finish`) |
| `satoverlay/pipeline.py` | Size check, then per-file extraction, combine (max/sum), finish, save |
| `satoverlay/imageio.py` | FITS reader (no astropy), XISF via `xisf`, embedded rejection-map lookup, 16-bit TIFF/PNG writers |
| `satoverlay/gui.py` | PySide6 window |
| `satoverlay/cli.py` | `python -m satoverlay.cli` |
| `tools/make_icon.py` | Generates `assets/icon.ico` / `icon.png` |
| `build.ps1` | PyInstaller single-file build (`-Dist <folder>` to build elsewhere) |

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
