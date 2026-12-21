# Incucyte toolkit

Analysis toolkit for **Incucyte archive** images (Phase + fluorescence): interactive segmentation with parallel export,
followed by separate tools that build on the exported results. Each tool is one numbered notebook:

| Notebook | Tool | Status |
|---|---|---|
| `notebooks/00_home.ipynb` | Start page: what is in `Archived_Data/` and `Exports/` | available |
| `notebooks/01_segmentation.ipynb` | Interactive thresholding / segmentation, parallel export of objects + masks | available |
| `notebooks/02_plot_results.ipynb` | Counts (and other metrics) vs time, wells / groups, error bars, legend | available |
| `notebooks/03_colocalization.ipynb` | Overlap of objects between channels, counts vs time | available |
| `notebooks/04_tracking.ipynb` | Tracking individual cells (design open, see `docs/tracking_design.md`; needs stabilization first) | placeholder |
| `notebooks/05_video_export.ipynb` | mp4 with phase + fluorescence overlays, masks, time stamp, scale bar, crop | available |
| `notebooks/07_custom_analysis.ipynb` | Your own statistics / plots on any result folder, saved like the other results | starter |

Tools never import each other; they exchange data through result folders (`Exports/`, `Analysis/`), so a new tool can be
added without touching the old ones. See `docs/architecture.md` and `docs/adding_a_tool.md`.

## Quick start

1. Unzip your Incucyte archive into `Archived_Data/` (or just drop the `.zip` there - it is unzipped for you).
2. **Windows:** double-click `launch_windows.bat`. **Mac/Linux:** `bash launch_mac_linux.sh`.
   (First run creates a private environment and installs the requirements; JupyterLab then opens `notebooks/00_home.ipynb`.)
   Manual alternative: `pip install -r requirements.txt` then `jupyter lab notebooks/00_home.ipynb`.
3. Open `01_segmentation.ipynb`, run the first code cell. Tune on the **Segmentation** tab, export on the **Export** tab.

Needs Python >= 3.10.

Where things go (all inside the repo folder, all git-ignored): raw data in `Archived_Data/`, segmentation runs in `Exports/<run>/`,
downstream results in `Analysis/<tool>/<name>/` (plots, colocalization, ...), videos in `Videos/<name>/`. Nothing is ever overwritten:
each run gets its own folder, and every folder has a `params.json` with the exact settings used.

## 01 - Segmentation

Interactive thresholding / segmentation with a live preview (channel / well / position / time point / threshold /
splitting / min/max size / zoom/pan) and **Apply to selection & export** for any set of channels/wells/positions/time points
on N CPU cores. Output is tidy CSV (one row per object, plus plate-map annotations), a per-image summary and the exact
settings used. Tick *also save label masks* if you plan to use the colocalization or video tools.

## 02 - Plot results

Plots a metric against time from any result folder with a `summary_per_image.csv`:

* **one per well** - error bars (SD / SEM / min-max) are over the images (positions) of the well;
* **one per well+position** - every field of view separately;
* **one per group of wells** - groups typed as `Control: B2, B3, C2-C4` or built from plate-map columns (compound, cell type, ...).
  Each well is first averaged over its positions and the error bars are over the **wells** of the group (or over all images).
* metrics: object count, area fraction (~ confluence), mean area/intensity ..., or a **gated count** (`mean_intensity > 500 and area_px < 300`);
  optional fold change vs the first time point; fixed y-axis range, legend, colours, size, error style are adjustable.
* **Save** writes `Analysis/plots/<name>/` with the figure (png/svg/pdf), `plot_data.csv` (exactly what was drawn) and `params.json`.

## 03 - Colocalization

Compares the **masks of two channels from finished segmentation runs** (so each channel keeps the threshold/splitting tuned for it
in notebook 01; masks are read from the run or re-created from its saved settings). Two objects colocalize when they overlap by at
least N pixels and by a minimum fraction (of the smaller / A / B / larger object, or IoU). The preview shows A (red), B (green) and the
colocalized objects outlined. Export several channel pairs at once, in parallel, to `Analysis/colocalization/<name>/`:
`summary_per_image.csv` (`n_A, n_B, n_coloc_A, n_coloc_B, frac_A_coloc, overlap_px ...`), `pairs.csv` and `objects_coloc.csv`.
The last cell of the notebook (and notebook 02) plots e.g. `n_coloc_A` vs time with the same grouping/error-bar options.

## 05 - Video export

mp4 per well/position: the phase image as grey base with each fluorescence channel laid over it in a colour of your choice
(blend modes `alpha`, `screen`, `add`; display ranges fixed over the whole video, or set manually; gamma and opacity per channel).
Optional **mask layers** from segmentation runs (outline / fill / both, colour, line width, opacities), **time stamp**
(`hh:mm`, `d hh:mm`, hours, clock time or a custom format; 0 = first scan of the archive or first video frame) and a **scale bar**
whose pixel size is read from the archive (`Diag.zip`, e.g. 1.24 um/pixel at 10x; can be overridden). FPS, quality (CRF) and output
size are adjustable, frames are rendered in parallel, and a live preview shows any frame with the same settings.
A **crop** (pixels to cut from each of the four edges) can be typed or drawn with the mouse on a picture of the frame (needs `ipympl`).
Output: `Videos/<folder>/<well>_pos<n>.mp4` + `params.json`. Encoding uses ffmpeg via the `imageio-ffmpeg` package (installed with the requirements).

## Expected data layout

```
Archived_Data/<anything>/EssenFiles/ScanData/<YYMM>/<DD>/<HHMM>/<vessel>/<Well>-<Position>-<Channel>.tif
Archived_Data/<anything>/EssenFiles/PlateMaps/<id>.PlateMap          (optional, adds cell type / compound columns)
```

* Channels seen in the sample: `Ph`, `C2`, `C3`, `Seed`. Friendly names live in `CHANNEL_LABELS` in
  `incucyte/core/archive.py` (**`C2 = Orange`, `C3 = NIR` is an assumption** - edit if your instrument differs).
* Each TIFF is a multi-page *pyramid*; only page 0 (full resolution) is read. Fluorescence is **16-bit**, phase 8-bit,
  so thresholds are in raw intensity units (not clipped to 0-255).
* Time points = distinct scan times of a vessel (`tp_idx` 0, 1, 2 ...); `elapsed_h` is hours since the vessel's first
  scan in the archive (not since seeding).
* If there is exactly one plate map it is applied automatically; otherwise choose it on the Export tab.

## Segmentation controls

| Step | Control | What it does |
|---|---|---|
| Pre-process | **bg flatten px** | Removes uneven illumination (block-median background, scale in px; 0 = off). Use a few cell diameters, e.g. 64-200. |
| | **smooth sigma** | Gaussian smoothing before thresholding. |
| | **polarity** | `above` (fluorescence), `below`, `deviation` = \|image - background\| (phase contrast). |
| Threshold | **thr mode** | `manual` (fixed value - best for comparing time points/wells) or per-image `otsu` / `li` / `triangle`. **use auto value as manual** copies the current auto value into the slider. The histogram panel shows the threshold line. |
| Split touching cells | **split by** | `none`, `intensity` (bright cores; best for nuclei), `distance` (shape only), `combined`. |
| | **split dip %** | Two peaks count as two cells only if the valley between them is at least this % lower than the dimmer peak. `0` = split at every local peak. Continuous replacement for the integer "min distance". |
| | **seed sigma** | Extra smoothing of the seed map (float px). `0` = most sensitive. |
| | **min dist px** | Optional minimum spacing between seeds; **0 is allowed** (no constraint). |
| Clean-up | **fill holes / open / close** | Fill holes in the mask, remove specks (open), join broken outlines (close - useful on phase). |
| Filter | **min / max area, exclude border** | Object size window; optionally drop objects touching the image edge. |

**Cells stuck together?** Try in this order: `split by = intensity` -> lower **split dip %** -> lower **seed sigma** ->
raise the **threshold** (bright cores separate first). Settings are remembered **per channel**; the export uses each
selected channel's own settings. Phase-contrast thresholding is crude (it finds high-contrast round cells, not flat
spread cells) - treat it as a starting point.

## Export

`Exports/<run name>/` (a new folder per run; nothing is overwritten):

| File | Content |
|---|---|
| `objects_all.csv` | One row per object, all images. |
| `summary_per_image.csv` | One row per image: `n_objects`, `total_area_px`, `area_fraction` (~confluence), `mean/median_area_px`, `threshold_used`, ... |
| `objects/<channel>/<well>_pos<n>/objects.csv` | Same objects split per well/position/channel. |
| `masks/...tif` | Label images (only if "save label masks" is ticked). |
| `params.json` | Selection, per-channel settings, versions - for reproducibility. |
| `errors.csv` | Only if some images failed (the run continues). |

`objects_all.csv` columns: `archive, vessel, channel, channel_label, well, position, tp_idx, timestamp, elapsed_h,
object_id, area_px, centroid_x_px, centroid_y_px, equiv_diameter_px, major_axis_px, minor_axis_px, eccentricity,
solidity, perimeter_px, mean_intensity, max_intensity, min_intensity, integrated_intensity` (intensities measured on
the **raw** image), then `area_um2, equiv_diameter_um` if you enter um/pixel, then plate-map columns
(`cell_type, seeding_density, compound, compound_conc, growth_condition, ...`).

## Performance

* Only page 0 of each TIFF is read; arrays are float32; the preview caches results so zoom/pan/contrast don't re-segment.
* Splitting runs the dip test only on blobs that actually contain >= 2 peaks.
* Export uses `joblib` processes (**CPU workers** slider, default 8, capped at your core count). Work is cut into chunks
  of consecutive time points; each worker writes its own part file and returns only a few numbers, so memory stays flat on
  large datasets. A single 1408x1040 image takes roughly 0.3-0.7 s per core.

## Layout

```
notebooks/    00_home ... 07_custom_analysis   thin notebooks (bootstrap cell + one launch call)
incucyte/
  core/          archive, metadata, paths, results   (L0: shared foundation)
  segmentation/  pipeline, batch, masks, preview     (L1)
  analysis/      time series, colocalization, ...    (L2)
  video/         compositing, overlays, mp4          (L2)
  ui/            ipywidgets front-ends               (L3, one per notebook)
docs/         architecture.md, results_contract.md, adding_a_tool.md
tests/        pytest, uses a synthetic archive (no real data needed): pip install -r requirements-dev.txt; pytest
```

A module may import only from layers below it, and tools in the same layer never import each other
(enforced by `tests/test_architecture.py`). The logic is UI-free, so another front end (napari, a CLI, Voila) can reuse it.

## Known limitations / ideas

* No object tracking across time points yet (see docs/ for the open design questions).
* Thresholds are global per channel; no per-well overrides.
