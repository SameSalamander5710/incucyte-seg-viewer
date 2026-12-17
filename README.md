# incucyte-seg-viewer

Interactive thresholding / segmentation of **Incucyte archive** images (Phase + fluorescence channels), with a
parallel batch export of per-object measurements for downstream statistics.

* Reads the archive exactly as the instrument exports it - no renaming or conversion.
* Live preview: channel / well / position / time point / threshold / splitting / min/max size / zoom/pan.
* **Apply to selection & export**: any set of channels/wells/positions/time points, on N CPU cores.
* Output is tidy CSV (one row per object, plus plate-map annotations) + per-image summary + the exact settings used.

## Quick start

1. Unzip your Incucyte archive into `Archived_Data/` (or just drop the `.zip` there - it is unzipped for you).
2. **Windows:** double-click `launch_windows.bat`. **Mac/Linux:** `bash launch_mac_linux.sh`.
   (First run creates a private environment and installs the requirements; JupyterLab then opens the notebook.)
   Manual alternative: `pip install -r requirements.txt` then `jupyter lab Incucyte_Segmentation_Viewer.ipynb`.
3. Run the first code cell. Tune on the **Segmentation** tab, export on the **Export** tab.

Needs Python >= 3.10.

## Expected data layout

```
Archived_Data/<anything>/EssenFiles/ScanData/<YYMM>/<DD>/<HHMM>/<vessel>/<Well>-<Position>-<Channel>.tif
Archived_Data/<anything>/EssenFiles/PlateMaps/<id>.PlateMap          (optional, adds cell type / compound columns)
```

* Channels seen in the sample: `Ph`, `C2`, `C3`, `Seed`. Friendly names live in `CHANNEL_LABELS` in
  `incucyte_seg/archive.py` (**`C2 = Orange`, `C3 = NIR` is an assumption** - edit if your instrument differs).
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
incucyte_seg/archive.py       find/parse archive, plate map, read images
incucyte_seg/segmentation.py  SegParams + segment() + measure_objects()   (pure functions)
incucyte_seg/batch.py         parallel export
incucyte_seg/preview.py       matplotlib preview figure
incucyte_seg/viewer.py        ipywidgets UI (the only UI-specific part)
tests/                        pytest, uses a synthetic archive (no real data needed): pip install -r requirements-dev.txt; pytest
```

Because the logic is UI-free, another front end (napari, a CLI, Voila) can reuse `archive`/`segmentation`/`batch` as is.

## Known limitations / ideas

* No object tracking across time points yet (objects are independent per frame).
* Thresholds are global per channel; no per-well overrides.
