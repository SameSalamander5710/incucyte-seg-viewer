# Result folder contract

Every tool output is a folder with a `params.json` header (written with `incucyte.core.results.write_meta`):

```json
{
  "kind": "segmentation",
  "schema_version": 2,
  "created": "2026-12-18T10:15:00",
  "incucyte_version": "0.2.0",
  "python": "3.12.4",
  "sources": [{"run": "Exports/run_20261218", "kind": "segmentation", "channel": "C2"}],
  "...": "tool specific fields"
}
```

* `kind` names the producer: `segmentation`, `colocalization`, `plots`, `tracking`, ...
* `sources` lists the result folders it was built from (empty for segmentation, which reads the archive).
* Bump `SCHEMA_VERSION` in `core/results.py` when a **breaking** change is made to any table; loaders should keep
  reading older versions. Folders written by v0.1 (no `kind`) are read as segmentation runs.
* Folders are never overwritten: `new_run_dir` refuses to reuse a non-empty folder.

## Segmentation run: `Exports/<run>/`

| File | Content |
|---|---|
| `params.json` | header + `vessel_key`, `selection` (channels, wells, positions, time-point range), `params_by_channel` (all settings), `pixel_size_um`, counts |
| `objects_all.csv` | one row per object: `archive, vessel, channel, channel_label, well, position, tp_idx, timestamp, elapsed_h, object_id`, shape/intensity measurements, plate-map columns |
| `summary_per_image.csv` | one row per image: same ids + plate-map columns + `n_objects, total_area_px, area_fraction, mean_area_px, median_area_px, mean_object_intensity, threshold_used, background_level, image_mean, seconds` + plate-map columns |
| `objects/<channel>/<well>_pos<n>/objects.csv` | the objects table split per well/position/channel |
| `masks/<channel>/<well>_pos<n>/tp<idx>.tif` | label images (optional) |
| `errors.csv` | only if images failed |

Join key between images, runs and channels: `(vessel_key, well, position, tp_idx)` - `tp_idx` is the index of the scan
time within the vessel, identical for every channel and every run built from the same archive.

## Plot-able tables

Notebook 02 accepts any `summary_per_image.csv` that has `channel, well, position, tp_idx, elapsed_h` and at least one numeric
metric column (e.g. `n_objects`). Other tools can therefore feed it by writing the same shape (colocalization does).

## Plot folder: `Analysis/plots/<name>/`

`figure.png|svg|pdf`, `plot_data.csv` (`series, tp_idx, x, mean, err, err_lo, err_hi, n` - exactly what was drawn) and
`params.json` (`kind: "plots"`, the full `spec`, the gate query, `sources`).

## Colocalization run: `Analysis/colocalization/<name>/`

| File | Content |
|---|---|
| `params.json` | header, `vessel_key`, `jobs` (label, A and B = run + channel, criteria `min_px`/`metric`/`min_frac`), `selection`, `sources` (the segmentation runs) |
| `summary_per_image.csv` | one row per image and channel pair: id columns + plate-map columns, `channel` = `"A~B"`, `n_A, n_B, n_coloc_A, n_coloc_B, n_pairs, n_A_only, n_B_only, frac_A_coloc, frac_B_coloc, area_A_px, area_B_px, overlap_px, overlap_area_fraction, mask_jaccard` (plot-able in notebook 02) |
| `pairs.csv` | every overlapping (A object, B object): `a_id, b_id, overlap_px, area_a, area_b, frac_a, frac_b, frac_min, frac_max, iou, coloc` |
| `objects_coloc.csv` | every object of A and B: `role` (A/B), `channel_src`, `object_id, area_px, n_partners, best_partner_id, best_overlap_px, best_iou, coloc` - join to `objects_all.csv` of the segmentation run on `well, position, tp_idx, channel_src=channel, object_id` |

## Video folder: `Videos/<name>/`

`<well>_pos<n>.mp4` files and `params.json` (`kind: "video"`, the full `spec` = channels, colours, ranges, masks, time stamp and
scale-bar settings, per-video info incl. the pixel size used; `sources` = the segmentation runs used for masks).

## Stabilization run: `Analysis/stabilization/<name>/`

Per-frame x/y offsets and a common crop for each well/position, so other tools can use stabilized frames and coordinates
(`incucyte.core.stabilization.StabilizationSet` reads and applies them).

| File | Content |
|---|---|
| `params.json` | header (`kind: "stabilization"`), `vessel_key`, the convention below, and how the numbers were made (method, settings) |
| `offsets.csv` | one row per frame: `vessel_key, well, position, tp_idx, dx, dy, source, quality, ok`; `source` = `auto` / `manual` / `aligner` / `interp` |
| `units.csv` | one row per well/position: `height, width` (raw image), `crop_left, crop_right, crop_top, crop_bottom`, `out_height, out_width`, `method`, `channel` (image used for the estimate) |

Convention: `(dx, dy)` is the shift to **apply** to the frame to line it up with the reference: `aligned[y, x] = frame[y - dy, x - dx]`
(`dx > 0` moves the content right, `dy > 0` down). The crop is cut from the aligned frame (same size as the raw frame). A point at
`(x, y)` in a raw frame is at `(x + dx - crop_left, y + dy - crop_top)` in the stabilized view. Integer offsets are applied by slicing (pixel values unchanged);
fractional ones by bilinear interpolation. The same offsets apply to every channel of the same well/position/time point.
