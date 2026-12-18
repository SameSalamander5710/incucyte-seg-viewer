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
