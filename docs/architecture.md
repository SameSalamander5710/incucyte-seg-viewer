# Architecture

The toolkit is a set of **independent tools** (one numbered notebook each) that hand data to each other
through **result folders on disk**. Adding a new tool never requires touching an old one.

## Folders

```
Archived_Data/            raw Incucyte archives (input, git-ignored)
Exports/<run>/            segmentation runs (notebook 01)
Analysis/<tool>/<name>/   outputs of downstream tools: plots, colocalization, tracking ...
Videos/                   exported mp4 files
notebooks/                00_home, 01_segmentation, 02_plot_results, 03_colocalization,
                          04_tracking, 05_video_export, 07_custom_analysis   (thin: they only call incucyte.ui.*)
incucyte/                 the Python package (below)
docs/                     this file, results_contract.md, adding_a_tool.md, tracking_design.md
tests/                    pytest; uses a synthetic archive, no real data needed
```

## Package layers

```
L3  incucyte/ui/            ipywidgets front-ends, one module per notebook
L2  incucyte/analysis/      timeseries.py  colocalization.py  tracking/ (placeholder, see tracking_design.md)
    incucyte/video/         compose.py  overlays.py  render.py
L1  incucyte/segmentation/  pipeline.py  batch.py  masks.py  preview.py
L0  incucyte/core/          archive.py  metadata.py  paths.py  results.py  stabilization.py
```

Rules (checked by `tests/test_architecture.py`):

1. A module imports only from layers **below** its own (L3 -> L2 -> L1 -> L0).
2. Packages in the **same** layer never import each other (e.g. `analysis` and `video`; inside `ui`, modules may only share
   `ui/common.py`). If two tools need the same code, it moves down a layer (or the tools exchange files instead).
3. L0-L2 contain no widget code, so any other front end (CLI, napari, Voila) can reuse them.
4. Tools communicate **only through result folders** (see `results_contract.md`).

## Data flow

```
Archived_Data --(01)--> Exports/<run>  --(02)--> Analysis/plots/<name>      (figures + plotted data)
                              |--------(03)--> Analysis/colocalization/<name>  --(02)--> plots
                              |--------(04)--> Analysis/tracking/<name>        (later)
Archived_Data + Exports/<run> --(05)--> Videos/*.mp4
```

Notebook 02 can plot any result folder that has a `summary_per_image.csv` with the standard columns,
which is why colocalization results can be plotted with the same tool as segmentation counts.

## Masks

Tools that need label images (03, 05, later 04) use `incucyte.segmentation.masks.LabelSource`: it reads
`Exports/<run>/masks/` when the run was exported with "save label masks", otherwise it re-creates the
masks from the exact settings stored in the run's `params.json` (segmentation is deterministic).
