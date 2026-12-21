# Tracking / advanced analysis - design notes (not implemented yet)

Notebook `04_tracking.ipynb` is a placeholder (frame stabilization comes first, in notebook 06). The folder `incucyte/analysis/tracking/` is reserved. This page collects
what is planned and what has to be decided first.

## Where it plugs in

```
Exports/<run>/objects_all.csv  (centroids, areas, intensities per object per time point)
Exports/<run>/masks/           (optional; or re-created through LabelSource)
        |
        v   notebook 04
Analysis/tracking/<name>/tracks.csv           one row per object per time point, with track_id
Analysis/tracking/<name>/track_summary.csv    one row per track
Analysis/tracking/<name>/summary_per_image.csv  (optional) per-image numbers, so notebook 02 can plot them
Analysis/tracking/<name>/params.json          kind "tracking", settings, sources
```

Nothing in notebooks 01-03 and 05 needs to change for this; video export could later draw track trails by reading `tracks.csv`.

## Candidate features (to be prioritised)

1. **Linking** objects between consecutive time points: nearest neighbour with a maximum distance, optimal assignment
   (Hungarian), or mask overlap (IoU) for slowly moving cells.
2. **Gap closing** (object missing for 1-2 frames), and handling of **divisions / merges / cells entering and leaving** the field.
3. **Track metrics**: lifetime, displacement, path length, speed, directionality / persistence, mean squared displacement,
   intensity over time per track (e.g. onset of a fluorescence marker), size change.
4. **Population statistics from tracks**: fraction of cells that die / divide / become positive, time to event, survival curves.
5. **Cross-channel tracks**: follow cells in one channel and read the signal of another channel inside the same object
   (builds on colocalization masks).
6. **Visual QC**: track trails on a frame, and in exported videos.

## Open questions (answers decide the design)

1. **Time interval.** What is the real interval between scans in your experiments? The sample archive has ~66 min between scans, which is
   long for tracking motile cells (cells move more than their own diameter), so linking quality depends strongly on this.
2. **Which cells.** Nuclei in a fluorescence channel (compact, good for tracking), or whole cells in phase (harder)?
3. **Goal.** Motility (speed/MSD), lineage (divisions), survival/death timing, or signal-over-time per cell? This picks the methods above.
4. **Density.** Roughly how many objects per image at the late time points? Dense fields need overlap/appearance-based linking.
5. **Scale.** One position at a time (interactive) or all wells/positions in parallel (batch) - or both, as in notebook 01?
6. **Dependencies.** Is it acceptable to add an optional heavy dependency (e.g. `trackpy`, `btrack`, `laptrack`) or should the first version use only
   numpy/scipy (nearest-neighbour / Hungarian linking, which covers items 1-3 simply)?
7. **Outputs.** Which downstream plots do you need first (tracks on the image, speed distributions, MSD curves, survival)?

## Suggested first version (once the questions are answered)

`analysis/tracking/linking.py` (Hungarian linking with distance gate + gap closing, scipy only) -> `tracks.csv` / `track_summary.csv`,
`ui/tracking_ui.py` with a trail preview on one position, then batch over wells in parallel like the other tools.
