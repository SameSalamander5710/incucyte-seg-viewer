"""Cell tracking / advanced analysis over time - PLACEHOLDER (design still open, see docs/tracking_design.md).

Planned contract, so the rest of the toolkit can already be built around it:

* input : a segmentation run (``Exports/<run>/objects_all.csv`` for centroids/measurements; masks through
          ``incucyte.segmentation.masks.LabelSource`` if overlap-based linking is wanted)
* output: ``Analysis/tracking/<name>/`` with ``tracks.csv`` (one row per object per time point + ``track_id``),
          ``track_summary.csv`` (one row per track) and ``params.json`` (``kind: "tracking"``, ``sources``)
* it will be a sibling of ``timeseries`` and ``colocalization`` (L2): it must not import them; any plotting of
  track results happens in the UI layer or in notebook 02 through a ``summary_per_image.csv``.
"""
