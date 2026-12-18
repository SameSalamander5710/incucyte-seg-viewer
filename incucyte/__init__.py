"""Incucyte analysis toolkit.

Layers (a module may import only from layers *below* it; modules in the same layer never
import each other - they exchange data through result folders on disk, see docs/architecture.md):

    L0  incucyte.core          archive/metadata/plate-map readers, project paths, results registry
    L1  incucyte.segmentation  segmentation pipeline, batch export, mask access
    L2  incucyte.analysis      time-series aggregation/plots, colocalization, (tracking)
        incucyte.video         compositing, overlays, mp4 export
    L3  incucyte.ui            ipywidgets front-ends used by the numbered notebooks
"""
__version__ = "0.2.0"
