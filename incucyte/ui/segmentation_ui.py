"""Interactive viewer (ipywidgets) on top of the pure-python core.

    from incucyte.ui.segmentation_ui import launch
    viewer = launch("Archived_Data", "Exports")

The widget only wires controls to ``segmentation.segment`` / ``preview.draw_preview`` /
``batch.run_export``; all logic lives in those modules, so a different front end (napari,
a CLI, ...) can reuse them unchanged.
"""
from __future__ import annotations

import os
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display

from incucyte.core.archive import (channel_display, discover, extract_zips, find_plate_maps, parse_plate_map,
                      read_image_cached, well_sort_key)
from incucyte.segmentation.batch import ExportSelection, run_export, select_images
from incucyte.segmentation.preview import draw_preview
from incucyte.segmentation.pipeline import (POLARITIES, SPLIT_MODES, THR_MODES, SegParams, default_params, preprocess, segment)

_ST = {"description_width": "92px"}
_L = W.Layout(width="360px")


def _slider(cls, desc, value, lo, hi, step, **kw):
    return cls(value=value, min=lo, max=hi, step=step, description=desc, continuous_update=False,
               style=_ST, layout=_L, **kw)


def _set_opts(dd, options, prefer=None):
    """Set dropdown options and select ``prefer`` if available, else the first option
    (ipywidgets leaves the value as None when options are filled in after creation)."""
    values = [o[1] if isinstance(o, tuple) else o for o in options]
    dd.options = options
    dd.value = prefer if prefer in values else (values[0] if values else None)


class SegmentationViewer:
    def __init__(self, archive_dir="Archived_Data", export_dir="Exports", default_workers=8):
        self.archive_dir, self.export_dir = Path(archive_dir), Path(export_dir)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        extract_zips(self.archive_dir)
        self.index = discover(self.archive_dir)
        if self.index.empty:
            raise FileNotFoundError(
                f"No Incucyte images found under '{self.archive_dir.resolve()}'. Put the (unzipped) archive "
                "folder there - expected .../ScanData/<YYMM>/<DD>/<HHMM>/<vessel>/<Well>-<Pos>-<Channel>.tif")
        idx = self.index
        self._lut = dict(zip(zip(idx.vessel_key, idx.channel, idx.well, idx.position, idx.tp_idx), idx.path))
        self._rev = {p: i for i, p in enumerate(idx.path)}
        self._all_wells: list[str] = []
        self.plate_files = find_plate_maps(self.archive_dir)
        self.params: dict[str, SegParams] = {}      # tuned settings remembered per channel
        self._cache: OrderedDict = OrderedDict()
        self._loading = True
        self.last_result = None
        self._build(default_workers)
        self._loading = False

    # ------------------------------------------------------------------------ widgets
    def _build(self, default_workers):
        idx = self.index
        keys = sorted(idx.vessel_key.unique())
        self.dataset = W.Dropdown(options=keys, description="dataset", style=_ST)
        self.channel = W.Dropdown(description="channel", style=_ST)
        self.well = W.Dropdown(description="well", style=_ST, layout=W.Layout(width="170px"))
        self.pos = W.Dropdown(description="position", style=_ST, layout=W.Layout(width="190px"))
        self.frame = W.IntSlider(value=0, min=0, max=0, description="time point", continuous_update=False,
                                 style=_ST, layout=W.Layout(width="520px"))
        self.frame_info = W.HTML()
        if len(keys) == 1:
            self.dataset.layout.display = "none"

        # --- segmentation tab
        s = _slider
        self.bg = s(W.IntSlider, "bg flatten px", 0, 0, 800, 8)
        self.smooth = s(W.FloatSlider, "smooth σ px", 1.0, 0.0, 6.0, 0.1, readout_format=".1f")
        self.polarity = W.Dropdown(options=POLARITIES, description="polarity", style=_ST, layout=_L)
        self.thr_mode = W.Dropdown(options=THR_MODES, description="thr mode", style=_ST, layout=_L)
        self.thr = s(W.FloatSlider, "threshold", 100.0, 0.0, 1000.0, 1.0, readout_format=".4g")
        self.thr_btn = W.Button(description="use auto value as manual", layout=W.Layout(width="360px"))
        self.fill = W.Checkbox(value=True, description="fill holes", indent=False)
        self.open_px = s(W.IntSlider, "open radius", 0, 0, 10, 1)
        self.close_px = s(W.IntSlider, "close radius", 0, 0, 10, 1)
        self.split = W.Dropdown(options=SPLIT_MODES, description="split by", style=_ST, layout=_L)
        self.seed_sigma = s(W.FloatSlider, "seed σ px", 1.5, 0.0, 8.0, 0.1, readout_format=".1f")
        self.split_h = s(W.FloatSlider, "split dip %", 5.0, 0.0, 60.0, 0.5, readout_format=".1f")
        self.min_dist = s(W.IntSlider, "min dist px", 0, 0, 40, 1)
        self.min_area = s(W.IntSlider, "min area px", 20, 0, 3000, 1)
        self.max_area = s(W.IntSlider, "max area px", 5000, 50, 50000, 10)
        self.excl_border = W.Checkbox(value=False, description="exclude objects touching border", indent=False)
        self._param_widgets = [self.bg, self.smooth, self.polarity, self.thr_mode, self.thr, self.fill,
                               self.open_px, self.close_px, self.split, self.seed_sigma, self.split_h,
                               self.min_dist, self.min_area, self.max_area, self.excl_border]
        seg_tab = W.HBox([
            W.VBox([W.HTML("<b>1 · pre-process & threshold</b>"), self.bg, self.smooth, self.polarity,
                    self.thr_mode, self.thr, self.thr_btn]),
            W.VBox([W.HTML("<b>2 · split touching cells</b>"), self.split, self.seed_sigma, self.split_h,
                    self.min_dist, W.HTML("<b>3 · clean-up & filters</b>"), self.fill, self.open_px,
                    self.close_px]),
            W.VBox([W.HTML("<b>object size</b>"), self.min_area, self.max_area, self.excl_border]),
        ])

        # --- view tab
        self.zoom = W.Dropdown(options=[("1x", 1), ("2x", 2), ("4x", 4), ("8x", 8)], value=1, description="zoom",
                               style=_ST, layout=_L)
        self.cy = s(W.IntSlider, "y centre", 520, 0, 1039, 1)
        self.cx = s(W.IntSlider, "x centre", 704, 0, 1407, 1)
        self.left = W.Dropdown(options=[("raw image", "raw"), ("processed (what is thresholded)", "proc")],
                               description="left panel", style=_ST, layout=_L)
        self.overlay = W.Dropdown(options=[("outlines", "outlines"), ("filled colours", "filled")],
                                  description="overlay", style=_ST, layout=_L)
        self.show_hist = W.Checkbox(value=True, description="show histogram", indent=False)
        self._view_widgets = [self.zoom, self.cy, self.cx, self.left, self.overlay, self.show_hist]
        view_tab = W.VBox([W.HBox([self.zoom, self.left, self.overlay]), W.HBox([self.cy, self.cx]), self.show_hist])

        # --- export tab
        self.ex_channels = W.SelectMultiple(description="channels", rows=5, style=_ST, layout=W.Layout(width="240px"))
        self.ex_wells = W.SelectMultiple(description="wells", rows=8, style=_ST, layout=W.Layout(width="200px"))
        self.ex_all_wells = W.Button(description="all wells", layout=W.Layout(width="200px"))
        self.ex_pos = W.SelectMultiple(description="positions", rows=5, style=_ST, layout=W.Layout(width="200px"))
        self.ex_frames = W.IntRangeSlider(description="time points", min=0, max=1, value=(0, 1), step=1,
                                          style=_ST, layout=W.Layout(width="420px"), continuous_update=False)
        self.ex_step = W.BoundedIntText(value=1, min=1, max=1000, description="every Nth", style=_ST,
                                        layout=W.Layout(width="200px"))
        ncpu = os.cpu_count() or 1
        self.ex_workers = W.IntSlider(value=max(1, min(default_workers, ncpu)), min=1, max=max(ncpu, 1),
                                      description="CPU workers", style=_ST, layout=W.Layout(width="320px"))
        self.ex_pixel = W.BoundedFloatText(value=0.0, min=0.0, max=100.0, description="µm / pixel", style=_ST,
                                           layout=W.Layout(width="200px"))
        self.ex_masks = W.Checkbox(value=False, description="also save label masks (.tif)", indent=False)
        plate_opts = [("none", None)] + [(p.name, str(p)) for p in self.plate_files]
        self.ex_plate = W.Dropdown(options=plate_opts, value=plate_opts[1][1] if len(plate_opts) == 2 else None,
                                   description="plate map", style=_ST, layout=W.Layout(width="320px"))
        self.ex_name = W.Text(value="", placeholder="auto: run_YYYYMMDD_HHMMSS", description="run name", style=_ST,
                              layout=W.Layout(width="320px"))
        self.ex_info = W.HTML()
        self.ex_btn = W.Button(description="Apply to selection & export", button_style="success",
                               layout=W.Layout(width="260px", height="36px"))
        self.ex_bar = W.IntProgress(value=0, min=0, max=1, layout=W.Layout(width="420px"))
        self.ex_log = W.Output()
        self._export_widgets = [self.ex_channels, self.ex_wells, self.ex_pos, self.ex_frames, self.ex_step]
        exp_tab = W.VBox([
            W.HBox([W.VBox([self.ex_channels]), W.VBox([self.ex_wells, self.ex_all_wells]), W.VBox([self.ex_pos]),
                    W.VBox([self.ex_frames, self.ex_step, self.ex_workers, self.ex_pixel])]),
            W.HBox([self.ex_plate, self.ex_name, self.ex_masks]),
            self.ex_info, W.HBox([self.ex_btn, self.ex_bar]), self.ex_log])

        self.tabs = W.Tab(children=[seg_tab, view_tab, exp_tab])
        for i, t in enumerate(["Segmentation", "View / zoom", "Export"]):
            self.tabs.set_title(i, t)
        self.status = W.HTML()
        self.out = W.Output()
        self.ui = W.VBox([W.HBox([self.dataset, self.channel, self.well, self.pos]),
                          W.HBox([self.frame, self.frame_info]), self.tabs, self.status, self.out])

        self.dataset.observe(self._on_dataset, "value")
        self.channel.observe(self._on_channel, "value")
        self.well.observe(self._on_selection, "value")
        self.pos.observe(self._on_selection, "value")
        self.frame.observe(self._on_selection, "value")
        for w in self._param_widgets:
            w.observe(self._on_param, "value")
        for w in self._view_widgets:
            w.observe(self._refresh_cb, "value")
        for w in self._export_widgets:
            w.observe(self._update_export_info, "value")
        self.thr_btn.on_click(self._use_auto)
        self.ex_all_wells.on_click(lambda _: setattr(self.ex_wells, "value", tuple(self._all_wells)))
        self.ex_btn.on_click(self._export)

    # ----------------------------------------------------------------- state helpers
    @property
    def _ds(self):
        return self.dataset.value

    def _sub(self):
        return self.index[self.index.vessel_key == self._ds]

    def read_params(self) -> SegParams:
        return SegParams(bg_size=self.bg.value, smooth_sigma=self.smooth.value, polarity=self.polarity.value,
                         thr_mode=self.thr_mode.value, thr=self.thr.value, fill_holes=self.fill.value,
                         open_px=self.open_px.value, close_px=self.close_px.value, split=self.split.value,
                         seed_sigma=self.seed_sigma.value, split_h=self.split_h.value, min_dist=self.min_dist.value,
                         min_area=self.min_area.value, max_area=self.max_area.value,
                         exclude_border=self.excl_border.value)

    def write_params(self, p: SegParams):
        was = self._loading
        self._loading = True
        try:
            self.thr.max = max(self.thr.max, p.thr * 1.2, 1.0)
            for w, v in [(self.bg, p.bg_size), (self.smooth, p.smooth_sigma), (self.polarity, p.polarity),
                         (self.thr_mode, p.thr_mode), (self.thr, p.thr), (self.fill, p.fill_holes),
                         (self.open_px, p.open_px), (self.close_px, p.close_px), (self.split, p.split),
                         (self.seed_sigma, p.seed_sigma), (self.split_h, p.split_h), (self.min_dist, p.min_dist),
                         (self.min_area, p.min_area), (self.max_area, p.max_area),
                         (self.excl_border, p.exclude_border)]:
                w.value = v
            self.thr.disabled = p.thr_mode != "manual"
        finally:
            self._loading = was

    def _path(self):
        return self._lut.get((self._ds, self.channel.value, self.well.value, self.pos.value, self.frame.value))

    # ------------------------------------------------------------------- callbacks
    def _on_dataset(self, _=None):
        if self._loading:
            return
        sub = self._sub()
        was, self._loading = self._loading, True
        try:
            chs = sorted(sub.channel.unique())
            _set_opts(self.channel, [(channel_display(c), c) for c in chs], self.channel.value)
            self.frame.max = int(sub.tp_idx.max())
            self.ex_channels.options = [(channel_display(c), c) for c in chs]
            self.ex_channels.value = (chs[0],)
            wells = sorted(sub.well.unique(), key=well_sort_key)
            self._all_wells = wells
            self.ex_wells.options = [(w, w) for w in wells]
            self.ex_wells.value = (wells[0],)
            self.ex_frames.max = int(sub.tp_idx.max())
            self.ex_frames.value = (0, int(sub.tp_idx.max()))
        finally:
            self._loading = was
        self._on_channel()

    def _on_channel(self, _=None):
        if self._loading:
            return
        ch = self.channel.value
        was, self._loading = self._loading, True
        try:
            sub = self._sub()
            sub = sub[sub.channel == ch]
            wells = sorted(sub.well.unique(), key=well_sort_key)
            _set_opts(self.well, wells, self.well.value)
            poss = sorted(int(x) for x in sub[sub.well == self.well.value].position.unique())
            _set_opts(self.pos, poss, self.pos.value)
            allpos = sorted(int(x) for x in sub.position.unique())
            self.ex_pos.options = [(str(x), x) for x in allpos]
            self.ex_pos.value = tuple(allpos)
            self.write_params(self.params.get(ch) or default_params(ch))
        finally:
            self._loading = was
        self._after_image_change()

    def _on_selection(self, _=None):
        if self._loading:
            return
        was, self._loading = self._loading, True
        try:
            sub = self._sub()
            sub = sub[(sub.channel == self.channel.value) & (sub.well == self.well.value)]
            poss = sorted(int(x) for x in sub.position.unique())
            if list(self.pos.options) != poss:
                _set_opts(self.pos, poss, self.pos.value)
        finally:
            self._loading = was
        self._after_image_change()

    def _after_image_change(self):
        self._update_thr_range()
        self._update_export_info()
        self._refresh()

    def _on_param(self, _=None):
        if self._loading:
            return
        p = self.read_params()
        self.params[self.channel.value] = p
        self.thr.disabled = p.thr_mode != "manual"
        self._update_thr_range()
        self._refresh()

    def _refresh_cb(self, _=None):
        if not self._loading:
            self._refresh()

    def _update_thr_range(self):
        path = self._path()
        if path is None:
            return
        try:
            proc, _ = preprocess(read_image_cached(path), self.read_params())
            top = float(np.percentile(proc[::2, ::2], 99.99))
        except Exception:
            return
        new_max = max(top * 1.1, self.thr.value * 1.2, 1.0)
        was, self._loading = self._loading, True
        try:
            self.thr.step = max(0.01, 10 ** np.floor(np.log10(new_max / 500)))
            self.thr.max = new_max
        finally:
            self._loading = was

    def _use_auto(self, _=None):
        if self.last_result is None:
            return
        was, self._loading = self._loading, True
        try:
            self.thr.max = max(self.thr.max, self.last_result.threshold * 1.2)
            self.thr.value = float(self.last_result.threshold)
            self.thr_mode.value = "manual"
            self.thr.disabled = False
        finally:
            self._loading = was
        self._on_param()

    # ------------------------------------------------------------------- preview
    def segment_cached(self, path: str, p: SegParams):
        key = (path, p.to_json())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        res = segment(read_image_cached(path), p)
        self._cache[key] = res
        while len(self._cache) > 6:
            self._cache.popitem(last=False)
        return res

    def render(self):
        """Return the current preview figure (None if no image)."""
        path = self._path()
        if path is None:
            return None
        p = self.read_params()
        raw = read_image_cached(path)
        t0 = time.perf_counter()
        res = self.segment_cached(path, p)
        self._last_secs = time.perf_counter() - t0
        self.last_result = res
        row = self.index.iloc[self._rev[path]]
        title = f"{self.channel.value} {self.well.value} pos{self.pos.value}  |  {row.timestamp:%Y-%m-%d %H:%M}  (+{row.elapsed_h:.1f} h)"
        return draw_preview(raw, res, p, title=title, zoom=self.zoom.value, cy=self.cy.value, cx=self.cx.value,
                            left=self.left.value, overlay=self.overlay.value, show_hist=self.show_hist.value)

    def _refresh(self):
        with self.out:
            self.out.clear_output(wait=True)
            path = self._path()
            if path is None:
                self.frame_info.value = "<span style='color:#b00'>no image for this well / position at this time point</span>"
                print("No image for this selection at this time point (the scan may be incomplete). "
                      "Try another time point or position.")
                return
            try:
                fig = self.render()
            except Exception:
                traceback.print_exc()
                return
            row = self.index.iloc[self._rev[path]]
            self.frame_info.value = (f"<span style='color:#555'>{row.timestamp:%Y-%m-%d %H:%M} · +{row.elapsed_h:.1f} h"
                                     f" · {Path(path).name}</span>")
            self.status.value = (f"<span style='color:#555'>segmented in {self._last_secs:.2f}s "
                                 f"(cached when only view settings change)</span>")
            display(fig)
            plt.close(fig)

    # -------------------------------------------------------------------- export
    def _selection(self):
        pos = list(self.ex_pos.value) or None
        lo, hi = self.ex_frames.value
        return ExportSelection(vessel_key=self._ds, channels=list(self.ex_channels.value),
                               wells=list(self.ex_wells.value), positions=pos, tp_start=lo, tp_stop=hi,
                               tp_step=self.ex_step.value)

    def _update_export_info(self, _=None):
        if self._loading:
            return
        try:
            n = len(select_images(self.index, self._selection()))
        except Exception:
            n = 0
        est = n * 0.5 / max(1, self.ex_workers.value)
        self.ex_info.value = (f"<b>{n}</b> images selected · each selected channel uses the settings you last tuned for "
                              f"it (not just the current one) · rough time ≈ {est / 60:.1f} min" if n else
                              "<span style='color:#b00'>selection matches no images</span>")

    def _export(self, _=None):
        self.ex_log.clear_output()
        sel = self._selection()
        with self.ex_log:
            untuned = [c for c in sel.channels if c not in self.params]
            if untuned:
                print(f"Note: no tuned settings for {untuned} - using defaults. Select each channel once and tune it first.")
            try:
                n = len(select_images(self.index, sel))
                self.ex_bar.max, self.ex_bar.value = max(n, 1), 0
                plate = parse_plate_map(self.ex_plate.value) if self.ex_plate.value else None
                self.ex_btn.disabled = True
                print(f"Exporting {n} images with {self.ex_workers.value} workers ...")
                res = run_export(
                    self.index, sel, {c: self.params.get(c) or default_params(c) for c in sel.channels},
                    self.export_dir, run_name=self.ex_name.value.strip() or None, n_jobs=self.ex_workers.value,
                    save_masks=self.ex_masks.value, pixel_size_um=self.ex_pixel.value or None, plate_map=plate,
                    progress=lambda d, t: setattr(self.ex_bar, "value", d))
                print(f"Done: {res.n_objects} objects from {res.n_images} images in {res.seconds:.1f}s")
                print(f"  -> {res.run_dir.resolve()}")
                if res.n_errors:
                    print(f"  ! {res.n_errors} images failed - see errors.csv")
            except Exception:
                traceback.print_exc()
            finally:
                self.ex_btn.disabled = False

    # --------------------------------------------------------------------- start
    def show(self):
        display(self.ui)
        self._loading = False
        self._on_dataset()
        return self


def launch(archive_dir="Archived_Data", export_dir="Exports", default_workers=8) -> SegmentationViewer:
    """Build the viewer and display it in the current notebook cell."""
    return SegmentationViewer(archive_dir, export_dir, default_workers).show()
