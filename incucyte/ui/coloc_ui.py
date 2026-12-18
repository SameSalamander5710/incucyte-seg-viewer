"""Notebook 03 front-end: colocalization between channels of finished segmentation runs."""
from __future__ import annotations

import traceback

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from incucyte.analysis.colocalization import (METRICS, ChannelRef, ColocJob, ColocParams, ColocSelection,
                                              common_images, compare_labels, draw_coloc_preview, run_colocalization)
from incucyte.core.archive import discover, read_image_cached, well_sort_key
from incucyte.core.paths import Project
from incucyte.core.results import list_runs, open_run
from incucyte.segmentation.masks import LabelSource
from incucyte.ui.common import STYLE, dropdown, set_opts, show, slider

METRIC_TEXT = [("overlap / smaller object", "frac_min"), ("overlap / A object", "frac_a"),
               ("overlap / B object", "frac_b"), ("overlap / larger object", "frac_max"),
               ("intersection over union", "iou")]


class ColocViewer:
    def __init__(self, project: Project, index=None):
        self.project = project
        self.index = index if index is not None else discover(project.archive_dir)
        self._loading = True
        self.sources: dict[str, LabelSource] = {}
        self._avail = None
        self.pairs_list: list[ColocJob] = []
        self.last_run_dir = None
        self.seg_runs = list_runs(project, kind="segmentation")
        self._build()
        self._loading = False

    # --------------------------------------------------------------------- widgets
    def _build(self):
        runs = [(r.label, str(r.path)) for r in self.seg_runs]
        self.run_a = dropdown("A: run", runs, None, "520px")
        self.ch_a = dropdown("A: channel", width="260px")
        self.run_b = dropdown("B: run", runs, None, "520px")
        self.ch_b = dropdown("B: channel", width="260px")
        self.min_px = slider(W.IntSlider, "min overlap px", 5, 1, 500, 1)
        self.metric = dropdown("overlap measure", METRIC_TEXT, "frac_min")
        self.min_frac = slider(W.FloatSlider, "min fraction", 0.3, 0.0, 1.0, 0.01, readout_format=".2f")
        self.well = dropdown("well", width="200px")
        self.pos = dropdown("position", width="200px")
        self.tp = W.IntSlider(value=0, min=0, max=0, description="time point", continuous_update=False, style=STYLE,
                              layout=W.Layout(width="420px"))
        self.zoom = dropdown("zoom", [("1x", 1), ("2x", 2), ("4x", 4), ("8x", 8)], 1, "200px")
        self.cy = slider(W.IntSlider, "y centre", 520, 0, 1039, 1, "300px")
        self.cx = slider(W.IntSlider, "x centre", 704, 0, 1407, 1, "300px")
        self.info = W.HTML()
        self.status = W.HTML()
        self.out = W.Output()
        # export
        self.add_btn = W.Button(description="add this pair to the export list", layout=W.Layout(width="260px"))
        self.rm_btn = W.Button(description="remove selected", layout=W.Layout(width="160px"))
        self.pair_sel = W.Select(options=[], rows=4, layout=W.Layout(width="620px"))
        self.ex_wells = W.SelectMultiple(description="wells", rows=8, style=STYLE, layout=W.Layout(width="200px"))
        self.ex_pos = W.SelectMultiple(description="positions", rows=5, style=STYLE, layout=W.Layout(width="200px"))
        self.ex_tp = W.IntRangeSlider(description="time points", min=0, max=1, value=(0, 1), style=STYLE,
                                      layout=W.Layout(width="420px"), continuous_update=False)
        self.ex_step = W.BoundedIntText(value=1, min=1, max=1000, description="every Nth", style=STYLE,
                                        layout=W.Layout(width="200px"))
        import os
        ncpu = os.cpu_count() or 1
        self.ex_workers = W.IntSlider(value=max(1, min(8, ncpu)), min=1, max=ncpu, description="CPU workers",
                                      style=STYLE, layout=W.Layout(width="320px"))
        self.ex_name = W.Text(description="run name", placeholder="auto: coloc_YYYYMMDD_HHMMSS", style=STYLE,
                              layout=W.Layout(width="360px"))
        self.ex_btn = W.Button(description="Run colocalization on selection", button_style="success",
                               layout=W.Layout(width="280px", height="36px"))
        self.ex_bar = W.IntProgress(value=0, min=0, max=1, layout=W.Layout(width="420px"))
        self.ex_log = W.Output()

        pair_tab = W.VBox([W.HTML("<b>Which masks to compare</b> (finished segmentation runs from notebook 01)"),
                           self.run_a, self.ch_a, self.run_b, self.ch_b,
                           W.HTML("<b>When do two objects count as colocalized?</b>"),
                           self.min_px, self.metric, self.min_frac])
        view_tab = W.VBox([W.HBox([self.well, self.pos, self.zoom]), self.tp, W.HBox([self.cy, self.cx])])
        exp_tab = W.VBox([W.HTML("1. Tune the criteria above, then add the pair (add several to compare more channel pairs)."),
                          W.HBox([self.add_btn, self.rm_btn]), self.pair_sel,
                          W.HBox([self.ex_wells, self.ex_pos, W.VBox([self.ex_tp, self.ex_step, self.ex_workers])]),
                          self.ex_name, W.HBox([self.ex_btn, self.ex_bar]), self.ex_log])
        self.tabs = W.Tab(children=[pair_tab, view_tab, exp_tab])
        for i, t in enumerate(["Channels & criteria", "Preview position", "Export"]):
            self.tabs.set_title(i, t)
        self.ui = W.VBox([self.tabs, self.info, self.status, self.out])

        self.run_a.observe(self._on_pair, "value"); self.run_b.observe(self._on_pair, "value")
        self.ch_a.observe(self._on_pair, "value"); self.ch_b.observe(self._on_pair, "value")
        self.well.observe(self._on_well, "value"); self.pos.observe(self._on_pos, "value")
        for w in (self.tp, self.min_px, self.metric, self.min_frac, self.zoom, self.cy, self.cx):
            w.observe(self._on_change, "value")
        self.add_btn.on_click(self._add_pair); self.rm_btn.on_click(self._remove_pair)
        self.ex_btn.on_click(self._export)

    # ------------------------------------------------------------------------ state
    def show(self):
        display(self.ui)
        if not self.seg_runs:
            self.status.value = ("<span style='color:#b00'>No segmentation runs found in "
                                 f"{self.project.exports_dir}. Run notebook 01 first (tick 'save label masks' for speed).</span>")
            return self
        self._loading = True
        try:
            for dd in (self.run_a, self.run_b):
                set_opts(dd, [(r.label, str(r.path)) for r in self.seg_runs], dd.value)
            if len(self.seg_runs) == 1:
                self.run_b.value = self.run_a.value
        finally:
            self._loading = False
        self._on_pair(first=True)
        return self

    def _runs_channels(self, path):
        return open_run(path).channels

    def _on_pair(self, _=None, first=False):
        if self._loading:
            return
        self._loading = True
        try:
            ca, cb = self._runs_channels(self.run_a.value), self._runs_channels(self.run_b.value)
            set_opts(self.ch_a, ca, self.ch_a.value)
            set_opts(self.ch_b, cb, self.ch_b.value)
            if first and self.run_a.value == self.run_b.value and len(cb) > 1:
                self.ch_b.value = cb[1]
        finally:
            self._loading = False
        self._avail_update()

    def job(self) -> ColocJob:
        return ColocJob(ChannelRef(self.run_a.value, self.ch_a.value), ChannelRef(self.run_b.value, self.ch_b.value),
                        ColocParams(self.min_px.value, self.metric.value, self.min_frac.value))

    def _runs_for(self, job):
        return {p: open_run(p) for p in {job.a.run, job.b.run}}

    def _avail_update(self):
        try:
            job = self.job()
            self._avail = common_images(self._runs_for(job), [job], ColocSelection())
        except Exception as e:
            self._avail = None
            self.status.value = f"<span style='color:#b00'>{e}</span>"
            return
        for r in (job.a.run, job.b.run):
            if r not in self.sources:
                self.sources[r] = LabelSource(open_run(r), self.index)
        av = self._avail
        self._loading = True
        try:
            wells = sorted(av["well"].unique(), key=well_sort_key)
            set_opts(self.well, wells, self.well.value)
            self._pos_tp_update()
            self.ex_wells.options = [(w, w) for w in wells]
            self.ex_wells.value = tuple(wells)
            poss = sorted(int(x) for x in av["position"].unique())
            self.ex_pos.options = [(str(p), p) for p in poss]
            self.ex_pos.value = tuple(poss)
            hi = int(av["tp_idx"].max())
            self.ex_tp.max = hi
            self.ex_tp.value = (0, hi)
        finally:
            self._loading = False
        self.status.value = ""
        self._refresh()

    def _pos_tp_update(self):
        av = self._avail[self._avail["well"] == self.well.value]
        set_opts(self.pos, sorted(int(x) for x in av["position"].unique()), self.pos.value)
        tps = sorted(int(x) for x in av[av["position"] == self.pos.value]["tp_idx"].unique())
        self.tp.max = max(tps) if tps else 0
        self.tp.min = min(tps) if tps else 0

    def _on_well(self, _=None):
        if self._loading or self._avail is None:
            return
        self._loading = True
        try:
            self._pos_tp_update()
        finally:
            self._loading = False
        self._refresh()

    def _on_pos(self, _=None):
        self._on_well()

    def _on_change(self, _=None):
        if not self._loading:
            self._refresh()

    # ---------------------------------------------------------------------- preview
    def render(self):
        job = self.job()
        a, b = self.sources[job.a.run], self.sources[job.b.run]
        w, p, t = self.well.value, int(self.pos.value), int(self.tp.value)
        la, lb = a.get(job.a.channel, w, p, t), b.get(job.b.channel, w, p, t)
        if la is None or lb is None:
            return None, None
        pairs, oa, ob, s = compare_labels(la, lb, job.params)
        ra = read_image_cached(a.image_path(job.a.channel, w, p, t))
        rb = read_image_cached(b.image_path(job.b.channel, w, p, t))
        fig = draw_coloc_preview(ra, rb, la, lb, pairs, job.params, name_a=job.a.channel, name_b=job.b.channel,
                                 title=f"{job.label}  {w} pos{p} time point {t}", zoom=self.zoom.value,
                                 cy=self.cy.value, cx=self.cx.value)
        self.last_summary = s
        return fig, s

    def _refresh(self):
        with self.out:
            self.out.clear_output(wait=True)
            if self._avail is None or self.well.value is None or self.pos.value is None:
                return
            try:
                fig, s = self.render()
            except Exception:
                traceback.print_exc()
                return
            if fig is None:
                print("No image for this selection.")
                return
            self.info.value = (f"<b>A</b>: {s['n_A']} objects, <b>{s['n_coloc_A']}</b> colocalized ({s['frac_A_coloc']:.0%}) &nbsp;|&nbsp; "
                               f"<b>B</b>: {s['n_B']} objects, <b>{s['n_coloc_B']}</b> colocalized ({s['frac_B_coloc']:.0%}) "
                               f"&nbsp;|&nbsp; pairs: {s['n_pairs']} &nbsp;|&nbsp; overlapping area: {s['overlap_px']} px")
            display(fig)
            plt.close(fig)

    # ----------------------------------------------------------------------- export
    def _describe(self, j: ColocJob):
        return (f"{j.label}   [A: {j.a.run_name} | B: {j.b.run_name}]   {j.params.metric} >= {j.params.min_frac:g}, "
                f">= {j.params.min_px} px")

    def _add_pair(self, _=None):
        self.pairs_list.append(self.job())
        self.pair_sel.options = [self._describe(j) for j in self.pairs_list]

    def _remove_pair(self, _=None):
        if self.pair_sel.index is not None:
            del self.pairs_list[self.pair_sel.index]
            self.pair_sel.options = [self._describe(j) for j in self.pairs_list]

    def _export(self, _=None):
        self.ex_log.clear_output()
        with self.ex_log:
            jobs = self.pairs_list or [self.job()]
            sel = ColocSelection(wells=list(self.ex_wells.value) or None, positions=list(self.ex_pos.value) or None,
                                 tp_start=self.ex_tp.value[0], tp_stop=self.ex_tp.value[1], tp_step=self.ex_step.value)
            try:
                n = len(common_images(self._runs_for_jobs(jobs), jobs, sel))
                self.ex_bar.max, self.ex_bar.value = max(n, 1), 0
                self.ex_btn.disabled = True
                print(f"Comparing {len(jobs)} pair(s) on {n} images with {self.ex_workers.value} workers ...")
                res = run_colocalization(self.index, jobs, sel, self.project.tool_dir("colocalization"),
                                         self.ex_name.value.strip() or None, n_jobs=self.ex_workers.value,
                                         progress=lambda d, t: setattr(self.ex_bar, "value", d))
                self.last_run_dir = res.run_dir
                print(f"Done in {res.seconds:.1f}s -> {res.run_dir.resolve()}")
                if res.n_errors:
                    print(f"  ! {res.n_errors} comparisons failed - see errors.csv")
                print("Plot it: run the last cell of this notebook (or open 02_plot_results; metric n_coloc_A, "
                      "n_coloc_B, frac_A_coloc ...).")
            except Exception:
                traceback.print_exc()
            finally:
                self.ex_btn.disabled = False

    def _runs_for_jobs(self, jobs):
        return {p: open_run(p) for p in {r.run for j in jobs for r in (j.a, j.b)}}


def launch(project: Project, index=None) -> ColocViewer:
    return ColocViewer(project, index).show()
