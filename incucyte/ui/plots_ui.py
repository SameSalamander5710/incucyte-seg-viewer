"""Notebook 02 front-end: plot metric-vs-time from any result folder that has a per-image table."""
from __future__ import annotations

import traceback

import ipywidgets as W
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from incucyte.analysis.timeseries import (ERRORS, MODES, X_AXES, SeriesSpec, aggregate, attach_plate_map,
                                          groups_from_columns, load_table, metric_columns, parse_group_text,
                                          plot_timeseries, save_plot)
from incucyte.core.archive import find_plate_maps, parse_plate_map, well_sort_key
from incucyte.core.paths import Project
from incucyte.core.results import RunInfo, list_runs
from incucyte.ui.common import STYLE, dropdown, set_opts, show, slider

ANNOTATION_COLUMNS = ["cell_type", "seeding_density", "compound", "compound_conc", "growth_condition"]
EXAMPLE_GROUPS = "Control: B2, B3\nTreated: C2-C4   # B2-B5 = a row/column range, B2:C4 = a block\n"


class PlotViewer:
    def __init__(self, project: Project, kinds: tuple | None = None, select=None):
        """``kinds``: only list result folders of these kinds (e.g. ``("colocalization",)``); ``select``: folder to pre-select."""
        self.project = project
        self.kinds, self.select = kinds, (str(select) if select else None)
        self._loading = True
        self._tables: dict = {}
        self.table: pd.DataFrame | None = None
        self.last = None                          # (fig, agg, spec, sources)
        self._runs: list[RunInfo] = []
        self.plate_files = find_plate_maps(project.archive_dir) if project.archive_dir.exists() else []
        self._build()
        self._loading = False

    # ----------------------------------------------------------------------- widgets
    def _build(self):
        self.run_dd = dropdown("result folder", width="520px")
        self.reload_btn = W.Button(description="rescan folders", layout=W.Layout(width="120px"))
        self.channel = dropdown("channel", width="260px")
        self.metric = dropdown("metric", width="300px")
        self.filter_txt = W.Text(description="gate objects", placeholder="e.g. mean_intensity > 500 and area_px < 300",
                                 style=STYLE, layout=W.Layout(width="520px"))
        self.filter_help = W.HTML("<span style='color:#666'>optional: count only objects matching this pandas query "
                                  "(adds metric <code>n_filtered</code>)</span>")
        self.mode = dropdown("series are", [("one per well (error: images)", "wells"),
                                            ("one per well+position", "positions"),
                                            ("one per group of wells (error: wells)", "groups")], "wells", "480px")
        self.wells = W.SelectMultiple(description="wells", rows=8, style=STYLE, layout=W.Layout(width="200px"))
        self.positions = W.SelectMultiple(description="positions", rows=5, style=STYLE, layout=W.Layout(width="200px"))
        self.tp = W.IntRangeSlider(description="time points", min=0, max=1, value=(0, 1), step=1, style=STYLE,
                                   layout=W.Layout(width="420px"), continuous_update=False)
        # groups
        self.group_src = dropdown("define groups by", [("manual list", "manual"), ("plate-map column(s)", "columns")],
                                  "manual", "360px")
        self.group_text = W.Textarea(value=EXAMPLE_GROUPS, layout=W.Layout(width="520px", height="90px"))
        self.group_cols = W.SelectMultiple(description="columns", rows=4, style=STYLE, layout=W.Layout(width="260px"))
        self.plate_dd = dropdown("plate map", [("(from results)", None)] + [(p.name, str(p)) for p in self.plate_files],
                                 None, "320px")
        self.group_level = dropdown("group error over", [("wells (mean of each well)", "wells"),
                                                         ("all images of the group", "images")], "wells", "360px")
        self.group_info = W.HTML()
        self.group_box = W.VBox([self.group_src, self.group_text, W.HBox([self.group_cols, self.plate_dd]),
                                 self.group_level, self.group_info])
        # look
        self.error = dropdown("error bars", [("SD", "sd"), ("SEM", "sem"), ("min-max range", "range"), ("none", "none")],
                              "sd", "260px")
        self.error_style = dropdown("error style", [("bars", "bars"), ("shaded band", "band")], "bars", "260px")
        self.xaxis = dropdown("x axis", [("elapsed hours", "elapsed_h"), ("clock time", "timestamp"),
                                         ("time point #", "tp_idx")], "elapsed_h", "260px")
        self.normalize = dropdown("normalise", [("none", "none"), ("fold change vs first time point", "first")],
                                  "none", "360px")
        self.legend = dropdown("legend", [("auto (when >1 series)", "auto"), ("always", True), ("never", False)],
                               "auto", "260px")
        self.show_n = W.Checkbox(value=False, description="show n in legend", indent=False)
        self.cmap = dropdown("colours", ["tab10", "tab20", "Set1", "Dark2", "viridis", "plasma"], "tab10", "260px")
        self.title = W.Text(description="title", style=STYLE, layout=W.Layout(width="360px"))
        self.ylabel = W.Text(description="y label", placeholder="auto", style=STYLE, layout=W.Layout(width="360px"))
        self.y_auto = W.Checkbox(value=True, description="auto y range", indent=False, layout=W.Layout(width="130px"))
        self.y_min = W.FloatText(value=0.0, description="y min", style={"description_width": "45px"},
                                 layout=W.Layout(width="150px"), disabled=True)
        self.y_max = W.FloatText(value=1.0, description="y max", style={"description_width": "45px"},
                                 layout=W.Layout(width="150px"), disabled=True)
        self.fig_w = slider(W.FloatSlider, "width in", 8.0, 4.0, 16.0, 0.5, "260px", readout_format=".1f")
        self.fig_h = slider(W.FloatSlider, "height in", 5.0, 3.0, 10.0, 0.5, "260px", readout_format=".1f")
        # save
        self.save_name = W.Text(description="name", placeholder="auto: plot_YYYYMMDD_HHMMSS", style=STYLE,
                                layout=W.Layout(width="360px"))
        self.formats = W.SelectMultiple(options=["png", "svg", "pdf"], value=("png",), description="formats", rows=3,
                                        style=STYLE, layout=W.Layout(width="200px"))
        self.dpi = W.BoundedIntText(value=200, min=72, max=600, description="dpi", style=STYLE, layout=W.Layout(width="200px"))
        self.save_btn = W.Button(description="Save figure + plotted data", button_style="success",
                                 layout=W.Layout(width="260px", height="34px"))
        self.save_log = W.Output()
        self.status = W.HTML()
        self.out = W.Output()

        data_tab = W.VBox([W.HBox([self.run_dd, self.reload_btn]), W.HBox([self.channel, self.metric]),
                           self.filter_txt, self.filter_help, self.mode,
                           W.HBox([self.wells, self.positions, self.tp]), self.group_box])
        look_tab = W.VBox([W.HBox([self.error, self.error_style, self.xaxis]), self.normalize,
                           W.HBox([self.legend, self.show_n, self.cmap]), W.HBox([self.title, self.ylabel]),
                           W.HBox([self.y_auto, self.y_min, self.y_max]), W.HBox([self.fig_w, self.fig_h])])
        save_tab = W.VBox([self.save_name, W.HBox([self.formats, self.dpi]), self.save_btn, self.save_log])
        self.tabs = W.Tab(children=[data_tab, look_tab, save_tab])
        for i, t in enumerate(["Data & grouping", "Look", "Save"]):
            self.tabs.set_title(i, t)
        self.ui = W.VBox([self.tabs, self.status, self.out])

        self.run_dd.observe(self._on_run, "value")
        self.channel.observe(self._on_channel, "value")
        self.reload_btn.on_click(lambda _: self.rescan())
        self.group_src.observe(self._on_group_src, "value")
        self.filter_txt.observe(self._on_filter, "value")
        self.filter_txt.continuous_update = False
        self.group_text.continuous_update = False
        self.title.continuous_update = False
        self.ylabel.continuous_update = False
        for w in (self.metric, self.mode, self.wells, self.positions, self.tp, self.group_text, self.group_cols,
                  self.plate_dd, self.group_level, self.error, self.error_style, self.xaxis, self.normalize,
                  self.legend, self.show_n, self.cmap, self.title, self.ylabel, self.fig_w, self.fig_h,
                  self.y_auto, self.y_min, self.y_max):
            w.observe(self._on_change, "value")
        self.mode.observe(self._on_mode, "value")
        self.y_auto.observe(self._on_y_auto, "value")
        self.save_btn.on_click(self._save)

    # ------------------------------------------------------------------------ state
    def show(self):
        display(self.ui)
        self.rescan()
        return self

    def rescan(self):
        self._runs = [r for r in list_runs(self.project)
                      if r.file("summary_per_image.csv").exists() and (self.kinds is None or r.kind in self.kinds)]
        self._loading = True
        try:
            set_opts(self.run_dd, [(r.label, str(r.path)) for r in self._runs], self.select or self.run_dd.value)
            self.select = None
        finally:
            self._loading = False
        if not self._runs:
            self.status.value = ("<span style='color:#b00'>No result folders with a summary_per_image.csv found in "
                                 f"{self.project.exports_dir} / {self.project.analysis_dir}. Run notebook 01 first.</span>")
            return
        self._on_run()

    @property
    def run(self) -> RunInfo | None:
        return next((r for r in self._runs if str(r.path) == self.run_dd.value), None)

    def _load(self):
        """Load (cached) the per-image table of the chosen run/channel/gate and plate-map columns."""
        run = self.run
        key = (str(run.path), self.channel.value, self.filter_txt.value.strip(), self.plate_dd.value)
        if key not in self._tables:
            t = load_table(run, self.channel.value, self.filter_txt.value.strip() or None)
            if self.plate_dd.value:
                t = attach_plate_map(t, parse_plate_map(self.plate_dd.value))
            self._tables[key] = t
        return self._tables[key]

    def _on_run(self, _=None):
        if self._loading or self.run is None:
            return
        raw = self.run.summary()
        chans = sorted(raw["channel"].unique()) if "channel" in raw.columns else [""]
        self._loading = True
        try:
            set_opts(self.channel, chans, self.channel.value)
        finally:
            self._loading = False
        self._on_channel()

    def _on_filter(self, _=None):
        if not self._loading and self.run is not None:
            self._on_channel(keep_selection=True)

    def _on_channel(self, _=None, keep_selection=False):
        if self._loading or self.run is None:
            return
        try:
            self.table = t = self._load()
        except Exception as e:
            self.status.value = f"<span style='color:#b00'>could not load table: {e}</span>"
            return
        self._loading = True
        try:
            mets = metric_columns(t)
            pref = self.metric.value if self.metric.value in mets else next(
                (m for m in (["n_filtered"] if self.filter_txt.value.strip() else []) + ["n_coloc_A", "n_objects"]
                 if m in mets), None)
            set_opts(self.metric, mets, pref)
            wells = sorted(t["well"].unique(), key=well_sort_key)
            poss = sorted(int(x) for x in t["position"].unique())
            if not keep_selection or not set(self.wells.value) <= set(wells):
                self.wells.options = [(w, w) for w in wells]
                self.wells.value = tuple(wells)
            self.positions.options = [(str(p), p) for p in poss]
            self.positions.value = tuple(poss)
            hi = int(t["tp_idx"].max())
            self.tp.max = hi
            self.tp.value = (0, hi)
            cols = [c for c in ANNOTATION_COLUMNS if c in t.columns and t[c].notna().any()]
            self.group_cols.options = cols
            self.group_cols.value = tuple(cols[:1])
        finally:
            self._loading = False
        self._on_mode()
        self._refresh()

    def _on_mode(self, _=None):
        groups = self.mode.value == "groups"
        show(self.group_box, groups)
        show(self.wells, not groups)
        self._on_group_src()

    def _on_group_src(self, _=None):
        manual = self.group_src.value == "manual"
        show(self.group_text, manual)
        show(self.group_cols, not manual)
        show(self.plate_dd, not manual)

    def _on_change(self, _=None):
        if not self._loading:
            self._refresh()

    # ------------------------------------------------------------------------- plot
    def groups(self) -> dict:
        if self.group_src.value == "manual":
            g = parse_group_text(self.group_text.value)
        else:
            cols = list(self.group_cols.value)
            if not cols:
                raise ValueError("pick at least one plate-map column (or switch to a manual list)")
            g = groups_from_columns(self.table, cols)
        known = set(self.table["well"].unique())
        g = {k: [w for w in v if w in known] for k, v in g.items()}
        return {k: v for k, v in g.items() if v}

    def spec(self) -> SeriesSpec:
        mode = self.mode.value
        return SeriesSpec(
            metric=self.metric.value, mode=mode, wells=list(self.wells.value) or None,
            positions=list(self.positions.value) or None, groups=self.groups() if mode == "groups" else {},
            group_level=self.group_level.value, error=self.error.value, x=self.xaxis.value,
            normalize=self.normalize.value, tp_range=tuple(self.tp.value))

    def _on_y_auto(self, _=None):
        """Unticking 'auto' starts from the limits of the current plot, so they can be edited from there."""
        manual = not self.y_auto.value
        self.y_min.disabled = self.y_max.disabled = not manual
        if manual and self.last is not None:
            lo, hi = self.last[0].axes[0].get_ylim()
            self._loading = True
            try:
                self.y_min.value, self.y_max.value = round(float(lo), 4), round(float(hi), 4)
            finally:
                self._loading = False

    def ylim(self):
        return None if self.y_auto.value else (self.y_min.value, self.y_max.value)

    def build_figure(self):
        spec = self.spec()
        agg = aggregate(self.table, spec)
        if agg.empty:
            raise ValueError("nothing to plot with this selection")
        fig = plot_timeseries(agg, spec, title=self.title.value, ylabel=self.ylabel.value or None,
                              error_style=self.error_style.value, show_n=self.show_n.value,
                              legend=self.legend.value, cmap=self.cmap.value, figsize=(self.fig_w.value, self.fig_h.value), ylim=self.ylim())
        return fig, agg, spec

    def _refresh(self):
        with self.out:
            self.out.clear_output(wait=True)
            if self.table is None or self.metric.value is None:
                return
            try:
                fig, agg, spec = self.build_figure()
            except Exception as e:
                self.status.value = f"<span style='color:#b00'>{e}</span>"
                return
            if spec.mode == "groups":
                self.group_info.value = "<br>".join(f"<b>{k}</b>: {', '.join(v)}" for k, v in spec.groups.items())
            self.status.value = (f"<span style='color:#555'>{agg['series'].nunique()} series, "
                                 f"{len(self.table)} images in table</span>")
            self.last = (fig, agg, spec)
            display(fig)
            plt.close(fig)

    def _save(self, _=None):
        self.save_log.clear_output()
        with self.save_log:
            try:
                fig, agg, spec = self.build_figure()
                run = self.run
                src = [{"run": run.path.name, "kind": run.kind, "channel": self.channel.value}]
                d = save_plot(self.project.tool_dir("plots"), self.save_name.value.strip() or None, fig, agg, spec, src,
                              formats=tuple(self.formats.value) or ("png",), dpi=self.dpi.value,
                              extra={"count_query": self.filter_txt.value.strip() or None, "ylim": self.ylim(),
                                     "channel": self.channel.value})
                plt.close(fig)
                print(f"Saved -> {d}")
            except Exception:
                traceback.print_exc()


def launch(project: Project, kinds: tuple | None = None, select=None) -> PlotViewer:
    return PlotViewer(project, kinds, select).show()
