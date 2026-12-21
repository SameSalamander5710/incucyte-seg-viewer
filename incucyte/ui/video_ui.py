"""Notebook 05 front-end: preview and export mp4 videos (phase + fluorescence overlays, masks, time stamp, scale bar)."""
from __future__ import annotations

import os
import traceback

import ipywidgets as W
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image

from incucyte.core.archive import channel_display, discover, well_sort_key
from incucyte.core.metadata import instrument_model, pixel_size_um
from incucyte.core.paths import Project
from incucyte.core.results import list_runs, open_run
from incucyte.ui.common import STYLE, dropdown, set_opts, show, slider
from incucyte.ui.interactive import ImagePicker, margins_to_rect, rect_to_margins
from incucyte.video.compose import BLENDS, ChannelLayer
from incucyte.video.overlays import (CORNERS, MASK_STYLES, TIME_FORMATS, LegendStyle, MaskLayer, ScaleBarStyle,
                                     TimestampStyle)
from incucyte.video.render import VideoSpec, export_videos, list_frames, render_preview, resolve_ranges

DEFAULT_COLORS = {"C1": "#00ff00", "C2": "#ff9900", "C3": "#ff00ff", "Seed": "#ffffff"}
N_MASK_SLOTS = 3


def _color(desc, value):
    return W.ColorPicker(value=value, description=desc, concise=False, style=STYLE, layout=W.Layout(width="260px"))


class VideoViewer:
    def __init__(self, project: Project, index=None):
        self.project = project
        self.index = index if index is not None else discover(project.archive_dir)
        self._loading = True
        self._ranges_cache: dict = {}
        self.last_dir = None
        self.seg_runs = list_runs(project, kind="segmentation")
        self._build()
        self._loading = False

    # --------------------------------------------------------------------- widgets
    def _build(self):
        idx = self.index
        keys = sorted(idx.vessel_key.unique())
        self.dataset = dropdown("dataset", keys, keys[0] if keys else None, "420px")
        show(self.dataset, len(keys) > 1)
        self.well = dropdown("well", width="180px")
        self.pos = dropdown("position", width="200px")
        self.tp_range = W.IntRangeSlider(description="time points", min=0, max=1, value=(0, 1), style=STYLE,
                                         layout=W.Layout(width="420px"), continuous_update=False)
        self.tp_step = W.BoundedIntText(value=1, min=1, max=1000, description="every Nth", style=STYLE,
                                        layout=W.Layout(width="200px"))
        self.base = dropdown("grey base image", width="300px")
        self.blend = dropdown("blend mode", [("alpha (colour replaces where bright)", "alpha"),
                                             ("screen (soft additive)", "screen"), ("add (additive)", "add")],
                              "alpha", "420px")

        # per-channel rows
        self.chan_rows: dict[str, dict] = {}
        chans = sorted(idx.channel.unique())
        rows = []
        for ch in chans:
            w = {
                "show": W.Checkbox(value=ch in ("C2", "C3"), description=channel_display(ch), indent=False,
                                   layout=W.Layout(width="150px")),
                "color": W.ColorPicker(value=DEFAULT_COLORS.get(ch, "#ffffff"), concise=True),
                "auto": W.Checkbox(value=True, description="auto range", indent=False, layout=W.Layout(width="110px")),
                "vmin": W.FloatText(value=0.0, description="min", style={"description_width": "30px"},
                                    layout=W.Layout(width="130px"), disabled=True),
                "vmax": W.FloatText(value=1000.0, description="max", style={"description_width": "30px"},
                                    layout=W.Layout(width="130px"), disabled=True),
                "gamma": W.FloatSlider(value=1.0, min=0.3, max=2.5, step=0.05, description="gamma",
                                       continuous_update=False, readout_format=".2f", style={"description_width": "45px"},
                                       layout=W.Layout(width="230px")),
                "opacity": W.FloatSlider(value=1.0, min=0.0, max=1.0, step=0.05, description="opacity",
                                         continuous_update=False, readout_format=".2f", style={"description_width": "50px"},
                                         layout=W.Layout(width="230px")),
            }
            w["auto"].observe(lambda c, w=w: self._toggle_auto(w), "value")
            self.chan_rows[ch] = w
            rows.append(W.HBox([w["show"], w["color"], w["auto"], w["vmin"], w["vmax"], w["gamma"], w["opacity"]]))
        self.channels_box = W.VBox([W.HTML("<b>Channels</b> - tick to show; the colour is ignored for the grey base image. "
                                           "'auto range' fixes the display range over the whole video (no flicker)."),
                                    *rows])

        # masks
        self.mask_rows = []
        mrows = []
        for i in range(N_MASK_SLOTS):
            m = {
                "on": W.Checkbox(value=False, description=f"mask layer {i + 1}", indent=False, layout=W.Layout(width="130px")),
                "run": W.Dropdown(options=[(r.label, str(r.path)) for r in self.seg_runs], layout=W.Layout(width="330px")),
                "channel": W.Dropdown(options=[], layout=W.Layout(width="90px")),
                "color": W.ColorPicker(value=["#00ffff", "#ffff00", "#ff4040"][i], concise=True),
                "style": W.Dropdown(options=MASK_STYLES, value="outline", layout=W.Layout(width="90px")),
                "outline_px": W.BoundedIntText(value=1, min=1, max=12, description="line px", style={"description_width": "50px"},
                                               layout=W.Layout(width="120px")),
                "outline_op": W.FloatSlider(value=1.0, min=0, max=1, step=0.05, description="line op.", continuous_update=False,
                                            readout_format=".2f", style={"description_width": "60px"}, layout=W.Layout(width="200px")),
                "fill_op": W.FloatSlider(value=0.3, min=0, max=1, step=0.05, description="fill op.", continuous_update=False,
                                         readout_format=".2f", style={"description_width": "60px"}, layout=W.Layout(width="200px")),
            }
            m["run"].observe(lambda c, m=m: self._mask_run_changed(m), "value")
            self.mask_rows.append(m)
            mrows.append(W.HBox([m["on"], m["run"], m["channel"], m["color"], m["style"]]))
            mrows.append(W.HBox([W.HTML("&nbsp;" * 14), m["outline_px"], m["outline_op"], m["fill_op"]]))
        self.masks_box = W.VBox([W.HTML("<b>Segmentation masks</b> from finished runs of notebook 01 (outline, fill or both)."
                                        + ("" if self.seg_runs else " <span style='color:#b00'>No segmentation runs found yet.</span>")),
                                 *mrows])

        # labels
        self.ts_on = W.Checkbox(value=True, description="time stamp", indent=False)
        self.ts_fmt = dropdown("format", list(TIME_FORMATS) + ["custom"], "hh:mm", "280px")
        self.ts_custom = W.Text(value="{H:02d}:{m:02d}", description="custom", style=STYLE, layout=W.Layout(width="340px"))
        self.ts_help = W.HTML("<span style='color:#666'>custom fields: {d} days, {h} hours, {m} minutes, {H} total hours, "
                              "{total_h:.1f}, {total_min}, {clock:%Y-%m-%d %H:%M}</span>")
        self.ts_zero = dropdown("0 is", [("first scan of the archive", "archive"), ("first frame of the video", "video")],
                                "archive", "340px")
        self.ts_pos = dropdown("position", CORNERS, "top-left", "280px")
        self.ts_size = slider(W.IntSlider, "font size", 28, 8, 120, 1, "280px")
        self.ts_color = _color("colour", "#ffffff")
        self.ts_bg = W.Checkbox(value=True, description="dark box behind text", indent=False)
        self.ts_prefix = W.Text(value="", description="prefix", style=STYLE, layout=W.Layout(width="280px"))
        self.sb_on = W.Checkbox(value=True, description="scale bar", indent=False)
        self.sb_len = W.BoundedFloatText(value=0.0, min=0.0, max=100000.0, description="length um", style=STYLE,
                                         layout=W.Layout(width="280px"))
        self.sb_len_help = W.HTML("<span style='color:#666'>0 = automatic round length</span>")
        self.sb_um = W.BoundedFloatText(value=0.0, min=0.0, max=100.0, step=0.01, description="um / pixel", style=STYLE,
                                        layout=W.Layout(width="280px"))
        self.sb_info = W.HTML()
        self.sb_pos = dropdown("position", CORNERS, "bottom-right", "280px")
        self.sb_thick = slider(W.IntSlider, "thickness px", 6, 1, 40, 1, "280px")
        self.sb_size = slider(W.IntSlider, "font size", 24, 8, 100, 1, "280px")
        self.sb_color = _color("colour", "#ffffff")
        self.sb_label = W.Checkbox(value=True, description="show length text", indent=False)
        self.lg_on = W.Checkbox(value=False, description="channel legend (colours)", indent=False)
        self.lg_pos = dropdown("legend position", CORNERS, "bottom-left", "280px")
        self.labels_box = W.HBox([
            W.VBox([self.ts_on, self.ts_fmt, self.ts_custom, self.ts_help, self.ts_zero, self.ts_pos, self.ts_size,
                    self.ts_color, self.ts_prefix, self.ts_bg]),
            W.VBox([self.sb_on, self.sb_um, self.sb_info, self.sb_len, self.sb_len_help, self.sb_pos, self.sb_thick,
                    self.sb_size, self.sb_color, self.sb_label, self.lg_on, self.lg_pos])])

        # crop
        def crop_field(desc):
            return W.BoundedIntText(value=0, min=0, max=10000, description=desc, style={"description_width": "50px"},
                                    layout=W.Layout(width="150px"))
        self.crop_l, self.crop_r = crop_field("left"), crop_field("right")
        self.crop_t, self.crop_b = crop_field("top"), crop_field("bottom")
        self.crop_reset = W.Button(description="reset (no crop)", layout=W.Layout(width="140px"))
        self.crop_refresh = W.Button(description="update picture", layout=W.Layout(width="140px"))
        self.crop_info = W.HTML()
        self.picker = ImagePicker(figsize=(7.0, 5.2))
        self.picker.enable_rectangle(self._on_rect)
        crop_box_ui = W.VBox([
            W.HTML("<b>Crop</b>: pixels to cut from each edge (of the stabilized frame if one is used). Type the four values, "
                   "or <b>drag a rectangle on the picture</b> (drag the corners/edges to adjust)."),
            W.HBox([self.crop_l, self.crop_r, self.crop_t, self.crop_b, self.crop_reset, self.crop_refresh]),
            self.crop_info, self.picker.widget])

        # export
        ncpu = os.cpu_count() or 1
        self.fps = W.BoundedIntText(value=10, min=1, max=120, description="FPS", style=STYLE, layout=W.Layout(width="200px"))
        self.crf = slider(W.IntSlider, "quality (CRF)", 20, 10, 35, 1, "320px")
        self.crf_help = W.HTML("<span style='color:#666'>lower = better quality / bigger file (18-23 is typical)</span>")
        self.scale = slider(W.FloatSlider, "size x", 1.0, 0.25, 1.0, 0.05, "320px", readout_format=".2f")
        self.ex_wells = W.SelectMultiple(description="wells", rows=8, style=STYLE, layout=W.Layout(width="200px"))
        self.ex_pos = W.SelectMultiple(description="positions", rows=5, style=STYLE, layout=W.Layout(width="200px"))
        self.workers = W.IntSlider(value=max(1, min(8, ncpu)), min=1, max=ncpu, description="CPU workers", style=STYLE,
                                   layout=W.Layout(width="320px"))
        self.name = W.Text(description="folder name", placeholder="auto: video_YYYYMMDD_HHMMSS", style=STYLE,
                           layout=W.Layout(width="360px"))
        self.ex_btn = W.Button(description="Export mp4 for selected wells/positions", button_style="success",
                               layout=W.Layout(width="320px", height="36px"))
        self.bar = W.IntProgress(value=0, min=0, max=1, layout=W.Layout(width="360px"))
        self.bar_label = W.HTML()
        self.ex_log = W.Output()
        export_box = W.VBox([W.HBox([self.fps, self.crf]), self.crf_help, self.scale,
                             W.HBox([self.ex_wells, self.ex_pos]), self.workers, self.name,
                             W.HBox([self.ex_btn, self.bar, self.bar_label]), self.ex_log])

        source_box = W.VBox([self.dataset, W.HBox([self.well, self.pos]), self.tp_range, self.tp_step,
                             W.HBox([self.base, self.blend])])
        self.tabs = W.Tab(children=[source_box, self.channels_box, self.masks_box, self.labels_box, crop_box_ui, export_box])
        for i, t in enumerate(["Source", "Channels", "Masks", "Time stamp & scale bar", "Crop", "Export"]):
            self.tabs.set_title(i, t)

        self.pv_tp = W.IntSlider(value=0, min=0, max=0, description="preview frame", continuous_update=False, style=STYLE,
                                 layout=W.Layout(width="520px"))
        self.pv_width = dropdown("preview width", [("700 px", 700), ("1000 px", 1000), ("1400 px", 1400)], 1000, "260px")
        self.status = W.HTML()
        self.out = W.Output()
        self.ui = W.VBox([self.tabs, W.HBox([self.pv_tp, self.pv_width]), self.status, self.out])

        self.dataset.observe(self._on_dataset, "value")
        self.well.observe(self._on_well, "value")
        self.pos.observe(self._on_pos, "value")
        self.tp_range.observe(self._on_range, "value")
        self.base.observe(self._on_change, "value")
        generic = [self.tp_step, self.blend, self.pv_tp, self.pv_width, self.ts_on, self.ts_fmt, self.ts_custom, self.ts_zero,
                   self.ts_pos, self.ts_size, self.ts_color, self.ts_prefix, self.ts_bg, self.sb_on, self.sb_len, self.sb_um,
                   self.sb_pos, self.sb_thick, self.sb_size, self.sb_color, self.sb_label, self.lg_on, self.lg_pos, self.scale]
        for r in self.chan_rows.values():
            generic += list(r.values())
        for m in self.mask_rows:
            generic += list(m.values())
        for w in generic:
            w.observe(self._on_change, "value")
        for w in (self.crop_l, self.crop_r, self.crop_t, self.crop_b):
            w.observe(self._on_crop_fields, "value")
        self.crop_reset.on_click(self._crop_reset)
        self.crop_refresh.on_click(lambda _: self._picker_refresh())
        self.tabs.observe(self._on_tab, "selected_index")
        self.ex_btn.on_click(self._export)

    # ------------------------------------------------------------------------ state
    def show(self):
        display(self.ui)
        if self.index.empty:
            self.status.value = "<span style='color:#b00'>No archive found in Archived_Data/.</span>"
            return self
        self._loading = True
        try:
            for m in self.mask_rows:
                self._mask_run_changed(m)
        finally:
            self._loading = False
        self._on_dataset()
        return self

    def _toggle_auto(self, w):
        w["vmin"].disabled = w["vmax"].disabled = w["auto"].value

    def _mask_run_changed(self, m):
        run = next((r for r in self.seg_runs if str(r.path) == m["run"].value), None)
        chans = run.channels if run else []
        cur = m["channel"].value
        m["channel"].options = chans
        m["channel"].value = cur if cur in chans else (chans[0] if chans else None)

    def _sub(self):
        return self.index[self.index.vessel_key == self.dataset.value]

    def _on_dataset(self, _=None):
        if self._loading:
            return
        sub = self._sub()
        self._loading = True
        try:
            chans = sorted(sub.channel.unique())
            for ch, row in self.chan_rows.items():
                row["show"].layout.display = "" if ch in chans else "none"
            set_opts(self.base, [("(none: black)", None)] + [(channel_display(c), c) for c in chans],
                     self.base.value if self.base.value in chans else ("Ph" if "Ph" in chans else None))
            wells = sorted(sub.well.unique(), key=well_sort_key)
            set_opts(self.well, wells, self.well.value)
            self._pos_update()
            self.ex_wells.options = [(w, w) for w in wells]
            self.ex_wells.value = (self.well.value,)
        finally:
            self._loading = False
        self._on_pos()

    def _pos_update(self):
        sub = self._sub()
        poss = sorted(int(x) for x in sub[sub.well == self.well.value].position.unique())
        set_opts(self.pos, poss, self.pos.value)
        self.ex_pos.options = [(str(p), p) for p in sorted(int(x) for x in sub.position.unique())]
        self.ex_pos.value = (self.pos.value,) if self.pos.value is not None else ()

    def _on_well(self, _=None):
        if self._loading:
            return
        self._loading = True
        try:
            self._pos_update()
        finally:
            self._loading = False
        self._on_pos()

    def _on_pos(self, _=None):
        if self._loading:
            return
        sub = self._sub()
        d = sub[(sub.well == self.well.value) & (sub.position == self.pos.value)]
        hi = int(d.tp_idx.max()) if len(d) else 0
        self._loading = True
        try:
            self.tp_range.max = max(hi, 1)
            self.tp_range.value = (0, hi)
            self.pv_tp.max = hi
            self.pv_tp.value = min(self.pv_tp.value, hi)
            if len(d):
                p = d.iloc[0].path
                um, model = pixel_size_um(p), instrument_model(p)
                self.sb_info.value = (f"<span style='color:#555'>from archive metadata: <b>{um:g} um/pixel</b>"
                                      f"{' (' + model + ')' if model else ''}; enter a value above to override</span>" if um else
                                      "<span style='color:#b00'>no pixel size found in the archive - enter um/pixel above</span>")
        finally:
            self._loading = False
        self._refresh()

    def _on_range(self, _=None):
        if self._loading:
            return
        lo, hi = self.tp_range.value
        self._loading = True
        try:
            self.pv_tp.min, self.pv_tp.max = lo, hi
            self.pv_tp.value = min(max(self.pv_tp.value, lo), hi)
        finally:
            self._loading = False
        self._refresh()

    def _on_change(self, _=None):
        if not self._loading:
            self._refresh()

    # -------------------------------------------------------------------------- spec
    def spec(self, well=None, position=None) -> VideoSpec:
        def layer(ch):
            r = self.chan_rows[ch]
            auto = r["auto"].value
            return ChannelLayer(ch, r["color"].value, r["show"].value, None if auto else r["vmin"].value,
                                None if auto else r["vmax"].value, r["gamma"].value, r["opacity"].value)
        base = None
        if self.base.value:
            b = layer(self.base.value)
            b.visible = True
            base = b
        layers = [layer(ch) for ch in self.chan_rows if ch != self.base.value and self.chan_rows[ch]["show"].layout.display != "none"]
        masks = [MaskLayer(m["run"].value, m["channel"].value, m["color"].value, m["style"].value, m["outline_px"].value,
                           m["outline_op"].value, m["fill_op"].value, m["on"].value)
                 for m in self.mask_rows if m["on"].value and m["run"].value and m["channel"].value]
        fmt = self.ts_custom.value if self.ts_fmt.value == "custom" else self.ts_fmt.value
        return VideoSpec(
            vessel_key=self.dataset.value, well=well or self.well.value, position=int(position or self.pos.value),
            tp_start=self.tp_range.value[0], tp_stop=self.tp_range.value[1], tp_step=self.tp_step.value,
            base=base, layers=layers, blend=self.blend.value, masks=masks,
            timestamp=TimestampStyle(self.ts_on.value, fmt, self.ts_zero.value, self.ts_pos.value, self.ts_size.value,
                                     self.ts_color.value, self.ts_bg.value, 0.4, 12, self.ts_prefix.value),
            scalebar=ScaleBarStyle(self.sb_on.value, self.sb_len.value or None, self.sb_um.value or None, self.sb_thick.value,
                                   self.sb_pos.value, self.sb_color.value, self.sb_label.value, self.sb_size.value),
            legend=LegendStyle(self.lg_on.value, self.lg_pos.value),
            crop=self.crop() or None, fps=self.fps.value, crf=self.crf.value, scale=self.scale.value)

    # -------------------------------------------------------------------------- crop
    def crop(self) -> tuple | None:
        c = (self.crop_l.value, self.crop_r.value, self.crop_t.value, self.crop_b.value)
        return c if any(c) else None

    def _set_crop(self, margins):
        self._loading = True
        try:
            self.crop_l.value, self.crop_r.value, self.crop_t.value, self.crop_b.value = [int(m) for m in margins]
        finally:
            self._loading = False

    def _on_rect(self, x0, x1, y0, y1):
        """Rectangle dragged with the mouse -> the four fields -> preview."""
        if self.picker._shape is None:
            return
        self._set_crop(rect_to_margins((x0, x1, y0, y1), self.picker._shape))
        self._refresh()

    def _on_crop_fields(self, _=None):
        if self._loading:
            return
        if self.picker._shape is not None:
            self.picker.set_rectangle(*margins_to_rect((self.crop_l.value, self.crop_r.value, self.crop_t.value,
                                                        self.crop_b.value), self.picker._shape))
        self._refresh()

    def _crop_reset(self, _=None):
        self._set_crop((0, 0, 0, 0))
        if self.picker._shape is not None:
            self.picker.hide_rectangle()
        self._refresh()

    def _on_tab(self, change=None):
        if self.tabs.selected_index == 4:
            self._picker_refresh()

    def _picker_refresh(self):
        """Show the uncropped composite (no text, no masks) so the crop rectangle can be drawn on it."""
        try:
            spec = self.spec().validate()
            spec = VideoSpec(**{**spec.__dict__, "crop": None, "scale": 1.0, "masks": [],
                                "timestamp": TimestampStyle(enabled=False), "scalebar": ScaleBarStyle(enabled=False),
                                "legend": LegendStyle(False)})
            frames = list_frames(self.index, spec)
            if not frames:
                return
            tp = min(frames, key=lambda f: abs(f["tp_idx"] - self.pv_tp.value))["tp_idx"]
            arr = render_preview(self.index, spec, tp, self._ranges(spec, frames), frames)
        except Exception as e:
            self.crop_info.value = f"<span style='color:#b00'>{e}</span>"
            return
        self.picker.set_image(arr)
        m = self.crop()
        if m:
            self.picker.set_rectangle(*margins_to_rect(m, arr.shape))
        else:
            self.picker.hide_rectangle()

    # ----------------------------------------------------------------------- preview
    def _ranges(self, spec, frames):
        key = (spec.well, spec.position, spec.tp_start, spec.tp_stop, spec.tp_step,
               tuple((l.channel, l.vmin, l.vmax) for l in ([spec.base] if spec.base else []) + spec.active_layers()))
        if key not in self._ranges_cache:
            self._ranges_cache = {key: resolve_ranges(frames, spec)}      # keep only the latest
        return self._ranges_cache[key]

    def render(self):
        spec = self.spec().validate()
        frames = list_frames(self.index, spec)
        if not frames:
            return None, spec
        tp = min(frames, key=lambda f: abs(f["tp_idx"] - self.pv_tp.value))["tp_idx"]
        return render_preview(self.index, spec, tp, self._ranges(spec, frames), frames), spec

    def _refresh(self):
        with self.out:
            self.out.clear_output(wait=True)
            if self.well.value is None or self.pos.value is None:
                return
            try:
                arr, spec = self.render()
            except Exception as e:
                self.status.value = f"<span style='color:#b00'>{e}</span>"
                return
            if arr is None:
                self.status.value = "<span style='color:#b00'>no time point has images for every shown channel</span>"
                return
            n = len(list_frames(self.index, spec))
            self.status.value = (f"<span style='color:#555'>{n} frames x {arr.shape[1]}x{arr.shape[0]} px, "
                                 f"{n / spec.fps:.1f} s at {spec.fps} FPS</span>")
            self.crop_info.value = (f"<span style='color:#555'>cropped output: {arr.shape[1]}x{arr.shape[0]} px</span>"
                                    if spec.crop else "<span style='color:#555'>no crop</span>")
            img = Image.fromarray(arr)
            w = self.pv_width.value
            if img.width > w:
                img = img.resize((w, int(img.height * w / img.width)), Image.LANCZOS)
            display(img)

    # ------------------------------------------------------------------------ export
    def _export(self, _=None):
        self.ex_log.clear_output()
        with self.ex_log:
            try:
                wells, poss = list(self.ex_wells.value), list(self.ex_pos.value)
                if not wells or not poss:
                    raise ValueError("select at least one well and one position")
                tmpl = self.spec(wells[0], poss[0]).validate()
                self.ex_btn.disabled = True
                print(f"Exporting {len(wells) * len(poss)} video(s) with {self.workers.value} workers ...")

                def prog(label, done, total):
                    self.bar.max, self.bar.value = max(total, 1), done
                    self.bar_label.value = f"{label}: {done}/{total} frames"
                d = export_videos(self.index, tmpl, wells, poss, self.project.videos_dir, self.name.value.strip() or None,
                                  n_jobs=self.workers.value, progress=prog)
                self.last_dir = d
                print(f"Done -> {d.resolve()}")
                for f in sorted(d.glob("*.mp4")):
                    print("  ", f.name, f"{f.stat().st_size / 1e6:.1f} MB")
            except Exception:
                traceback.print_exc()
            finally:
                self.ex_btn.disabled = False


def launch(project: Project, index=None) -> VideoViewer:
    return VideoViewer(project, index).show()
