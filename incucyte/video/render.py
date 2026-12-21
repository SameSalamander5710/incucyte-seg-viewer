"""Frame rendering and mp4 export.

One video = one well + position over a range of time points: the phase image as grey base, fluorescence
channels laid over it in chosen colours (see ``compose``), optional segmentation masks, time stamp and a
scale bar whose pixel size comes from the archive metadata (``core.metadata``). Frames are rendered in
parallel and streamed in order into an H.264 mp4 (imageio + ffmpeg).
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image

from incucyte.core.archive import channel_display, path_lookup, read_image
from incucyte.core.metadata import pixel_size_um
from incucyte.core.results import new_run_dir, open_run, write_meta
from incucyte.segmentation.masks import LabelSource
from .compose import BLENDS, ChannelLayer, auto_range, composite, hex_to_rgb, normalise, to_uint8
from .overlays import LegendStyle, MaskLayer, ScaleBarStyle, TimestampStyle, draw_labels, draw_masks


@dataclass
class VideoSpec:
    vessel_key: str
    well: str
    position: int
    tp_start: int = 0
    tp_stop: int | None = None
    tp_step: int = 1
    base: ChannelLayer | None = None                    # grey base image (usually phase "Ph"); None = black
    layers: list[ChannelLayer] = field(default_factory=list)   # fluorescence layers, bottom to top
    blend: str = "alpha"
    masks: list[MaskLayer] = field(default_factory=list)
    timestamp: TimestampStyle = field(default_factory=TimestampStyle)
    scalebar: ScaleBarStyle = field(default_factory=ScaleBarStyle)
    legend: LegendStyle = field(default_factory=LegendStyle)
    fps: int = 10
    crf: int = 20                                       # x264 quality: 14 (large/best) ... 28 (small)
    crop: tuple[int, int, int, int] | None = None       # margins to cut (left, right, top, bottom) in image pixels
    scale: float = 1.0                                  # output size relative to the image (0.25-1.0)
    range_samples: int = 12                             # frames used to fix automatic display ranges

    def validate(self):
        if self.blend not in BLENDS:
            raise ValueError(f"blend must be one of {BLENDS}")
        if not 0.1 <= self.scale <= 1.0:
            raise ValueError("scale must be between 0.1 and 1.0")
        if self.fps < 1:
            raise ValueError("fps must be >= 1")
        if self.crop is not None and (len(self.crop) != 4 or min(self.crop) < 0):
            raise ValueError("crop must be four non-negative margins (left, right, top, bottom)")
        if self.base is None and not [l for l in self.layers if l.visible]:
            raise ValueError("nothing to show: enable the base image or at least one channel")
        return self

    def to_dict(self):
        return asdict(self)

    def active_layers(self):
        return [l for l in self.layers if l.visible]


# ---------------------------------------------------------------------------------- frames
def list_frames(index: pd.DataFrame, spec: VideoSpec) -> list[dict]:
    """Time points of the spec for which every shown channel has an image. Each dict: tp_idx, timestamp,
    elapsed_h, paths {channel: path}."""
    need = ([spec.base.channel] if spec.base else []) + [l.channel for l in spec.active_layers()]
    d = index[(index.vessel_key == spec.vessel_key) & (index.well == spec.well) & (index.position == spec.position)
              & index.channel.isin(need)]
    stop = spec.tp_stop if spec.tp_stop is not None else int(d.tp_idx.max()) if len(d) else 0
    d = d[(d.tp_idx >= spec.tp_start) & (d.tp_idx <= stop) & ((d.tp_idx - spec.tp_start) % max(1, spec.tp_step) == 0)]
    frames = []
    for tp, g in d.groupby("tp_idx"):
        paths = dict(zip(g.channel, g.path))
        if all(c in paths for c in need):
            r = g.iloc[0]
            frames.append({"tp_idx": int(tp), "timestamp": pd.Timestamp(r.timestamp).to_pydatetime(),
                           "elapsed_h": float(r.elapsed_h), "paths": paths})
    return frames


def resolve_ranges(frames: list[dict], spec: VideoSpec) -> dict[str, tuple[float, float]]:
    """Display range per channel: the layer's own vmin/vmax, else percentiles pooled over a few frames."""
    ranges = {}
    sample = frames[::max(1, len(frames) // max(1, spec.range_samples))] or frames
    for layer in ([spec.base] if spec.base else []) + spec.active_layers():
        if layer.vmin is not None and layer.vmax is not None:
            ranges[layer.channel] = (float(layer.vmin), float(layer.vmax))
        else:
            # fluorescence: start the range at the background (most pixels are background, so a middle percentile
            # approximates it) so the background does not tint the phase image; base image: near full range
            lo, hi = auto_range([read_image(f["paths"][layer.channel]) for f in sample],
                                lo_pct=60.0 if layer is not spec.base else 0.5, hi_pct=99.8 if layer is not spec.base else 99.5)
            ranges[layer.channel] = (float(layer.vmin) if layer.vmin is not None else lo,
                                     float(layer.vmax) if layer.vmax is not None else hi)
    return ranges


MIN_CROP_PX = 16


def crop_box(shape, crop) -> tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` of the image part kept after cutting the margins ``crop = (left, right, top, bottom)``."""
    h, w = shape[:2]
    l, r, t, b = (0, 0, 0, 0) if not crop else [int(v) for v in crop]
    y0, y1, x0, x1 = t, h - b, l, w - r
    if y1 - y0 < MIN_CROP_PX or x1 - x0 < MIN_CROP_PX:
        raise ValueError(f"crop (left {l}, right {r}, top {t}, bottom {b}) leaves less than {MIN_CROP_PX} px of the "
                         f"{w}x{h} image")
    return y0, y1, x0, x1


def _even(n: int) -> int:
    return max(2, n - (n % 2))


def output_size(shape, scale: float) -> tuple[int, int]:
    return _even(int(round(shape[1] * scale))), _even(int(round(shape[0] * scale)))     # (width, height)


def render_frame(frame: dict, spec: VideoSpec, ranges: dict, mask_sources: list[LabelSource | None],
                 um_per_px: float | None, zero_h: float = 0.0) -> np.ndarray:
    """uint8 RGB frame (even width/height)."""
    base_img = None
    shape = None
    if spec.base:
        raw = read_image(frame["paths"][spec.base.channel])
        shape = raw.shape
        base_img = normalise(raw, *ranges[spec.base.channel], spec.base.gamma) * float(spec.base.opacity)
    layers = []
    for l in spec.active_layers():
        raw = read_image(frame["paths"][l.channel])
        shape = shape or raw.shape
        layers.append((normalise(raw, *ranges[l.channel], l.gamma), hex_to_rgb(l.color), l.opacity))
    rgb = to_uint8(composite(base_img, layers, spec.blend, shape))
    y0c, y1c, x0c, x1c = crop_box(shape, spec.crop)
    if spec.crop:
        rgb = rgb[y0c:y1c, x0c:x1c]
    shape = rgb.shape[:2]                                   # size of what is kept: all later steps work on this
    W, H = output_size(shape, spec.scale)
    if (W, H) != (rgb.shape[1], rgb.shape[0]):
        rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.LANCZOS))
    label_layers = []
    if spec.masks:
        yi = (np.arange(H) * shape[0] / H).astype(int)
        xi = (np.arange(W) * shape[1] / W).astype(int)
        for ml, src in zip(spec.masks, mask_sources):
            if not ml.visible or src is None:
                continue
            lab = src.get(ml.channel, spec.well, spec.position, frame["tp_idx"])
            if lab is not None:
                lab = lab[y0c:y1c, x0c:x1c]
                label_layers.append((lab[np.ix_(yi, xi)] if (W, H) != (shape[1], shape[0]) else lab, ml))
    rgb = draw_masks(rgb, label_layers)
    eff_um = um_per_px / (W / shape[1]) if um_per_px else None
    legend_items = ([(channel_display(spec.base.channel), "#ffffff")] if spec.base else []) + [
        (channel_display(l.channel), l.color) for l in spec.active_layers()]
    return draw_labels(rgb, elapsed_h=frame["elapsed_h"] - zero_h, clock=frame["timestamp"], ts=spec.timestamp,
                       sb=spec.scalebar, um_per_px=eff_um, legend=spec.legend, legend_items=legend_items)


def make_mask_sources(spec: VideoSpec, lut: dict) -> list[LabelSource | None]:
    out = []
    for ml in spec.masks:
        if not ml.visible:
            out.append(None)
            continue
        run = open_run(ml.run)
        if run.vessel_key not in (None, spec.vessel_key):
            raise ValueError(f"mask run '{run.name}' belongs to {run.vessel_key}, not {spec.vessel_key}")
        out.append(LabelSource(run, lut=lut))
    return out


def resolve_um_per_px(spec: VideoSpec, frames: list[dict]) -> float | None:
    if spec.scalebar.um_per_px:
        return float(spec.scalebar.um_per_px)
    for f in frames[:1]:
        return pixel_size_um(next(iter(f["paths"].values())))
    return None


def _zero_h(spec: VideoSpec, frames: list[dict]) -> float:
    return frames[0]["elapsed_h"] if spec.timestamp.zero == "video" and frames else 0.0


def _chunk_lut(index_lut: dict, spec: VideoSpec, chunk: list[dict]) -> dict:
    chans = {m.channel for m in spec.masks if m.visible}
    return {(spec.vessel_key, c, spec.well, int(spec.position), f["tp_idx"]):
            index_lut.get((spec.vessel_key, c, spec.well, int(spec.position), f["tp_idx"]))
            for f in chunk for c in chans}


def _render_chunk(chunk, spec, ranges, lut, um_per_px, zero_h):
    sources = make_mask_sources(spec, lut)
    return [render_frame(f, spec, ranges, sources, um_per_px, zero_h) for f in chunk]


def render_preview(index: pd.DataFrame, spec: VideoSpec, tp_idx: int, ranges: dict | None = None,
                   frames: list[dict] | None = None) -> np.ndarray:
    """Render one frame of the spec (for the UI)."""
    frames = frames if frames is not None else list_frames(index, spec)
    fr = next((f for f in frames if f["tp_idx"] == tp_idx), None)
    if fr is None:
        raise KeyError(f"time point {tp_idx} has no image for every shown channel")
    ranges = ranges or resolve_ranges(frames, spec)
    sources = make_mask_sources(spec, path_lookup(index))
    return render_frame(fr, spec, ranges, sources, resolve_um_per_px(spec, frames), _zero_h(spec, frames))


# ---------------------------------------------------------------------------------- export
def export_video(index: pd.DataFrame, spec: VideoSpec, out_file: str | Path, n_jobs: int = 8, chunk_frames: int = 4,
                 progress: Callable[[int, int], None] | None = None) -> dict:
    """Render all frames of ``spec`` (in parallel) and write an H.264 mp4. Returns info about the file."""
    import imageio
    spec.validate()
    t0 = time.perf_counter()
    frames = list_frames(index, spec)
    if not frames:
        raise ValueError(f"no time points with images for every shown channel ({spec.well} pos{spec.position})")
    ranges = resolve_ranges(frames, spec)
    um = resolve_um_per_px(spec, frames)
    zero = _zero_h(spec, frames)
    lut = path_lookup(index)
    chunks = [frames[i:i + chunk_frames] for i in range(0, len(frames), chunk_frames)]
    n_jobs = max(1, min(int(n_jobs), os.cpu_count() or 1, len(chunks)))
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_file), fps=spec.fps, codec="libx264", pixelformat="yuv420p",
                                macro_block_size=1, ffmpeg_params=["-crf", str(int(spec.crf)), "-preset", "medium"])
    done = 0
    try:
        if n_jobs == 1:
            gen = (_render_chunk(c, spec, ranges, _chunk_lut(lut, spec, c), um, zero) for c in chunks)
        else:
            from joblib import Parallel, delayed
            gen = Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_render_chunk)(c, spec, ranges, _chunk_lut(lut, spec, c), um, zero) for c in chunks)
        for rendered in gen:
            for arr in rendered:
                writer.append_data(arr)
                done += 1
            if progress:
                progress(done, len(frames))
    finally:
        writer.close()
    return {"file": str(out_file), "frames": done, "fps": spec.fps, "um_per_px": um,
            "seconds": round(time.perf_counter() - t0, 1), "ranges": ranges}


def export_videos(index: pd.DataFrame, template: VideoSpec, wells: list[str], positions: list[int], out_root,
                  name: str | None = None, n_jobs: int = 8,
                  progress: Callable[[str, int, int], None] | None = None) -> Path:
    """One mp4 per well/position (settings of ``template``) into ``<out_root>/<name>/`` + ``params.json``."""
    d = new_run_dir(out_root, name, "video")
    results = []
    jobs = [(w, p) for w in wells for p in positions]
    for w, p in jobs:
        spec = VideoSpec(**{**template.__dict__, "well": w, "position": int(p)})
        if not list_frames(index, spec):
            results.append({"well": w, "position": p, "file": None, "note": "no images"})
            continue
        info = export_video(index, spec, d / f"{w}_pos{p}.mp4", n_jobs=n_jobs,
                            progress=(lambda a, b, _l=f"{w} pos{p}": progress(_l, a, b)) if progress else None)
        results.append({"well": w, "position": p, **{k: v for k, v in info.items() if k != "ranges"}})
    sources = [{"run": Path(m.run).name, "kind": "segmentation", "channel": m.channel} for m in template.masks if m.visible]
    write_meta(d, "video", {"vessel_key": template.vessel_key, "spec": template.to_dict(), "videos": results}, sources=sources)
    return d
