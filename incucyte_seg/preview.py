"""Matplotlib drawing for the interactive preview (kept separate so it is testable)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage import color, segmentation

from .segmentation import SegParams, SegResult


def crop_window(shape, zoom: int, cy: int, cx: int):
    """Return (y0, y1, x0, x1) of the zoomed window centred near (cy, cx)."""
    H, W = shape
    hh, hw = max(8, H // zoom), max(8, W // zoom)
    y0 = int(np.clip(cy - hh // 2, 0, H - hh))
    x0 = int(np.clip(cx - hw // 2, 0, W - hw))
    return y0, y0 + hh, x0, x0 + hw


def stretch(ref: np.ndarray, lo_pct=0.5, hi_pct=99.8):
    """Display range from percentiles of the whole frame, so panning keeps contrast."""
    sub = ref[::2, ::2] if ref.size > 400_000 else ref
    lo, hi = np.percentile(sub, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1
    return float(lo), float(hi)


def draw_preview(raw: np.ndarray, res: SegResult, p: SegParams, *, title: str = "",
                 zoom: int = 1, cy: int | None = None, cx: int | None = None,
                 left: str = "raw", overlay: str = "outlines", show_hist: bool = True,
                 figsize=(16, 5.4)):
    """Build the figure: [image | segmentation overlay | histogram with threshold]."""
    H, W = raw.shape
    cy = H // 2 if cy is None else cy
    cx = W // 2 if cx is None else cx
    y0, y1, x0, x1 = crop_window(raw.shape, zoom, cy, cx)
    sl = (slice(y0, y1), slice(x0, x1))

    img_src = raw if left == "raw" else res.processed
    lo, hi = stretch(img_src)
    view_n = np.clip((img_src[sl].astype(np.float32) - lo) / (hi - lo), 0, 1)
    rlo, rhi = stretch(raw)
    raw_view = np.clip((raw[sl].astype(np.float32) - rlo) / (rhi - rlo), 0, 1)
    lab = res.labels[sl]

    ncols = 3 if show_hist else 2
    fig, axes = plt.subplots(1, ncols, figsize=figsize, gridspec_kw={"width_ratios": [1, 1, 0.8][:ncols]})
    axes[0].imshow(view_n, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title(title or ("raw" if left == "raw" else "processed"), fontsize=10)

    base = np.dstack([raw_view] * 3)
    if overlay == "filled":
        rgb = color.label2rgb(lab, image=raw_view, bg_label=0, alpha=0.4)
    else:
        b = segmentation.find_boundaries(lab, mode="inner")
        thick = int(np.ceil(max(lab.shape) / 700))
        if thick > 1:
            b = ndi.binary_dilation(b, iterations=thick - 1) & (lab > 0)
        rgb = base.copy()
        rgb[b] = (1.0, 0.85, 0.1)
    axes[1].imshow(rgb, interpolation="nearest")
    areas = np.bincount(res.labels.ravel())[1:]
    med = f"{np.median(areas):.0f}" if areas.size else "-"
    axes[1].set_title(f"{res.n_objects} objects | median {med} px | thr {res.threshold:.4g}"
                      f" ({p.thr_mode}) | split {p.split} | zoom {zoom}x", fontsize=10)
    for ax in axes[:2]:
        ax.axis("off")

    if show_hist:
        ax = axes[2]
        vals = res.processed[::2, ::2].ravel()
        vmax = float(np.percentile(vals, 99.99)) if vals.size else 1.0
        ax.hist(vals, bins=200, range=(float(vals.min()), max(vmax, res.threshold * 1.2)), color="0.45")
        ax.axvline(res.threshold, color="tab:red", lw=1.5, label=f"threshold {res.threshold:.4g}")
        ax.set_yscale("log")
        ax.set_xlabel("processed intensity")
        ax.set_ylabel("pixels (÷4)")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        ax.set_title("histogram of thresholded image", fontsize=10)
    fig.tight_layout()
    return fig
