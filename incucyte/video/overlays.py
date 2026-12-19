"""Overlays drawn on a finished RGB uint8 frame: segmentation masks, time stamp, scale bar, channel legend."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage import segmentation

from .compose import hex_to_rgb

CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
MASK_STYLES = ("outline", "fill", "both")

TIME_FORMATS = {
    "hh:mm": "{H:02d}:{m:02d}",
    "d hh:mm": "{d}d {h:02d}:{m:02d}",
    "Xd Xh Xm": "{d}d {h}h {m}m",
    "hours (0.0 h)": "{total_h:.1f} h",
    "total hh:mm": "{H:02d}:{m:02d}",
    "clock": "{clock:%Y-%m-%d %H:%M}",
    "clock time": "{clock:%H:%M}",
}


@dataclass
class MaskLayer:
    run: str                         # segmentation run folder
    channel: str
    color: str = "#ffff00"
    style: str = "outline"           # outline | fill | both
    outline_px: int = 1              # thickness at output resolution
    outline_opacity: float = 1.0
    fill_opacity: float = 0.3
    visible: bool = True


@dataclass
class TimestampStyle:
    enabled: bool = True
    fmt: str = "hh:mm"               # key of TIME_FORMATS or a custom format string (see time_fields)
    zero: str = "archive"            # "archive": 0 = first scan of the vessel; "video": 0 = first frame of the video
    position: str = "top-left"
    font_size: int = 28
    color: str = "#ffffff"
    background: bool = True
    background_opacity: float = 0.4
    margin: int = 12
    prefix: str = ""


@dataclass
class ScaleBarStyle:
    enabled: bool = True
    length_um: float | None = None   # None = automatic "nice" length (~15 % of the width)
    um_per_px: float | None = None   # None = from the archive metadata
    thickness: int = 6
    position: str = "bottom-right"
    color: str = "#ffffff"
    label: bool = True
    font_size: int = 24
    background: bool = True
    background_opacity: float = 0.4
    margin: int = 16


@dataclass
class LegendStyle:
    enabled: bool = False
    position: str = "bottom-left"
    font_size: int = 24
    margin: int = 16


def time_fields(elapsed_h: float, clock: datetime) -> dict:
    total_min = int(round(elapsed_h * 60))
    d, rem = divmod(total_min, 24 * 60)
    h, m = divmod(rem, 60)
    return {"d": d, "h": h, "m": m, "H": total_min // 60, "total_h": elapsed_h, "total_min": total_min, "clock": clock}


def format_time(style: TimestampStyle, elapsed_h: float, clock: datetime) -> str:
    pattern = TIME_FORMATS.get(style.fmt, style.fmt)
    return style.prefix + pattern.format(**time_fields(elapsed_h, clock))


_FONT_PATH: str | None = None


def _font(size: int):
    """DejaVu Sans as bundled with matplotlib (has the micro sign and works on every OS); falls back to Pillow's default."""
    global _FONT_PATH
    if _FONT_PATH is None:
        try:
            from matplotlib import font_manager
            _FONT_PATH = font_manager.findfont("DejaVu Sans", fallback_to_default=True)
        except Exception:
            _FONT_PATH = ""
    try:
        if _FONT_PATH:
            return ImageFont.truetype(_FONT_PATH, int(size))
    except OSError:
        pass
    return ImageFont.load_default(size=int(size))


def nice_length_um(target_um: float) -> float:
    """Round ``target_um`` down to 1, 2 or 5 x 10^n."""
    if target_um <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(target_um))
    for m in (5, 2, 1):
        if m * e <= target_um:
            return float(m * e)
    return float(e)


def _anchor(corner: str, w: int, h: int, bw: int, bh: int, margin: int):
    x = margin if corner.endswith("left") else w - bw - margin
    y = margin if corner.startswith("top") else h - bh - margin
    return x, y


def _box(draw_rgba, xy, size, rgb, opacity):
    x, y = xy
    draw_rgba.rectangle([x, y, x + size[0], y + size[1]], fill=(*[int(c * 255) for c in rgb], int(255 * opacity)))


# ------------------------------------------------------------------------------- masks
def draw_masks(frame: np.ndarray, label_layers: list[tuple[np.ndarray, MaskLayer]]) -> np.ndarray:
    """Draw masks (label image at the frame's resolution, layer settings) onto a uint8 RGB frame."""
    if not label_layers:
        return frame
    out = frame.astype(np.float32)
    for labels, ml in label_layers:
        if not ml.visible or labels is None or not labels.any():
            continue
        rgb = np.asarray(hex_to_rgb(ml.color), np.float32) * 255.0
        if ml.style in ("fill", "both"):
            m = labels > 0
            out[m] = out[m] * (1 - ml.fill_opacity) + rgb * ml.fill_opacity
        if ml.style in ("outline", "both"):
            b = segmentation.find_boundaries(labels, mode="inner")
            if ml.outline_px > 1:
                b = ndi.binary_dilation(b, iterations=ml.outline_px - 1) & (labels > 0)
            out[b] = out[b] * (1 - ml.outline_opacity) + rgb * ml.outline_opacity
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------- text / bar
def draw_labels(frame: np.ndarray, *, elapsed_h: float | None, clock: datetime | None, ts: TimestampStyle | None,
                sb: ScaleBarStyle | None, um_per_px: float | None, legend: LegendStyle | None = None,
                legend_items: list[tuple[str, str]] | None = None) -> np.ndarray:
    """Add time stamp, scale bar and channel legend. ``um_per_px`` is the pixel size of *this* frame (after any resizing)."""
    h, w = frame.shape[:2]
    img = Image.fromarray(frame).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)

    if ts is not None and ts.enabled and elapsed_h is not None:
        text = format_time(ts, elapsed_h, clock or datetime.now())
        f = _font(ts.font_size)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        pad = max(4, ts.font_size // 4)
        bw, bh = r - l + 2 * pad, b - t + 2 * pad
        x, y = _anchor(ts.position, w, h, bw, bh, ts.margin)
        if ts.background:
            _box(d, (x, y), (bw, bh), (0, 0, 0), ts.background_opacity)
        d.text((x + pad - l, y + pad - t), text, font=f, fill=(*[int(c * 255) for c in hex_to_rgb(ts.color)], 255))

    if sb is not None and sb.enabled and um_per_px:
        length_um = sb.length_um or nice_length_um(0.15 * w * um_per_px)
        length_px = max(2, int(round(length_um / um_per_px)))
        f = _font(sb.font_size)
        label = f"{length_um:g} \u00b5m" if sb.label else ""
        l, t, r, b = d.textbbox((0, 0), label, font=f) if label else (0, 0, 0, 0)
        pad = max(4, sb.font_size // 4)
        tw, th = (r - l), (b - t)
        bw = max(length_px, tw) + 2 * pad
        bh = sb.thickness + (th + pad if label else 0) + 2 * pad
        x, y = _anchor(sb.position, w, h, bw, bh, sb.margin)
        if sb.background:
            _box(d, (x, y), (bw, bh), (0, 0, 0), sb.background_opacity)
        col = (*[int(c * 255) for c in hex_to_rgb(sb.color)], 255)
        bx = x + (bw - length_px) // 2
        by = y + bh - pad - sb.thickness
        d.rectangle([bx, by, bx + length_px - 1, by + sb.thickness - 1], fill=col)
        if label:
            d.text((x + (bw - tw) // 2 - l, y + pad - t), label, font=f, fill=col)

    if legend is not None and legend.enabled and legend_items:
        f = _font(legend.font_size)
        pad = max(3, legend.font_size // 5)
        lh = legend.font_size + pad
        widths = [d.textlength(txt, font=f) for txt, _ in legend_items]
        bw, bh = int(max(widths)) + 2 * pad, lh * len(legend_items) + pad
        x, y = _anchor(legend.position, w, h, bw, bh, legend.margin)
        _box(d, (x, y), (bw, bh), (0, 0, 0), 0.4)
        for i, (txt, color) in enumerate(legend_items):
            d.text((x + pad, y + pad // 2 + i * lh), txt, font=f, fill=(*[int(c * 255) for c in hex_to_rgb(color)], 255))

    return np.asarray(Image.alpha_composite(img, over).convert("RGB"))
