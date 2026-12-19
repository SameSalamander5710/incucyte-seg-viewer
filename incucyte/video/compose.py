"""Channel compositing for video frames / snapshots (pure numpy).

Typical Incucyte-style merge: the phase image is the grey base, each fluorescence channel is
normalised to 0-1 (fixed display range) and laid over it in its own colour. Blend modes:

``alpha``   out = (1 - a) * out + a * colour,  a = intensity * opacity      (colour replaces what is below, where bright)
``screen``  out = 1 - (1 - out) * (1 - colour * intensity * opacity)        (soft additive, never clips)
``add``     out = clip(out + colour * intensity * opacity)                  (plain additive)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BLENDS = ("alpha", "screen", "add")


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        raise ValueError(f"colour '{color}' is not a hex value like #ff8800")
    return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


@dataclass
class ChannelLayer:
    channel: str
    color: str = "#ffffff"          # fluorescence colour (ignored for the grey base image)
    visible: bool = True
    vmin: float | None = None       # display range; None = automatic (percentiles over the whole video)
    vmax: float | None = None
    gamma: float = 1.0              # <1 brightens dim signal
    opacity: float = 1.0            # 0-1 strength of the layer


def auto_range(images, lo_pct: float = 1.0, hi_pct: float = 99.8) -> tuple[float, float]:
    """Display range from percentiles of several frames pooled (so brightness stays constant over the video)."""
    sample = np.concatenate([np.asarray(im)[::4, ::4].ravel() for im in images])
    lo, hi = np.percentile(sample, [lo_pct, hi_pct])
    return (float(lo), float(hi) if hi > lo else float(lo) + 1.0)


def normalise(img: np.ndarray, vmin: float, vmax: float, gamma: float = 1.0) -> np.ndarray:
    x = np.clip((img.astype(np.float32) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    return x ** gamma if gamma != 1.0 else x


def composite(base: np.ndarray | None, layers: list[tuple[np.ndarray, tuple, float]], blend: str = "alpha",
              shape: tuple | None = None) -> np.ndarray:
    """``base``: 0-1 grey image or None (black); ``layers``: ``(normalised image, rgb 0-1, opacity)`` bottom to top.
    Returns float32 HxWx3 in 0-1."""
    if blend not in BLENDS:
        raise ValueError(f"blend must be one of {BLENDS}")
    if base is not None:
        out = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
    else:
        out = np.zeros((*shape, 3), np.float32)
    for img, rgb, opacity in layers:
        a = (img * float(opacity))[..., None]
        col = np.asarray(rgb, np.float32)[None, None, :]
        if blend == "alpha":
            out = out * (1.0 - a) + col * a
        elif blend == "screen":
            out = 1.0 - (1.0 - out) * (1.0 - col * a)
        else:
            out = np.clip(out + col * a, 0.0, 1.0)
    return out


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
