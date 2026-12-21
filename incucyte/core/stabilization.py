"""Frame stabilization parameters and how to apply them (shared by video export, tracking, ...).

Why this lives in ``core``: the stabilization *tool* (notebook 06) computes the numbers, but every other tool that
wants stabilized frames or coordinates only needs to *read and apply* them - so that code must sit below all tools.

Conventions
-----------
* ``(dx, dy)`` of a frame is the shift to APPLY to that frame's content to line it up with the reference frame:
  ``aligned[y, x] = frame[y - dy, x - dx]``  (``dx > 0`` moves the content to the right, ``dy > 0`` downwards).
  A feature seen at ``(x, y)`` in the raw frame is at ``(x + dx, y + dy)`` in the aligned frame.
* ``crop = (left, right, top, bottom)`` are margins (pixels) cut from the *aligned* frame, which has the same size as the
  raw frame. With the automatic crop (``valid_crop``) every frame is fully inside the field of view, so the stabilized
  view contains real pixels only. A larger crop than that is allowed: missing pixels are filled with ``fill``.
* The stabilized view of frame t is ``img[y0 - dy : y1 - dy, x0 - dx : x1 - dx]`` with
  ``x0 = left, x1 = W - right, y0 = top, y1 = H - bottom``; a feature at ``(x, y)`` in the raw frame is at
  ``(x + dx - x0, y + dy - y0)`` in the stabilized view.
* Integer offsets are applied by slicing (pixel values untouched - safe for intensity measurements and masks);
  fractional offsets are applied with bilinear interpolation.

Result folder ``Analysis/stabilization/<name>/``: ``offsets.csv`` (one row per frame), ``units.csv`` (one row per
well/position with its crop), ``params.json`` (``kind: "stabilization"``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .results import RunInfo, new_run_dir, open_run, write_meta

KIND_STABILIZATION = "stabilization"
SOURCES = ("auto", "manual", "aligner", "interp")
FRAME_COLUMNS = ["tp_idx", "dx", "dy", "source", "quality", "ok"]
OFFSET_COLUMNS = ["vessel_key", "well", "position", *FRAME_COLUMNS]
UNIT_COLUMNS = ["vessel_key", "well", "position", "height", "width", "crop_left", "crop_right", "crop_top",
                "crop_bottom", "out_height", "out_width", "method", "channel"]


# --------------------------------------------------------------------------------- maths
def valid_crop(dx, dy) -> tuple[int, int, int, int]:
    """Smallest margins ``(left, right, top, bottom)`` such that every frame (shifted by its dx, dy) fully covers the view."""
    dx, dy = np.asarray(dx, float), np.asarray(dy, float)
    if dx.size == 0:
        return 0, 0, 0, 0
    left = max(0, math.ceil(dx.max() - 1e-9))
    right = max(0, math.ceil(-dx.min() - 1e-9))
    top = max(0, math.ceil(dy.max() - 1e-9))
    bottom = max(0, math.ceil(-dy.min() - 1e-9))
    return int(left), int(right), int(top), int(bottom)


def crop_box(shape, crop) -> tuple[int, int, int, int]:
    """``(y0, y1, x0, x1)`` of the stabilized view in aligned coordinates."""
    h, w = shape[:2]
    l, r, t, b = [int(v) for v in crop]
    y0, y1, x0, x1 = t, h - b, l, w - r
    if y1 <= y0 or x1 <= x0:
        raise ValueError(f"crop (left {l}, right {r}, top {t}, bottom {b}) leaves nothing of the {w}x{h} image")
    return y0, y1, x0, x1


def _is_int(v: float) -> bool:
    return abs(v - round(v)) < 1e-6


def extract(img: np.ndarray, dx: float, dy: float, crop, fill=0) -> np.ndarray:
    """Stabilized view of ``img`` (2-D, or H x W x C): shift by (dx, dy), then cut the ``crop`` margins."""
    h, w = img.shape[:2]
    y0, y1, x0, x1 = crop_box((h, w), crop)
    if _is_int(dx) and _is_int(dy):
        dxi, dyi = int(round(dx)), int(round(dy))
        out = np.full((y1 - y0, x1 - x0) + img.shape[2:], fill, dtype=img.dtype)
        sy0, sx0 = y0 - dyi, x0 - dxi                         # source coordinates of the view's top-left corner
        ys0, ys1 = max(sy0, 0), min(sy0 + (y1 - y0), h)
        xs0, xs1 = max(sx0, 0), min(sx0 + (x1 - x0), w)
        if ys1 > ys0 and xs1 > xs0:
            out[ys0 - sy0:ys1 - sy0, xs0 - sx0:xs1 - sx0] = img[ys0:ys1, xs0:xs1]
        return out
    shift = (dy, dx) + (0,) * (img.ndim - 2)
    moved = ndi.shift(img.astype(np.float32), shift, order=1, mode="constant", cval=float(fill))
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        moved = np.clip(np.rint(moved), info.min, info.max)
    return moved[y0:y1, x0:x1].astype(img.dtype)


# ---------------------------------------------------------------------------------- unit
@dataclass
class UnitStab:
    """Stabilization of one well/position: per-frame offsets and the common crop."""
    vessel_key: str
    well: str
    position: int
    shape: tuple[int, int]                                   # (height, width) of the raw images
    frames: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=FRAME_COLUMNS))
    crop: tuple[int, int, int, int] = (0, 0, 0, 0)
    method: str = ""
    channel: str = "Ph"
    _lookup: dict | None = field(default=None, repr=False, compare=False)

    # ---- frame table
    def _norm(self):
        f = self.frames.copy()
        for c, default in (("source", "manual"), ("quality", np.nan), ("ok", True)):
            if c not in f.columns:
                f[c] = default
        f = f[FRAME_COLUMNS].astype({"tp_idx": int, "dx": float, "dy": float, "source": str, "quality": float, "ok": bool})
        self.frames = f.sort_values("tp_idx").reset_index(drop=True)
        self._lookup = None
        return self

    def _lut(self) -> dict:
        if self._lookup is None:
            self._lookup = {int(t): (float(x), float(y)) for t, x, y in zip(self.frames.tp_idx, self.frames.dx, self.frames.dy)}
        return self._lookup

    @property
    def key(self) -> tuple:
        return (self.vessel_key, self.well, int(self.position))

    @property
    def tp_indices(self) -> list[int]:
        return sorted(self._lut())

    def has_frame(self, tp_idx: int) -> bool:
        return int(tp_idx) in self._lut()

    def offset(self, tp_idx: int) -> tuple[float, float]:
        try:
            return self._lut()[int(tp_idx)]
        except KeyError:
            raise KeyError(f"no stabilization for time point {tp_idx} of {self.well} pos{self.position}") from None

    def set_offset(self, tp_idx: int, dx: float, dy: float, source: str = "manual", quality: float | None = None,
                   ok: bool = True):
        """Set (or add) one frame's offset. Does not change the crop - call ``auto_crop`` for that."""
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        f = self.frames
        row = {"tp_idx": int(tp_idx), "dx": float(dx), "dy": float(dy), "source": source,
               "quality": np.nan if quality is None else float(quality), "ok": bool(ok)}
        if (f.tp_idx == int(tp_idx)).any():
            for k, v in row.items():
                f.loc[f.tp_idx == int(tp_idx), k] = v
        else:
            self.frames = pd.concat([f, pd.DataFrame([row])], ignore_index=True)
        self._norm()

    def round_offsets(self):
        """Round all offsets to whole pixels (exact slicing, no interpolation)."""
        self.frames["dx"] = np.rint(self.frames["dx"].astype(float))
        self.frames["dy"] = np.rint(self.frames["dy"].astype(float))
        self._lookup = None

    def auto_crop(self, tp_indices=None) -> tuple:
        """Set the crop to the largest view that every (given) frame fully covers."""
        f = self.frames if tp_indices is None else self.frames[self.frames.tp_idx.isin(list(tp_indices))]
        self.crop = valid_crop(f.dx.to_numpy(), f.dy.to_numpy())
        return self.crop

    # ---- geometry
    @property
    def view_box(self) -> tuple[int, int, int, int]:
        return crop_box(self.shape, self.crop)

    @property
    def out_shape(self) -> tuple[int, int]:
        y0, y1, x0, x1 = self.view_box
        return y1 - y0, x1 - x0

    def covers_all(self) -> bool:
        """True if the crop contains only real pixels in every frame."""
        return all(c >= v for c, v in zip(self.crop, valid_crop(self.frames.dx.to_numpy(), self.frames.dy.to_numpy())))

    # ---- apply
    def apply(self, img: np.ndarray, tp_idx: int, fill=0) -> np.ndarray:
        """Stabilized view of a raw image (any channel) of time point ``tp_idx``."""
        dx, dy = self.offset(tp_idx)
        return extract(img, dx, dy, self.crop, fill)

    def apply_labels(self, labels: np.ndarray, tp_idx: int) -> np.ndarray:
        """Same for a label image: whole-pixel shift only (no interpolation), background 0."""
        dx, dy = self.offset(tp_idx)
        return extract(labels, round(dx), round(dy), self.crop, 0)

    def transform_points(self, x, y, tp_idx):
        """Raw pixel coordinates -> coordinates in the stabilized view. ``tp_idx`` may be a scalar or an array like ``x``;
        time points without stabilization give NaN."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        y0, _, x0, _ = self.view_box
        lut = self._lut()
        tps = np.broadcast_to(np.asarray(tp_idx), x.shape)
        dx = np.array([lut.get(int(t), (np.nan, np.nan))[0] for t in tps.ravel()]).reshape(x.shape)
        dy = np.array([lut.get(int(t), (np.nan, np.nan))[1] for t in tps.ravel()]).reshape(x.shape)
        return x + dx - x0, y + dy - y0

    def in_view(self, xs, ys) -> np.ndarray:
        """Which stabilized-view coordinates lie inside the view."""
        h, w = self.out_shape
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        return (xs >= -0.5) & (xs <= w - 0.5) & (ys >= -0.5) & (ys <= h - 0.5)

    def copy(self) -> "UnitStab":
        return UnitStab(self.vessel_key, self.well, int(self.position), tuple(self.shape), self.frames.copy(),
                        tuple(self.crop), self.method, self.channel)


# ----------------------------------------------------------------------------------- set
class StabilizationSet:
    """Stabilization of many wells/positions (what a result folder holds)."""

    def __init__(self, units: list[UnitStab] | None = None, meta: dict | None = None):
        self.units: dict[tuple, UnitStab] = {u.key: u for u in (units or [])}
        self.meta = meta or {}

    def __len__(self):
        return len(self.units)

    def __contains__(self, key):
        return tuple(key) in self.units

    def add(self, unit: UnitStab):
        self.units[unit.key] = unit

    def get(self, vessel_key: str, well: str, position: int) -> UnitStab | None:
        return self.units.get((vessel_key, well, int(position)))

    def keys(self):
        return sorted(self.units, key=lambda k: (k[0], k[1][0], int(k[1][1:]) if k[1][1:].isdigit() else 0, k[2]))

    # ---- table export / import
    def offsets_table(self) -> pd.DataFrame:
        parts = []
        for k in self.keys():
            u = self.units[k]
            d = u.frames.copy()
            d.insert(0, "position", u.position)
            d.insert(0, "well", u.well)
            d.insert(0, "vessel_key", u.vessel_key)
            parts.append(d)
        return pd.concat(parts, ignore_index=True)[OFFSET_COLUMNS] if parts else pd.DataFrame(columns=OFFSET_COLUMNS)

    def units_table(self) -> pd.DataFrame:
        rows = []
        for k in self.keys():
            u = self.units[k]
            h, w = u.out_shape
            rows.append({"vessel_key": u.vessel_key, "well": u.well, "position": u.position, "height": u.shape[0],
                         "width": u.shape[1], "crop_left": u.crop[0], "crop_right": u.crop[1], "crop_top": u.crop[2],
                         "crop_bottom": u.crop[3], "out_height": h, "out_width": w, "method": u.method,
                         "channel": u.channel})
        return pd.DataFrame(rows, columns=UNIT_COLUMNS)

    def save(self, out_root, name: str | None = None, fields: dict | None = None, sources: list | None = None) -> Path:
        """Write ``<out_root>/<name>/`` (``offsets.csv``, ``units.csv``, ``params.json``); never overwrites."""
        if not self.units:
            raise ValueError("nothing to save: no stabilized well/position")
        d = new_run_dir(out_root, name, "stab")
        self.offsets_table().to_csv(d / "offsets.csv", index=False)
        self.units_table().to_csv(d / "units.csv", index=False)
        vessels = sorted({k[0] for k in self.units})
        write_meta(d, KIND_STABILIZATION, {
            "vessel_key": vessels[0] if len(vessels) == 1 else None, "vessel_keys": vessels,
            "n_units": len(self.units), "n_frames": int(sum(len(u.frames) for u in self.units.values())),
            "convention": "aligned[y, x] = frame[y - dy, x - dx]; crop = margins (left, right, top, bottom) of the aligned frame",
            **(self.meta | (fields or {}))}, sources=sources)
        return d

    @classmethod
    def load(cls, run: RunInfo | str | Path) -> "StabilizationSet":
        run = run if isinstance(run, RunInfo) else open_run(run)
        if run.kind != KIND_STABILIZATION:
            raise ValueError(f"{run.name} is a '{run.kind}' run, not a stabilization run")
        off = pd.read_csv(run.file("offsets.csv"))
        units = pd.read_csv(run.file("units.csv"))
        out = cls(meta=dict(run.meta))
        for _, u in units.iterrows():
            f = off[(off.vessel_key == u.vessel_key) & (off.well == u.well) & (off.position == u.position)][FRAME_COLUMNS]
            us = UnitStab(u.vessel_key, u.well, int(u.position), (int(u.height), int(u.width)), f.reset_index(drop=True),
                          (int(u.crop_left), int(u.crop_right), int(u.crop_top), int(u.crop_bottom)),
                          str(u.method) if pd.notna(u.method) else "", str(u.channel) if pd.notna(u.channel) else "Ph")
            out.add(us._norm())
        return out

    # ---- apply to tables
    def transform_table(self, df: pd.DataFrame, vessel_key: str, x: str = "centroid_x_px", y: str = "centroid_y_px",
                        suffix: str = "_stab") -> pd.DataFrame:
        """Copy of an objects table (``well, position, tp_idx`` + coordinate columns) with the coordinates in the stabilized
        view (``<x>_stab``, ``<y>_stab``) and ``in_view`` (inside the stabilized view). NaN where a frame has no stabilization."""
        out = df.copy()
        out[x + suffix] = np.nan
        out[y + suffix] = np.nan
        out["in_view"] = False
        for (well, pos), idx in out.groupby(["well", "position"]).groups.items():
            u = self.get(vessel_key, well, pos)
            if u is None:
                continue
            sub = out.loc[idx]
            xs, ys = u.transform_points(sub[x].to_numpy(), sub[y].to_numpy(), sub["tp_idx"].to_numpy())
            out.loc[idx, x + suffix] = xs
            out.loc[idx, y + suffix] = ys
            out.loc[idx, "in_view"] = u.in_view(xs, ys) & np.isfinite(xs)
        return out
