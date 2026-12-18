"""Segmentation pipeline (pure functions, no UI, no file I/O).

Steps::

    raw image
      -> (optional) flatten uneven background      bg_size
      -> gaussian smoothing                         smooth_sigma
      -> polarity: above / below / deviation        polarity
      -> threshold (manual or Otsu/Li/Triangle)     thr_mode, thr
      -> mask clean-up (fill holes, open, close)    fill_holes, open_px, close_px
      -> split touching objects (watershed)         split, seed_sigma, split_h, min_dist
      -> size filter / border filter                min_area, max_area, exclude_border

Why the splitting differs from a plain distance-transform watershed
-------------------------------------------------------------------
Distance-transform seeds only see the *shape* of the binary mask, and on a pixel grid two
touching round cells often yield a flat "plateau" with no clear second peak. Here the
seeds come from a smooth landscape that can be the image *intensity* (bright cell cores -
ideal for fluorescent nuclei), the distance map, or both, and a seed is only kept if the
dip between it and its neighbour is deeper than ``split_h`` percent (h-maxima on the log
of the landscape). That is a continuous knob (0 = split at every local maximum) instead
of an integer pixel distance with a floor of 1 px. ``seed_sigma`` (smoothing of the
landscape, in px, float) is the second continuous knob; ``min_dist`` can be 0 (no spacing
constraint at all).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation

POLARITIES = ("above", "below", "deviation")
THR_MODES = ("manual", "otsu", "li", "triangle")
SPLIT_MODES = ("none", "intensity", "distance", "combined")

_EPS = 1e-6


@dataclass(frozen=True)
class SegParams:
    # --- pre-processing
    bg_size: int = 0            # px scale of background flattening; 0 = off
    smooth_sigma: float = 1.0   # px, gaussian smoothing before thresholding
    polarity: str = "above"     # above | below | deviation (|img - background|, for phase)
    # --- threshold (in processed-image units)
    thr_mode: str = "manual"    # manual | otsu | li | triangle
    thr: float = 100.0
    # --- mask clean-up
    fill_holes: bool = True
    open_px: int = 0            # radius of morphological opening (remove specks)
    close_px: int = 0           # radius of morphological closing (join broken outlines)
    # --- splitting of touching objects
    split: str = "intensity"    # none | intensity | distance | combined
    seed_sigma: float = 1.5     # px, extra smoothing of the seed landscape
    split_h: float = 5.0        # %, min dip between two peaks for them to count as two cells
    min_dist: int = 0           # px, min spacing between seeds (0 = no constraint)
    # --- object filters
    min_area: int = 20          # px
    max_area: int = 5000        # px
    exclude_border: bool = False

    def replace(self, **kw) -> "SegParams":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SegParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def validate(self) -> "SegParams":
        if self.polarity not in POLARITIES:
            raise ValueError(f"polarity must be one of {POLARITIES}")
        if self.thr_mode not in THR_MODES:
            raise ValueError(f"thr_mode must be one of {THR_MODES}")
        if self.split not in SPLIT_MODES:
            raise ValueError(f"split must be one of {SPLIT_MODES}")
        return self


def default_params(channel: str) -> SegParams:
    """Sensible starting points; you will still want to tune per channel."""
    from incucyte.core.archive import PHASE_CHANNELS
    if channel in PHASE_CHANNELS:
        return SegParams(bg_size=0, smooth_sigma=1.5, polarity="deviation", thr_mode="manual", thr=10.0,
                         fill_holes=True, open_px=0, close_px=2, split="distance", seed_sigma=1.0,
                         split_h=5.0, min_dist=0, min_area=40, max_area=8000)
    if channel == "Seed":
        return SegParams(bg_size=64, smooth_sigma=1.0, polarity="above", thr_mode="li", split="intensity")
    return SegParams(bg_size=0, smooth_sigma=1.0, polarity="above", thr_mode="li", split="intensity",
                     seed_sigma=1.5, split_h=5.0, min_dist=0, min_area=15, max_area=3000)


@dataclass
class SegResult:
    labels: np.ndarray          # int32, 0 = background, 1..N objects
    processed: np.ndarray       # float32 image that was thresholded (after bg/smooth/polarity)
    threshold: float            # threshold actually used (differs from params.thr in auto modes)
    background: float           # reference level (median of image or mean of flattened bg)
    n_objects: int = 0
    mask: np.ndarray = field(default=None, repr=False)


# --------------------------------------------------------------------- pre-processing
def estimate_background(img: np.ndarray, size: int) -> np.ndarray:
    """Smooth large-scale background (uneven illumination) as a full-size float32 map.

    Block-median on a coarse grid (robust to sparse bright cells), gaussian-smoothed,
    then bilinearly resized back. ``size`` is roughly the feature scale in px that is
    still regarded as background (should be several cell diameters).
    """
    h, w = img.shape
    b = max(4, int(size) // 4)
    hb, wb = -(-h // b), -(-w // b)
    pad = np.pad(img, ((0, hb * b - h), (0, wb * b - w)), mode="edge")
    small = np.median(pad.reshape(hb, b, wb, b), axis=(1, 3))
    small = ndi.gaussian_filter(small, sigma=1.0, mode="nearest")
    zoom = (h / hb, w / wb)
    bg = ndi.zoom(small, zoom, order=1, mode="nearest", grid_mode=True)[:h, :w]
    if bg.shape != (h, w):  # rounding safety
        out = np.empty((h, w), np.float32)
        hh, ww = min(h, bg.shape[0]), min(w, bg.shape[1])
        out[:] = bg[-1, -1]
        out[:hh, :ww] = bg[:hh, :ww]
        bg = out
    return bg.astype(np.float32)


def preprocess(img: np.ndarray, p: SegParams) -> tuple[np.ndarray, float]:
    """Return (processed image to threshold, reference background level)."""
    f = img.astype(np.float32)
    if p.smooth_sigma > 0:
        f = ndi.gaussian_filter(f, p.smooth_sigma)
    if p.bg_size and p.bg_size > 0:
        bg = estimate_background(f, p.bg_size)
        ref_level = float(np.mean(bg))
        if p.polarity == "above":
            proc = f - bg
        elif p.polarity == "below":
            proc = bg - f
        else:
            proc = np.abs(f - bg)
    else:
        ref_level = float(np.median(f))
        if p.polarity == "above":
            proc = f
        elif p.polarity == "below":
            proc = ref_level - f
        else:
            proc = np.abs(f - ref_level)
    return proc.astype(np.float32, copy=False), ref_level


def resolve_threshold(proc: np.ndarray, p: SegParams) -> float:
    if p.thr_mode == "manual":
        return float(p.thr)
    sample = proc if proc.size < 400_000 else proc[::2, ::2]
    fn = {"otsu": filters.threshold_otsu, "li": filters.threshold_li,
          "triangle": filters.threshold_triangle}[p.thr_mode]
    try:
        return float(fn(sample))
    except Exception:  # flat image etc.
        return float(sample.max())


# ------------------------------------------------------------------------- splitting
def _seed_landscape(mask: np.ndarray, proc: np.ndarray, p: SegParams) -> np.ndarray:
    """Float landscape (high = cell centre) in which seeds are found."""
    if p.split == "distance":
        land = ndi.distance_transform_edt(mask).astype(np.float32)
    elif p.split == "intensity":
        land = proc.copy()
    else:  # combined: normalised intensity x normalised distance
        d = ndi.distance_transform_edt(mask).astype(np.float32)
        inten = proc.copy()
        ref = np.percentile(inten[mask], 99.5) if mask.any() else 1.0
        land = (inten / max(ref, _EPS)) * (d / max(float(d.max()), _EPS))
    if p.seed_sigma > 0:
        land = ndi.gaussian_filter(land, p.seed_sigma)
    return land


def _seeds(mask: np.ndarray, cc: np.ndarray, n_cc: int, land: np.ndarray, p: SegParams) -> np.ndarray:
    """Marker image (int32) with one connected seed per cell.

    1. plain local maxima of the landscape (cheap, vectorised);
    2. components with a single maximum are done; only components with >= 2 maxima go
       through the dip criterion (h-maxima on log landscape, run on the component's
       bounding box) - this keeps the preview fast on full frames;
    3. optional minimum spacing between the surviving seeds.
    """
    vals = np.where(mask, land, 0.0).astype(np.float32)
    peaks = (vals == ndi.maximum_filter(vals, size=3)) & mask

    if p.split_h > 0 and n_cc > 0:
        pk_lab, n_pk = ndi.label(peaks, structure=np.ones((3, 3), bool))
        if n_pk:
            comp_of_peak = np.asarray(ndi.maximum(cc, pk_lab, index=np.arange(1, n_pk + 1)), dtype=np.int64)
            n_peaks = np.bincount(comp_of_peak, minlength=n_cc + 1)
            multi = np.flatnonzero(n_peaks > 1)
            if multi.size:
                pos = vals[mask]
                floor = max(float(pos.min()), _EPS)
                h = -np.log(max(1.0 - min(p.split_h, 95.0) / 100.0, 1e-3))
                keep_single = ~np.isin(cc, multi)
                peaks &= keep_single
                objs = ndi.find_objects(cc)
                for idx in multi:
                    sl = objs[idx - 1]
                    if sl is None:
                        continue
                    sl = (slice(max(sl[0].start - 1, 0), sl[0].stop + 1), slice(max(sl[1].start - 1, 0), sl[1].stop + 1))
                    inside = cc[sl] == idx
                    logv = np.where(inside, np.log(np.maximum(vals[sl], floor)), np.log(floor)).astype(np.float32)
                    # break exact ties (e.g. perfectly symmetric peaks): h-maxima keeps *all* equal
                    # global maxima, so without this two identical cells could never be merged
                    logv += np.linspace(0.0, 1e-3, logv.size, dtype=np.float32).reshape(logv.shape)
                    hm = morphology.h_maxima(logv, h) > 0
                    peaks[sl] |= hm & inside

    if p.min_dist > 0:
        size = 2 * int(p.min_dist) + 1
        peaks &= vals >= ndi.maximum_filter(np.where(peaks, vals, 0.0), size=size)
    markers, _ = ndi.label(peaks, structure=np.ones((3, 3), bool))
    return markers.astype(np.int32)


def split_objects(mask: np.ndarray, proc: np.ndarray, p: SegParams) -> np.ndarray:
    """Label the mask; split touching cells with a seeded watershed (see module doc)."""
    cc, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    if p.split == "none" or n == 0:
        return cc.astype(np.int32)
    land = _seed_landscape(mask, proc, p)
    markers = _seeds(mask, cc, n, land, p)
    # components without any seed (flat plateaus etc.) keep their connected-component label
    seeded = np.zeros(n + 1, bool)
    seeded[np.unique(cc[markers > 0])] = True
    orphan = ~seeded[cc] & mask
    if orphan.any():
        extra, _ = ndi.label(orphan, structure=np.ones((3, 3), bool))
        markers = np.where(extra > 0, extra + markers.max(), markers)
    return segmentation.watershed(-land, markers, mask=mask).astype(np.int32)


# --------------------------------------------------------------------------- main API
def segment(img: np.ndarray, p: SegParams) -> SegResult:
    """Run the whole pipeline on one 2-D image and return a ``SegResult``."""
    p.validate()
    proc, ref = preprocess(img, p)
    thr = resolve_threshold(proc, p)
    mask = proc > thr
    if p.close_px > 0:
        mask = morphology.closing(mask, morphology.disk(p.close_px))
    if p.fill_holes:
        mask = ndi.binary_fill_holes(mask)
    if p.open_px > 0:
        mask = morphology.opening(mask, morphology.disk(p.open_px))

    labels = split_objects(mask, proc, p) if mask.any() else np.zeros(mask.shape, np.int32)

    if labels.max() > 0:
        areas = np.bincount(labels.ravel())
        keep = (areas >= p.min_area) & (areas <= p.max_area)
        keep[0] = False
        if p.exclude_border:
            edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
            keep[edge] = False
        labels = np.where(keep[labels], labels, 0)
        labels, _, _ = segmentation.relabel_sequential(labels)
        labels = labels.astype(np.int32)
    return SegResult(labels=labels, processed=proc, threshold=thr, background=ref,
                     n_objects=int(labels.max()), mask=mask)


_PROPS = ["label", "area", "centroid", "equivalent_diameter_area", "axis_major_length",
          "axis_minor_length", "eccentricity", "solidity", "perimeter",
          "intensity_mean", "intensity_max", "intensity_min"]


def measure_objects(labels: np.ndarray, raw: np.ndarray, pixel_size_um: float | None = None):
    """Per-object table (pandas DataFrame) measured on the *raw* image."""
    import pandas as pd
    if labels.max() == 0:
        cols = ["object_id", "area_px", "centroid_x_px", "centroid_y_px", "equiv_diameter_px",
                "major_axis_px", "minor_axis_px", "eccentricity", "solidity", "perimeter_px",
                "mean_intensity", "max_intensity", "min_intensity", "integrated_intensity"]
        if pixel_size_um:
            cols += ["area_um2", "equiv_diameter_um"]
        return pd.DataFrame(columns=cols)
    t = measure.regionprops_table(labels, intensity_image=raw, properties=_PROPS)
    df = pd.DataFrame({
        "object_id": t["label"],
        "area_px": t["area"].astype(int),
        "centroid_x_px": t["centroid-1"],
        "centroid_y_px": t["centroid-0"],
        "equiv_diameter_px": t["equivalent_diameter_area"],
        "major_axis_px": t["axis_major_length"],
        "minor_axis_px": t["axis_minor_length"],
        "eccentricity": t["eccentricity"],
        "solidity": t["solidity"],
        "perimeter_px": t["perimeter"],
        "mean_intensity": t["intensity_mean"],
        "max_intensity": t["intensity_max"],
        "min_intensity": t["intensity_min"],
    })
    df["integrated_intensity"] = df["mean_intensity"] * df["area_px"]
    if pixel_size_um:
        df["area_um2"] = df["area_px"] * pixel_size_um ** 2
        df["equiv_diameter_um"] = df["equiv_diameter_px"] * pixel_size_um
    return df
