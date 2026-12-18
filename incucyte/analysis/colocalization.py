"""Colocalization of objects between two segmentation results (different channels, or different runs).

Works on **label images**, not on the archive: it asks ``segmentation.masks.LabelSource`` for the masks of two
finished segmentation runs (saved masks, or re-created from the run's settings), so each channel keeps the
threshold/splitting that was tuned for it in notebook 01.

For every image, every pair (A object, B object) that shares at least one pixel is listed with its overlap.
A pair *passes* when ``overlap_px >= min_px`` and ``metric >= min_frac``, where ``metric`` is the overlap as a
fraction of A (``frac_a``), of B (``frac_b``), of the smaller (``frac_min``) or larger (``frac_max``) of the two
objects, or the intersection-over-union (``iou``). An object is *colocalized* when it is in >= 1 passing pair.

Output (``Analysis/colocalization/<name>/``)::

    summary_per_image.csv   one row per image and pair of channels (plot-able with notebook 02;
                            ``channel`` = "A~B", e.g. "C2~C3"): n_A, n_B, n_coloc_A, n_coloc_B, n_pairs, ...
    pairs.csv               every overlapping (A object, B object) pair with overlap/fractions and ``coloc`` flag
    objects_coloc.csv       every object of A and of B with ``coloc``, ``n_partners``, best partner
                            (join to objects_all.csv of the segmentation run on well/position/tp_idx/channel/object_id)
    params.json             header + jobs + criteria + selection
"""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from incucyte.core.archive import path_lookup, well_sort_key
from incucyte.core.results import RunInfo, new_run_dir, open_run, write_meta
from incucyte.segmentation.masks import LabelSource

METRICS = ("frac_a", "frac_b", "frac_min", "frac_max", "iou")
ID_COLS = ["archive", "vessel", "well", "position", "tp_idx", "timestamp", "elapsed_h"]
ANNOTATION_COLS = ["cell_type", "seeding_density", "seeding_density_units", "compound", "compound_conc",
                   "compound_conc_units", "growth_condition"]


@dataclass(frozen=True)
class ChannelRef:
    run: str          # path of the segmentation run folder
    channel: str      # channel code in that run, e.g. "C2"

    @property
    def run_name(self) -> str:
        return Path(self.run).name


@dataclass(frozen=True)
class ColocParams:
    min_px: int = 5            # minimum overlapping pixels for a pair
    metric: str = "frac_min"   # overlap measure (see module doc)
    min_frac: float = 0.3      # minimum value of that measure

    def validate(self):
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        return self


@dataclass(frozen=True)
class ColocJob:
    a: ChannelRef
    b: ChannelRef
    params: ColocParams = ColocParams()

    @property
    def label(self) -> str:
        if self.a.channel != self.b.channel:
            return f"{self.a.channel}~{self.b.channel}"
        return f"{self.a.channel}[{self.a.run_name}]~{self.b.channel}[{self.b.run_name}]"


@dataclass
class ColocSelection:
    wells: list[str] | None = None            # None = every well present in both
    positions: list[int] | None = None
    tp_start: int = 0
    tp_stop: int | None = None
    tp_step: int = 1


# ------------------------------------------------------------------------------- core maths
def label_areas(labels: np.ndarray) -> np.ndarray:
    return np.bincount(labels.ravel())


def overlap_table(la: np.ndarray, lb: np.ndarray) -> pd.DataFrame:
    """All (a_id, b_id) pairs that share pixels, with ``overlap_px``, areas and the fraction measures."""
    cols = ["a_id", "b_id", "overlap_px", "area_a", "area_b", "frac_a", "frac_b", "frac_min", "frac_max", "iou"]
    if la.shape != lb.shape:
        raise ValueError(f"mask shapes differ: {la.shape} vs {lb.shape} (channels must come from the same archive)")
    m = (la > 0) & (lb > 0)
    if not m.any():
        return pd.DataFrame(columns=cols)
    a = la[m].astype(np.int64)
    b = lb[m].astype(np.int64)
    nb = int(lb.max()) + 1
    codes, ov = np.unique(a * nb + b, return_counts=True)
    a_id, b_id = codes // nb, codes % nb
    aa, ab = label_areas(la), label_areas(lb)
    area_a, area_b = aa[a_id].astype(float), ab[b_id].astype(float)
    ovf = ov.astype(float)
    return pd.DataFrame({
        "a_id": a_id, "b_id": b_id, "overlap_px": ov, "area_a": area_a.astype(int), "area_b": area_b.astype(int),
        "frac_a": ovf / area_a, "frac_b": ovf / area_b,
        "frac_min": ovf / np.minimum(area_a, area_b), "frac_max": ovf / np.maximum(area_a, area_b),
        "iou": ovf / (area_a + area_b - ovf)})


def _per_object(labels: np.ndarray, pairs: pd.DataFrame, side: str) -> pd.DataFrame:
    other = "b" if side == "a" else "a"
    areas = label_areas(labels)
    ids = np.flatnonzero(areas)
    ids = ids[ids > 0]
    out = pd.DataFrame({"object_id": ids, "area_px": areas[ids]})
    ok = pairs[pairs["coloc"]]
    if len(ok):
        g = ok.groupby(f"{side}_id")
        stats = pd.DataFrame({"n_partners": g.size()})
        best = ok.sort_values("overlap_px", ascending=False).drop_duplicates(f"{side}_id").set_index(f"{side}_id")
        stats["best_partner_id"] = best[f"{other}_id"]
        stats["best_overlap_px"] = best["overlap_px"]
        stats["best_iou"] = best["iou"]
        out = out.merge(stats, left_on="object_id", right_index=True, how="left")
    else:
        out["n_partners"] = np.nan
        out["best_partner_id"] = np.nan
        out["best_overlap_px"] = np.nan
        out["best_iou"] = np.nan
    out["n_partners"] = out["n_partners"].fillna(0).astype(int)
    out["coloc"] = out["n_partners"] > 0
    return out


def compare_labels(la: np.ndarray, lb: np.ndarray, p: ColocParams):
    """Compare two label images -> ``(pairs, objects_a, objects_b, summary_dict)`` (see module doc)."""
    p.validate()
    pairs = overlap_table(la, lb)
    pairs["coloc"] = (pairs["overlap_px"] >= p.min_px) & (pairs[p.metric] >= p.min_frac) if len(pairs) else pd.Series(dtype=bool)
    oa, ob = _per_object(la, pairs, "a"), _per_object(lb, pairs, "b")
    ok = pairs[pairs["coloc"]] if len(pairs) else pairs
    n_a, n_b = len(oa), len(ob)
    both = int(((la > 0) & (lb > 0)).sum())
    union = int(((la > 0) | (lb > 0)).sum())
    s = {
        "n_A": n_a, "n_B": n_b,
        "n_coloc_A": int(oa["coloc"].sum()), "n_coloc_B": int(ob["coloc"].sum()), "n_pairs": len(ok),
        "n_A_only": n_a - int(oa["coloc"].sum()), "n_B_only": n_b - int(ob["coloc"].sum()),
        "frac_A_coloc": float(oa["coloc"].mean()) if n_a else np.nan,
        "frac_B_coloc": float(ob["coloc"].mean()) if n_b else np.nan,
        "area_A_px": int((la > 0).sum()), "area_B_px": int((lb > 0).sum()),
        "overlap_px": both, "overlap_area_fraction": both / la.size,
        "mask_jaccard": both / union if union else np.nan,
    }
    return pairs, oa, ob, s


# ------------------------------------------------------------------------------ batch run
def common_images(runs: dict[str, RunInfo], jobs: list[ColocJob], sel: ColocSelection) -> pd.DataFrame:
    """Images (well/position/tp) present in the summaries of both runs of every job, within the selection.
    Returns the id + plate-map columns of the first job's A channel."""
    keep = None
    first = None
    for j in jobs:
        for ref in (j.a, j.b):
            sm = runs[ref.run].summary()
            sm = sm[sm["channel"] == ref.channel]
            k = set(zip(sm["well"], sm["position"], sm["tp_idx"]))
            keep = k if keep is None else keep & k
            if first is None:
                first = sm
    cols = [c for c in ID_COLS + ANNOTATION_COLS if c in first.columns]
    df = first[cols].drop_duplicates(["well", "position", "tp_idx"])
    df = df[[(w, p, t) in keep for w, p, t in zip(df["well"], df["position"], df["tp_idx"])]]
    if sel.wells is not None:
        df = df[df["well"].isin(sel.wells)]
    if sel.positions is not None:
        df = df[df["position"].isin(sel.positions)]
    hi = sel.tp_stop if sel.tp_stop is not None else int(df["tp_idx"].max()) if len(df) else 0
    df = df[(df["tp_idx"] >= sel.tp_start) & (df["tp_idx"] <= hi) & ((df["tp_idx"] - sel.tp_start) % max(1, sel.tp_step) == 0)]
    return df.sort_values(["well", "position", "tp_idx"], key=lambda s: s.map(well_sort_key) if s.name == "well" else s
                          ).reset_index(drop=True)


def _stamp(df: pd.DataFrame, ids: dict, job_label: str, extra: dict | None = None) -> pd.DataFrame:
    for i, (k, v) in enumerate({**ids, "channel": job_label, **(extra or {})}.items()):
        df.insert(i, k, v)
    return df


def _process_chunk(task_id: int, images: list[dict], jobs: list[dict], run_paths: dict, luts: dict, out_dir: str):
    """Worker: compare masks for a chunk of images (all jobs) and write part files."""
    runs = {p: open_run(p) for p in run_paths}
    sources = {p: LabelSource(runs[p], lut=luts[p]) for p in runs}
    parts = {"summary": [], "pairs": [], "objects": []}
    errors = []
    for img in images:
        ids = {k: img[k] for k in img}
        idc = {k: ids[k] for k in ID_COLS if k in ids}
        for jd in jobs:
            a, b, prm = ChannelRef(**jd["a"]), ChannelRef(**jd["b"]), ColocParams(**jd["params"])
            label = ColocJob(a, b, prm).label
            try:
                la = sources[a.run].get(a.channel, img["well"], img["position"], img["tp_idx"])
                lb = sources[b.run].get(b.channel, img["well"], img["position"], img["tp_idx"])
                if la is None or lb is None:
                    raise FileNotFoundError("image not found in archive")
                pairs, oa, ob, s = compare_labels(la, lb, prm)
                parts["summary"].append({**{k: v for k, v in ids.items()}, "channel": label, **s})
                if len(pairs):
                    parts["pairs"].append(_stamp(pairs.copy(), idc, label))
                parts["objects"].append(_stamp(oa.assign(role="A", channel_src=a.channel), idc, label))
                parts["objects"].append(_stamp(ob.assign(role="B", channel_src=b.channel), idc, label))
            except Exception as e:
                errors.append({**idc, "channel": label, "error": repr(e)})
    paths = {}
    for name, frames in parts.items():
        if frames:
            f = Path(out_dir) / "_parts" / f"{name}_{task_id:06d}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            (pd.DataFrame(frames) if name == "summary" else pd.concat(frames, ignore_index=True)).to_csv(f, index=False)
            paths[name] = str(f)
    return task_id, paths, errors


@dataclass
class ColocResult:
    run_dir: Path
    n_images: int
    n_errors: int
    seconds: float


def run_colocalization(index: pd.DataFrame, jobs: list[ColocJob], sel: ColocSelection, out_root, name: str | None = None,
                       n_jobs: int = 8, chunk_images: int = 6,
                       progress: Callable[[int, int], None] | None = None) -> ColocResult:
    """Compare masks of the jobs' channel pairs on all common images of the selection (parallel) and write the run folder."""
    t0 = time.perf_counter()
    if not jobs:
        raise ValueError("no channel pairs given")
    for j in jobs:
        j.params.validate()
    run_paths = sorted({r.run for j in jobs for r in (j.a, j.b)})
    runs = {p: open_run(p) for p in run_paths}
    vessels = {runs[p].vessel_key for p in run_paths}
    if len(vessels) > 1:
        raise ValueError(f"runs come from different vessels/archives: {sorted(map(str, vessels))}")
    images = common_images(runs, jobs, sel)
    if images.empty:
        raise ValueError("no image is present in both runs for this selection")
    run_dir = new_run_dir(out_root, name, "coloc")
    full_lut = path_lookup(index)
    vessel = next(iter(vessels))

    tasks = []
    recs = images.to_dict("records")
    for r in recs:
        r["timestamp"] = pd.Timestamp(r["timestamp"]).isoformat() if "timestamp" in r else None
    for i in range(0, len(recs), max(1, chunk_images)):
        chunk = recs[i:i + chunk_images]
        luts = {p: {(vessel, ch, r["well"], int(r["position"]), int(r["tp_idx"])): full_lut.get((vessel, ch, r["well"], int(r["position"]), int(r["tp_idx"])))
                    for r in chunk for ch in {ref.channel for j in jobs for ref in (j.a, j.b) if ref.run == p}}
                for p in run_paths}
        tasks.append((len(tasks), chunk, luts))
    jd = [{"a": asdict(j.a), "b": asdict(j.b), "params": asdict(j.params)} for j in jobs]
    n_jobs = max(1, min(int(n_jobs), os.cpu_count() or 1))
    results, done, total = [], 0, len(recs)
    if n_jobs == 1:
        for tid, chunk, luts in tasks:
            results.append(_process_chunk(tid, chunk, jd, run_paths, luts, str(run_dir)))
            done += len(chunk)
            if progress:
                progress(done, total)
    else:
        from joblib import Parallel, delayed
        gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_process_chunk)(tid, chunk, jd, run_paths, luts, str(run_dir)) for tid, chunk, luts in tasks)
        for out in gen:
            results.append(out)
            done += len(tasks[out[0]][1])
            if progress:
                progress(done, total)
    results.sort(key=lambda r: r[0])
    for name_, fname in (("summary", "summary_per_image.csv"), ("pairs", "pairs.csv"), ("objects", "objects_coloc.csv")):
        files = [r[1][name_] for r in results if name_ in r[1]]
        first = True
        for f in files:
            pd.read_csv(f).to_csv(run_dir / fname, mode="w" if first else "a", header=first, index=False)
            first = False
        if not files:
            pd.DataFrame().to_csv(run_dir / fname, index=False)
    errors = [e for r in results for e in r[2]]
    if errors:
        pd.DataFrame(errors).to_csv(run_dir / "errors.csv", index=False)
    shutil.rmtree(run_dir / "_parts", ignore_errors=True)
    seconds = time.perf_counter() - t0
    write_meta(run_dir, "colocalization", {
        "vessel_key": vessel,
        "jobs": [{"label": j.label, "A": asdict(j.a), "B": asdict(j.b), "criteria": asdict(j.params)} for j in jobs],
        "selection": asdict(sel), "n_images": len(recs), "n_errors": len(errors), "n_jobs": n_jobs,
        "seconds": round(seconds, 1)},
        sources=[{"run": runs[p].name, "kind": "segmentation",
                  "channel": ",".join(sorted({ref.channel for j in jobs for ref in (j.a, j.b) if ref.run == p}))}
                 for p in run_paths])
    return ColocResult(run_dir, len(recs), len(errors), seconds)


# ---------------------------------------------------------------------------------- preview
def draw_coloc_preview(raw_a, raw_b, la, lb, pairs, params: ColocParams, *, name_a="A", name_b="B", title="",
                       zoom: int = 1, cy=None, cx=None, figsize=(16, 5.4)):
    """[A masks | B masks | red/green composite with colocalized objects outlined] (matplotlib Figure)."""
    import matplotlib.pyplot as plt
    from skimage import segmentation

    H, W = la.shape
    cy = H // 2 if cy is None else cy
    cx = W // 2 if cx is None else cx
    hh, hw = max(8, H // zoom), max(8, W // zoom)
    y0 = int(np.clip(cy - hh // 2, 0, H - hh)); x0 = int(np.clip(cx - hw // 2, 0, W - hw))
    sl = (slice(y0, y0 + hh), slice(x0, x0 + hw))

    def norm(img):
        sub = img[::2, ::2]
        lo, hi = np.percentile(sub, [0.5, 99.8])
        return np.clip((img[sl].astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)

    na, nb = norm(raw_a), norm(raw_b)
    a, b = la[sl], lb[sl]
    ok = pairs[pairs["coloc"]] if len(pairs) else pairs
    ca = np.isin(a, ok["a_id"].to_numpy()) & (a > 0) if len(ok) else np.zeros_like(a, bool)
    cb = np.isin(b, ok["b_id"].to_numpy()) & (b > 0) if len(ok) else np.zeros_like(b, bool)
    thick = int(np.ceil(max(a.shape) / 700))

    def outline(mask_labels, select):
        from scipy import ndimage as ndi
        bd = segmentation.find_boundaries(np.where(select, mask_labels, 0), mode="inner")
        return ndi.binary_dilation(bd, iterations=thick - 1) if thick > 1 else bd

    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for k, (raw_n, lab, col, nm) in enumerate([(na, a, (1.0, 0.3, 0.2), name_a), (nb, b, (0.2, 0.9, 0.4), name_b)]):
        img = np.dstack([raw_n] * 3)
        bd = segmentation.find_boundaries(lab, mode="inner")
        img[bd] = col
        ax[k].imshow(img, interpolation="nearest")
        ax[k].set_title(f"{nm}: {int(lab.max())} objects (this view)", fontsize=10)
    comp = np.dstack([na, nb, np.zeros_like(na)])
    comp[outline(a, ca)] = (1, 1, 1)
    comp[outline(b, cb)] = (0.5, 0.9, 1)
    ax[2].imshow(comp, interpolation="nearest")
    ax[2].set_title(f"{name_a} (red) + {name_b} (green); colocalized outlined  |  {params.metric} >= {params.min_frac:g}, "
                    f">= {params.min_px} px", fontsize=9)
    for x in ax:
        x.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
