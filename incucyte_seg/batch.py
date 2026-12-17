"""Batch segmentation + export for a selection of channels / wells / positions / time points.

Parallelism: the work is split into small chunks (a run of consecutive time points of one
well/position/channel). Chunks are distributed over ``n_jobs`` worker processes (joblib/loky).
Each worker reads its images, segments them, and writes a *part file* to disk, returning only
a few summary numbers - so memory stays flat even for huge datasets. When all chunks are
done the parts are merged into the final CSVs.

Output layout (inside ``Exports/<run_name>/``)::

    objects_all.csv                      every object of every image (tidy, one row per object)
    summary_per_image.csv                counts / area fraction per image (one row per image)
    objects/<channel>/<well>_pos<pos>/objects.csv
    masks/<channel>/<well>_pos<pos>/tp0000.tif   (only if save_masks=True)
    params.json                          exact settings + selection + versions (reproducibility)
    errors.csv                           only if some images failed
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import tifffile

from . import __version__
from .archive import channel_label, read_image
from .segmentation import SegParams, default_params, measure_objects, segment

META_COLS = ["archive", "vessel", "channel", "channel_label", "well", "position", "tp_idx",
             "timestamp", "elapsed_h"]


@dataclass
class ExportSelection:
    vessel_key: str
    channels: list[str]
    wells: list[str]
    positions: list[int] | None = None       # None = all positions
    tp_start: int = 0                        # inclusive, scan-time index
    tp_stop: int | None = None               # inclusive; None = last
    tp_step: int = 1


@dataclass
class ExportResult:
    run_dir: Path
    n_images: int
    n_objects: int
    n_errors: int
    seconds: float
    files: dict = field(default_factory=dict)


def select_images(index: pd.DataFrame, sel: ExportSelection) -> pd.DataFrame:
    d = index[(index.vessel_key == sel.vessel_key) & index.channel.isin(sel.channels) & index.well.isin(sel.wells)]
    if sel.positions is not None:
        d = d[d.position.isin(sel.positions)]
    stop = sel.tp_stop if sel.tp_stop is not None else int(index.loc[index.vessel_key == sel.vessel_key, "tp_idx"].max())
    d = d[(d.tp_idx >= sel.tp_start) & (d.tp_idx <= stop) & ((d.tp_idx - sel.tp_start) % max(1, sel.tp_step) == 0)]
    return d.sort_values(["channel", "well", "position", "tp_idx"]).reset_index(drop=True)


def _unit_name(well, position) -> str:
    return f"{well}_pos{position}"


def _process_chunk(task_id: int, rows: list[dict], params: dict, annot_cols: list[str], annot: dict,
                   run_dir: str, save_masks: bool, pixel_size_um: float | None):
    """Worker: segment a chunk of images, write a part CSV, return summaries + errors."""
    p = SegParams.from_dict(params)
    frames, summaries, errors = [], [], []
    for r in rows:
        t0 = time.perf_counter()
        try:
            raw = read_image(r["path"])
            res = segment(raw, p)
            objs = measure_objects(res.labels, raw, pixel_size_um)
            meta = {k: r[k] for k in META_COLS}
            for k, v in meta.items():
                objs.insert(list(meta).index(k), k, v)
            for c in annot_cols:
                objs[c] = annot.get(r["well"], {}).get(c, np.nan)
            frames.append(objs)
            areas = objs["area_px"].to_numpy() if len(objs) else np.array([])
            summaries.append({
                **meta,
                "n_objects": int(res.n_objects),
                "total_area_px": int(areas.sum()) if areas.size else 0,
                "area_fraction": float(areas.sum()) / raw.size if areas.size else 0.0,
                "mean_area_px": float(areas.mean()) if areas.size else np.nan,
                "median_area_px": float(np.median(areas)) if areas.size else np.nan,
                "mean_object_intensity": float(objs["mean_intensity"].mean()) if len(objs) else np.nan,
                "threshold_used": res.threshold,
                "background_level": res.background,
                "image_mean": float(raw.mean()),
                "seconds": round(time.perf_counter() - t0, 3),
            })
            if save_masks:
                md = Path(run_dir) / "masks" / r["channel"] / _unit_name(r["well"], r["position"])
                md.mkdir(parents=True, exist_ok=True)
                lab = res.labels.astype(np.uint16 if res.n_objects < 65535 else np.uint32)
                tifffile.imwrite(md / f"tp{r['tp_idx']:04d}.tif", lab, compression="zlib")
        except Exception as e:  # keep going; report at the end
            errors.append({**{k: r[k] for k in META_COLS}, "path": r["path"], "error": repr(e)})
    part = None
    if frames:
        part = Path(run_dir) / "_parts" / f"{task_id:06d}.csv"
        part.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(part, index=False)
    return task_id, str(part) if part else None, summaries, errors


def _build_tasks(imgs: pd.DataFrame, chunk_frames: int):
    tasks = []
    for (ch, well, pos), g in imgs.groupby(["channel", "well", "position"], sort=True):
        recs = g.to_dict("records")
        for r in recs:
            r["timestamp"] = pd.Timestamp(r["timestamp"]).isoformat()
        for i in range(0, len(recs), chunk_frames):
            tasks.append(((ch, well, int(pos)), recs[i:i + chunk_frames]))
    return tasks


def run_export(index: pd.DataFrame, sel: ExportSelection, params_by_channel: dict[str, SegParams],
               out_root: str | Path, run_name: str | None = None, n_jobs: int = 8,
               save_masks: bool = False, pixel_size_um: float | None = None,
               plate_map: pd.DataFrame | None = None, chunk_frames: int = 12,
               progress: Callable[[int, int], None] | None = None) -> ExportResult:
    """Segment the selected images in parallel and write the export folder. See module doc."""
    t_start = time.perf_counter()
    imgs = select_images(index, sel)
    if imgs.empty:
        raise ValueError("Selection matches no images.")
    run_name = run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(out_root) / run_name
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists - choose another run name (nothing is overwritten).")
    run_dir.mkdir(parents=True, exist_ok=True)

    params = {ch: (params_by_channel.get(ch) or default_params(ch)).validate() for ch in sel.channels}
    annot_cols, annot = [], {}
    if plate_map is not None and len(plate_map):
        annot_cols = [c for c in plate_map.columns if c != "well"]
        annot = plate_map.set_index("well")[annot_cols].to_dict("index")

    tasks = _build_tasks(imgs, max(1, chunk_frames))
    total = len(imgs)
    n_jobs = max(1, min(int(n_jobs), os.cpu_count() or 1))

    def args(i, key, rows):
        return (i, rows, params[key[0]].to_dict(), annot_cols, annot, str(run_dir), save_masks, pixel_size_um)

    results, done = [], 0
    if n_jobs == 1:
        for i, (key, rows) in enumerate(tasks):
            results.append(_process_chunk(*args(i, key, rows)))
            done += len(rows)
            if progress:
                progress(done, total)
    else:
        from joblib import Parallel, delayed
        gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_process_chunk)(*args(i, key, rows)) for i, (key, rows) in enumerate(tasks))
        for out in gen:
            results.append(out)
            done += len(tasks[out[0]][1])
            if progress:
                progress(done, total)

    # ---- merge: part files -> per-unit CSVs + one combined CSV
    results.sort(key=lambda r: r[0])
    all_path = run_dir / "objects_all.csv"
    n_obj, wrote_header = 0, False
    unit_parts: dict[tuple, list[str]] = {}
    for tid, part, _s, _e in results:
        if part:
            unit_parts.setdefault(tasks[tid][0], []).append(part)
    for (ch, well, pos), parts in unit_parts.items():
        df = pd.concat([pd.read_csv(pth) for pth in parts], ignore_index=True)
        ud = run_dir / "objects" / ch / _unit_name(well, pos)
        ud.mkdir(parents=True, exist_ok=True)
        df.to_csv(ud / "objects.csv", index=False)
        df.to_csv(all_path, mode="a", header=not wrote_header, index=False)
        wrote_header = True
        n_obj += len(df)
    if not wrote_header:  # nothing found anywhere: still leave a valid header-only file
        pd.DataFrame(columns=META_COLS + ["object_id"]).to_csv(all_path, index=False)

    summaries = [s for r in results for s in r[2]]
    errors = [e for r in results for e in r[3]]
    pd.DataFrame(summaries).to_csv(run_dir / "summary_per_image.csv", index=False)
    if errors:
        pd.DataFrame(errors).to_csv(run_dir / "errors.csv", index=False)
    shutil.rmtree(run_dir / "_parts", ignore_errors=True)

    seconds = time.perf_counter() - t_start
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "incucyte_seg_version": __version__,
        "python": platform.python_version(),
        "selection": {"vessel_key": sel.vessel_key, "channels": sel.channels, "wells": sel.wells,
                      "positions": sel.positions, "tp_start": sel.tp_start, "tp_stop": sel.tp_stop,
                      "tp_step": sel.tp_step},
        "params_by_channel": {ch: p.to_dict() for ch, p in params.items()},
        "channel_labels": {ch: channel_label(ch) for ch in sel.channels},
        "pixel_size_um": pixel_size_um, "n_jobs": n_jobs, "save_masks": save_masks,
        "n_images": total, "n_objects": n_obj, "n_errors": len(errors), "seconds": round(seconds, 1),
    }
    (run_dir / "params.json").write_text(json.dumps(meta, indent=2))
    return ExportResult(run_dir=run_dir, n_images=total, n_objects=n_obj, n_errors=len(errors), seconds=seconds,
                        files={"objects_all": all_path, "summary": run_dir / "summary_per_image.csv",
                               "params": run_dir / "params.json"})
