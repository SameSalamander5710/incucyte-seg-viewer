"""Metric-vs-time aggregation and plotting for result tables (counts, area fraction, ...).

Input is a *per-image table*: one row per image with ``well, position, tp_idx, elapsed_h`` (and
``timestamp``) plus numeric metric columns. ``summary_per_image.csv`` of a segmentation run is one;
any other tool that writes the same shape (e.g. colocalization) can be plotted the same way.

Three ways to turn the table into series (``mode``):

``positions``  one series per well/position (the raw images over time); no error bars.
``wells``      one series per well. Value = mean over the well's positions; the error bar
               (SD / SEM / range) is over the **images (positions)** of that well.
``groups``     one series per group of wells. Each well is first reduced to its mean over positions;
               value = mean over the group's wells; error is over the **wells** of the group
               (``group_level="wells"``), or over all **images** of the group (``group_level="images"``).

SD is the sample standard deviation (ddof=1); SEM = SD / sqrt(n). Series with n = 1 have no error bar.
``normalize="first"`` divides every replicate unit (position / well / image) by its own first value
before averaging, so error bars describe the fold change.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from incucyte.core.archive import well_sort_key
from incucyte.core.results import RunInfo

MODES = ("positions", "wells", "groups")
ERRORS = ("sd", "sem", "range", "none")
X_AXES = ("elapsed_h", "timestamp", "tp_idx")
ID_COLUMNS = {"archive", "vessel", "channel", "channel_label", "well", "position", "tp_idx", "timestamp",
              "elapsed_h", "seconds", "threshold_used", "background_level", "image_mean"}


# ------------------------------------------------------------------------------ loading
def metric_columns(table: pd.DataFrame) -> list[str]:
    """Numeric columns that make sense as a y value (ids and plate-map annotations excluded)."""
    annot = {"cell_type", "seeding_density", "seeding_density_units", "compound", "compound_conc",
             "compound_conc_units", "growth_condition"}
    return [c for c in table.columns if c not in ID_COLUMNS and c not in annot
            and pd.api.types.is_numeric_dtype(table[c])]


def load_table(run: RunInfo, channel: str | None = None, count_query: str | None = None) -> pd.DataFrame:
    """Per-image table of a run, optionally limited to one channel.

    ``count_query`` (a pandas ``DataFrame.query`` expression over ``objects_all.csv`` columns, e.g.
    ``"mean_intensity > 500 and area_px < 300"``) adds a column ``n_filtered``: the number of objects per
    image that satisfy it (0 for images without any), so you can plot gated counts."""
    t = run.summary()
    if "timestamp" in t.columns:
        t["timestamp"] = pd.to_datetime(t["timestamp"])
    if channel is not None and "channel" in t.columns:
        t = t[t["channel"] == channel]
    if count_query:
        obj = run.objects(channels=[channel] if channel else None)
        keys = ["channel", "well", "position", "tp_idx"]
        hit = obj.query(count_query).groupby(keys).size().rename("n_filtered").reset_index()
        t = t.merge(hit, on=keys, how="left")
        t["n_filtered"] = t["n_filtered"].fillna(0).astype(int)
    return t.reset_index(drop=True)


def attach_plate_map(table: pd.DataFrame, plate: pd.DataFrame | None) -> pd.DataFrame:
    """Add plate-map annotation columns that the table does not have yet (joins on ``well``)."""
    if plate is None or plate.empty:
        return table
    new = [c for c in plate.columns if c == "well" or c not in table.columns]
    return table.merge(plate[new], on="well", how="left") if len(new) > 1 else table


# --------------------------------------------------------------------------- group helpers
_WELL = re.compile(r"^([A-Za-z]{1,2})(\d{1,2})$")


def _split(w: str):
    m = _WELL.match(w.strip())
    if not m:
        raise ValueError(f"'{w}' is not a well name like B3")
    return m.group(1).upper(), int(m.group(2))


def expand_wells(token: str) -> list[str]:
    """``B2`` -> [B2]; ``B2-B5`` (same row or same column) -> B2..B5; ``B2:C4`` -> rectangle B2..C4."""
    token = token.strip()
    if not token:
        return []
    for sep in ("-", ":"):
        if sep in token:
            a, b = token.split(sep, 1)
            (r1, c1), (r2, c2) = _split(a), _split(b)
            if sep == "-" and r1 != r2 and c1 != c2:
                raise ValueError(f"'{token}': a '-' range must stay in one row or column (use ':' for a block)")
            rows = [chr(x) for x in range(min(ord(r1), ord(r2)), max(ord(r1), ord(r2)) + 1)]
            cols = range(min(c1, c2), max(c1, c2) + 1)
            return [f"{r}{c}" for r in rows for c in cols]
    r, c = _split(token)
    return [f"{r}{c}"]


def parse_group_text(text: str) -> dict[str, list[str]]:
    """Parse lines like ``Control: B2, B3, C2-C4`` into ``{"Control": [...wells...]}``. ``#`` starts a comment."""
    groups: dict[str, list[str]] = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if ":" not in line or not line.split(":", 1)[0].strip() or _WELL.match(line.split(":", 1)[0].strip()):
            raise ValueError(f"Line '{line}': expected 'group name: wells' (e.g. 'Control: B2, B3')")
        name, rest = line.split(":", 1)
        wells = []
        for tok in re.split(r"[,\s]+", rest.strip()):
            wells += expand_wells(tok)
        groups[name.strip()] = sorted(dict.fromkeys(wells), key=well_sort_key)
    return groups


def groups_from_columns(table: pd.DataFrame, columns: list[str]) -> dict[str, list[str]]:
    """One group per unique combination of plate-map columns, e.g. ``["compound", "compound_conc"]``.
    Wells with a missing value in any of the columns are left out."""
    w = table[["well"] + columns].drop_duplicates("well").dropna(subset=columns)
    out: dict[str, list[str]] = {}
    for _, r in w.iterrows():
        label = " | ".join(f"{r[c]:g}" if isinstance(r[c], (int, float, np.floating)) else str(r[c]) for c in columns)
        out.setdefault(label, []).append(r["well"])
    return {k: sorted(v, key=well_sort_key) for k, v in sorted(out.items())}


# ---------------------------------------------------------------------------- aggregation
@dataclass
class SeriesSpec:
    metric: str = "n_objects"
    mode: str = "wells"                      # positions | wells | groups
    wells: list[str] | None = None           # wells to include (None = all); ignored in "groups" mode
    positions: list[int] | None = None       # positions to include (None = all)
    groups: dict[str, list[str]] = field(default_factory=dict)
    group_level: str = "wells"               # groups mode: error over "wells" or pooled "images"
    error: str = "sd"                        # sd | sem | range | none
    x: str = "elapsed_h"                     # elapsed_h | timestamp | tp_idx
    normalize: str = "none"                  # none | first
    tp_range: tuple[int, int] | None = None  # inclusive tp_idx limits

    def validate(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.error not in ERRORS:
            raise ValueError(f"error must be one of {ERRORS}")
        if self.x not in X_AXES:
            raise ValueError(f"x must be one of {X_AXES}")
        if self.normalize not in ("none", "first"):
            raise ValueError("normalize must be 'none' or 'first'")
        if self.group_level not in ("wells", "images"):
            raise ValueError("group_level must be 'wells' or 'images'")
        if self.mode == "groups" and not self.groups:
            raise ValueError("mode 'groups' needs at least one group")
        return self

    def to_dict(self):
        return asdict(self)


def _normalise(unit_df: pd.DataFrame, unit_cols: list[str], value="value") -> pd.DataFrame:
    unit_df = unit_df.sort_values(unit_cols + ["tp_idx"]).copy()
    def first_valid(s):
        s = s.dropna()
        return s.iloc[0] if len(s) else np.nan
    base = unit_df.groupby(unit_cols)[value].transform(first_valid)
    unit_df[value] = unit_df[value] / base.replace(0, np.nan)
    return unit_df


def _spread(vals: pd.Series, error: str) -> float:
    v = vals.dropna()
    n = len(v)
    if error == "none" or n < 2:
        return np.nan
    if error == "range":
        return np.nan                              # handled separately (asymmetric)
    sd = v.std(ddof=1)
    return sd if error == "sd" else sd / np.sqrt(n)


def aggregate(table: pd.DataFrame, spec: SeriesSpec) -> pd.DataFrame:
    """Tidy result: ``series, tp_idx, x, mean, err, err_lo, err_hi, n`` (one row per series and time point)."""
    spec.validate()
    if spec.metric not in table.columns:
        raise KeyError(f"metric '{spec.metric}' not in table")
    t = table.copy()
    if spec.positions is not None:
        t = t[t["position"].isin(spec.positions)]
    if spec.tp_range is not None:
        t = t[(t["tp_idx"] >= spec.tp_range[0]) & (t["tp_idx"] <= spec.tp_range[1])]
    t = t.rename(columns={spec.metric: "value"})

    if spec.mode == "groups":
        member = {w: g for g, ws in spec.groups.items() for w in ws}
        t = t[t["well"].isin(member)].copy()
        # a well can belong to several groups: repeat its rows per group
        rows = [t[t["well"].isin(ws)].assign(series=g) for g, ws in spec.groups.items()]
        t = pd.concat(rows, ignore_index=True) if rows else t.iloc[0:0].assign(series=[])
    else:
        if spec.wells is not None:
            t = t[t["well"].isin(spec.wells)]
        t = t.copy()

    if t.empty:
        return pd.DataFrame(columns=["series", "tp_idx", "x", "mean", "err", "err_lo", "err_hi", "n"])

    if spec.mode == "positions":
        t["series"] = t["well"] + " p" + t["position"].astype(str)
        unit = t[["series", "tp_idx", "value"]]
        if spec.normalize == "first":
            unit = _normalise(unit, ["series"])
        agg_rows = unit.groupby(["series", "tp_idx"])["value"].agg(mean="mean").reset_index()
        agg_rows["err"] = agg_rows["err_lo"] = agg_rows["err_hi"] = np.nan
        agg_rows["n"] = 1
    else:
        if spec.mode == "wells":
            t["series"] = t["well"]
            unit = t[["series", "well", "position", "tp_idx", "value"]]
            unit_cols = ["series", "well", "position"]
        elif spec.group_level == "wells":     # groups, replicate = well (mean over its positions)
            unit = t.groupby(["series", "well", "tp_idx"], as_index=False)["value"].mean()
            unit_cols = ["series", "well"]
        else:                                  # groups, replicate = image
            unit = t[["series", "well", "position", "tp_idx", "value"]]
            unit_cols = ["series", "well", "position"]
        if spec.normalize == "first":
            unit = _normalise(unit, unit_cols)
        rows = []
        for (s, tp), g in unit.groupby(["series", "tp_idx"]):
            v = g["value"].dropna()
            m = v.mean() if len(v) else np.nan
            if spec.error == "range" and len(v) > 1:
                lo, hi = m - v.min(), v.max() - m
                err = np.nan
            else:
                err = _spread(v, spec.error)
                lo = hi = err
            rows.append((s, tp, m, err, lo, hi, len(v)))
        agg_rows = pd.DataFrame(rows, columns=["series", "tp_idx", "mean", "err", "err_lo", "err_hi", "n"])

    xmap = (table.groupby("tp_idx")[spec.x if spec.x != "tp_idx" else "tp_idx"].first()
            if spec.x in table.columns else None)
    agg_rows["x"] = agg_rows["tp_idx"].map(xmap) if xmap is not None else agg_rows["tp_idx"]
    order = {s: i for i, s in enumerate(spec.groups)} if spec.mode == "groups" else None
    key = (lambda s: order.get(s, 0)) if order else None
    series_order = (sorted(agg_rows["series"].unique(), key=key) if key else
                    sorted(agg_rows["series"].unique(), key=lambda s: (well_sort_key(s.split(" ")[0]), s)))
    agg_rows["series"] = pd.Categorical(agg_rows["series"], categories=series_order, ordered=True)
    return agg_rows.sort_values(["series", "tp_idx"]).reset_index(drop=True)[
        ["series", "tp_idx", "x", "mean", "err", "err_lo", "err_hi", "n"]]


# -------------------------------------------------------------------------------- plotting
def plot_timeseries(agg: pd.DataFrame, spec: SeriesSpec, *, ax=None, title: str = "", ylabel: str | None = None,
                    xlabel: str | None = None, error_style: str = "bars", show_n: bool = False,
                    legend: bool | str = "auto", legend_loc: str = "best", colors: dict | None = None,
                    cmap: str = "tab10", linewidth: float = 1.8, marker: str = "o", markersize: float = 4.5,
                    figsize=(8, 5), capsize: float = 3.0, alpha_band: float = 0.2,
                    ylim: tuple | None = None):
    """Draw ``aggregate`` output. Returns the matplotlib Figure. A legend is shown whenever there is more than one
    series (``legend="auto"``); with many series it moves outside the axes. ``ylim=(low, high)`` fixes the y range
    (either end may be ``None`` to keep that end automatic)."""
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    series = list(agg["series"].cat.categories) if hasattr(agg["series"], "cat") else list(dict.fromkeys(agg["series"]))
    cm = mpl.colormaps["tab20" if len(series) > 10 and cmap == "tab10" else cmap]
    handles, labels = [], []
    for i, s in enumerate(series):
        d = agg[agg["series"] == s].sort_values("tp_idx")
        if d.empty:
            continue
        c = (colors or {}).get(s, cm(i % cm.N if cm.N < 256 else i / max(1, len(series) - 1)))
        label = f"{s} (n={int(d['n'].max())})" if show_n else str(s)
        has_err = spec.error != "none" and d["err_lo"].notna().any()
        x = d["x"].to_numpy()
        y = d["mean"].to_numpy(dtype=float)
        if has_err and error_style == "band":
            lo = np.nan_to_num(d["err_lo"].to_numpy(dtype=float)); hi = np.nan_to_num(d["err_hi"].to_numpy(dtype=float))
            ax.fill_between(x, y - lo, y + hi, color=c, alpha=alpha_band, linewidth=0)
            h = ax.plot(x, y, color=c, lw=linewidth, marker=marker, ms=markersize)[0]
        elif has_err:
            yerr = np.vstack([np.nan_to_num(d["err_lo"].to_numpy(dtype=float)),
                              np.nan_to_num(d["err_hi"].to_numpy(dtype=float))])
            h = ax.errorbar(x, y, yerr=yerr, color=c, lw=linewidth, marker=marker, ms=markersize, capsize=capsize)
        else:
            h = ax.plot(x, y, color=c, lw=linewidth, marker=marker, ms=markersize)[0]
        handles.append(h)
        labels.append(label)
    xl = {"elapsed_h": "time (h)", "timestamp": "time", "tp_idx": "time point"}[spec.x]
    ax.set_xlabel(xlabel or xl)
    base = spec.metric + (" (fold change vs first time point)" if spec.normalize == "first" else "")
    err_txt = {"sd": "mean +/- SD", "sem": "mean +/- SEM", "range": "mean, min-max", "none": ""}[spec.error]
    ax.set_ylabel(ylabel or (base + (f"\n{err_txt}" if err_txt and spec.mode != "positions" else "")))
    if title:
        ax.set_title(title)
    if ylim is not None and (ylim[0] is not None or ylim[1] is not None):
        lo, hi = ylim
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError(f"y axis: minimum ({lo:g}) must be smaller than maximum ({hi:g})")
        ax.set_ylim(bottom=lo, top=hi)
    ax.spines[["top", "right"]].set_visible(False)
    want_legend = (len(series) > 1) if legend == "auto" else bool(legend)
    if want_legend:
        if len(series) > 10:
            ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8,
                      ncol=1 + len(series) // 24)
        else:
            ax.legend(handles, labels, loc=legend_loc, frameon=False)
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------------------- saving
def save_plot(out_root, name: str | None, fig, agg: pd.DataFrame, spec: SeriesSpec, sources: list[dict],
              formats=("png",), dpi: int = 200, extra: dict | None = None):
    """Write ``<out_root>/<name>/`` with the figure(s), ``plot_data.csv`` (what was drawn) and ``params.json``."""
    from incucyte.core.results import new_run_dir, write_meta
    d = new_run_dir(out_root, name, "plot")
    for fmt in formats:
        fig.savefig(d / f"figure.{fmt}", dpi=dpi, bbox_inches="tight")
    agg.to_csv(d / "plot_data.csv", index=False)
    write_meta(d, "plots", {"spec": spec.to_dict(), "formats": list(formats), **(extra or {})}, sources=sources)
    return d
