import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from incucyte.analysis.timeseries import (SeriesSpec, aggregate, attach_plate_map, expand_wells, groups_from_columns,
                                          load_table, metric_columns, parse_group_text, plot_timeseries, save_plot)
from incucyte.core.archive import discover, parse_plate_map, find_plate_maps
from incucyte.core.paths import Project
from incucyte.core.results import open_run, read_meta
from incucyte.segmentation.batch import ExportSelection, run_export
from incucyte.segmentation.pipeline import SegParams


def table():
    """wells A1,A2 (positions 1-3) and B1 (1 position), 3 time points; value = 10*well_idx + pos + tp"""
    rows = []
    for wi, (w, npos) in enumerate([("A1", 3), ("A2", 3), ("B1", 1)]):
        for pos in range(1, npos + 1):
            for tp in range(3):
                rows.append(dict(well=w, position=pos, tp_idx=tp, elapsed_h=float(tp), channel="C2",
                                 n_objects=10 * wi + pos + tp, area_fraction=0.1 * (tp + 1)))
    return pd.DataFrame(rows)


def test_wells_mode_error_is_over_positions():
    a = aggregate(table(), SeriesSpec(mode="wells", error="sd"))
    r = a[(a.series == "A1") & (a.tp_idx == 0)].iloc[0]
    assert r["mean"] == pytest.approx(2.0)                      # values 1,2,3
    assert r["err"] == pytest.approx(1.0) and r["n"] == 3        # sample SD
    assert a[(a.series == "B1")].err.isna().all()                # single position -> no error bar
    s = aggregate(table(), SeriesSpec(mode="wells", error="sem"))
    assert s[(s.series == "A1") & (s.tp_idx == 0)].iloc[0]["err"] == pytest.approx(1 / np.sqrt(3))


def test_groups_mode_error_is_over_wells():
    spec = SeriesSpec(mode="groups", groups={"A": ["A1", "A2"], "B": ["B1"]}, error="sd")
    a = aggregate(table(), spec)
    r = a[(a.series == "A") & (a.tp_idx == 0)].iloc[0]
    assert r["n"] == 2 and r["mean"] == pytest.approx((2 + 12) / 2)    # mean of well means 2 and 12
    assert r["err"] == pytest.approx(np.std([2, 12], ddof=1))
    pooled = aggregate(table(), SeriesSpec(mode="groups", groups=spec.groups, group_level="images"))
    p = pooled[(pooled.series == "A") & (pooled.tp_idx == 0)].iloc[0]
    assert p["n"] == 6 and p["err"] == pytest.approx(np.std([1, 2, 3, 11, 12, 13], ddof=1))
    assert list(a.series.cat.categories) == ["A", "B"]                  # keeps the group order


def test_positions_mode_and_filters():
    a = aggregate(table(), SeriesSpec(mode="positions", wells=["A1"], positions=[1, 2]))
    assert sorted(a.series.unique()) == ["A1 p1", "A1 p2"] and a.err.isna().all()
    a = aggregate(table(), SeriesSpec(mode="wells", tp_range=(1, 2)))
    assert a.tp_idx.min() == 1


def test_normalize_first_and_range_error():
    a = aggregate(table(), SeriesSpec(mode="wells", normalize="first", wells=["A1"]))
    assert a[a.tp_idx == 0]["mean"].iloc[0] == pytest.approx(1.0)
    r = aggregate(table(), SeriesSpec(mode="wells", error="range", wells=["A1"]))
    row = r[r.tp_idx == 0].iloc[0]
    assert row.err_lo == pytest.approx(1.0) and row.err_hi == pytest.approx(1.0)      # mean 2, min 1, max 3


def test_x_axis_columns_and_validation():
    t = table(); t["timestamp"] = pd.Timestamp("2026-01-01") + pd.to_timedelta(t.tp_idx, "h")
    a = aggregate(t, SeriesSpec(mode="wells", x="timestamp"))
    assert pd.api.types.is_datetime64_any_dtype(a["x"])
    with pytest.raises(ValueError):
        aggregate(t, SeriesSpec(mode="groups"))
    with pytest.raises(KeyError):
        aggregate(t, SeriesSpec(metric="nope"))


def test_group_parsing():
    assert expand_wells("B2-B4") == ["B2", "B3", "B4"] and expand_wells("B2:C3") == ["B2", "B3", "C2", "C3"]
    g = parse_group_text("Control: B2, B3  # comment\nDrug 1: C2-C4, D2")
    assert g == {"Control": ["B2", "B3"], "Drug 1": ["C2", "C3", "C4", "D2"]}
    for bad in ("B2, B3", "B2: C3-D5", "x: ZZZ"):
        with pytest.raises(ValueError):
            parse_group_text(bad)


def test_groups_from_columns_and_plate_map():
    t = table().merge(pd.DataFrame({"well": ["A1", "A2", "B1"], "compound": ["ctl", "ctl", "drug"],
                                    "compound_conc": [0.0, 0.0, 5.0]}), on="well")
    assert groups_from_columns(t, ["compound"]) == {"ctl": ["A1", "A2"], "drug": ["B1"]}
    assert groups_from_columns(t, ["compound", "compound_conc"])["drug | 5"] == ["B1"]
    assert "n_objects" in metric_columns(t) and "compound_conc" not in metric_columns(t)
    plate = pd.DataFrame({"well": ["A1"], "cell_type": ["X"]})
    assert attach_plate_map(table(), plate)["cell_type"].notna().sum() == 9   # A1: 3 positions x 3 time points


def test_plot_legend_and_save(tmp_path):
    spec = SeriesSpec(mode="groups", groups={"A": ["A1", "A2"], "B": ["B1"]})
    a = aggregate(table(), spec)
    fig = plot_timeseries(a, spec, title="t", show_n=True)
    leg = fig.axes[0].get_legend()
    assert [x.get_text() for x in leg.get_texts()] == ["A (n=2)", "B (n=1)"]
    single = aggregate(table(), SeriesSpec(mode="wells", wells=["A1"]))
    assert plot_timeseries(single, SeriesSpec(wells=["A1"])).axes[0].get_legend() is None
    band = plot_timeseries(a, spec, error_style="band")
    assert band is not None
    d = save_plot(tmp_path, "p1", fig, a, spec, [{"run": "r", "kind": "segmentation"}], formats=("png", "svg"))
    assert (d / "figure.png").exists() and (d / "figure.svg").exists() and (d / "plot_data.csv").exists()
    assert read_meta(d)["kind"] == "plots" and read_meta(d)["spec"]["mode"] == "groups"


def test_real_run_table_and_filtered_counts(archive_root, tmp_path):
    idx = discover(archive_root)
    plate = parse_plate_map(find_plate_maps(archive_root)[0])
    sel = ExportSelection("FakeArchive:7", ["C2"], ["A1", "B2"])
    params = {"C2": SegParams(smooth_sigma=1.0, thr=300, split="intensity", min_area=10)}
    d = run_export(idx, sel, params, tmp_path, "r", n_jobs=1, plate_map=plate).run_dir
    run = open_run(d)
    t = load_table(run, "C2")
    assert {"cell_type", "compound"} <= set(t.columns) and (t.n_objects == 4).all()
    gated = load_table(run, "C2", count_query="area_px > 100000")              # nothing passes -> zeros, not missing
    assert (gated.n_filtered == 0).all() and len(gated) == len(t)
    some = load_table(run, "C2", count_query="area_px > 0")
    assert (some.n_filtered == 4).all()
    g = groups_from_columns(t, ["cell_type"])
    assert g == {"A549": ["A1"], "K562": ["B2"]}
    a = aggregate(t, SeriesSpec(mode="groups", groups=g))
    assert a["mean"].eq(4).all()


def test_ylim_fixes_the_axis_and_validates():
    spec = SeriesSpec(mode="wells", wells=["A1"])
    a = aggregate(table(), spec)
    assert plot_timeseries(a, spec, ylim=(0, 600)).axes[0].get_ylim() == (0, 600)
    lo, hi = plot_timeseries(a, spec, ylim=(None, 50)).axes[0].get_ylim()
    assert hi == 50 and lo < 5                                       # only the top end fixed
    auto = plot_timeseries(a, spec).axes[0].get_ylim()
    assert auto != (0, 600)
    with pytest.raises(ValueError, match="minimum"):
        plot_timeseries(a, spec, ylim=(10, 10))
