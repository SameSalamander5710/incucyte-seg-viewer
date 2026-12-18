import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

from conftest import blobs, write_pyramid
from incucyte.analysis.colocalization import (ChannelRef, ColocJob, ColocParams, ColocSelection, compare_labels,
                                              draw_coloc_preview, overlap_table, run_colocalization)
from incucyte.core.archive import discover, find_plate_maps, parse_plate_map
from incucyte.core.paths import Project
from incucyte.core.results import open_run, read_meta
from incucyte.segmentation.batch import ExportSelection, run_export
from incucyte.segmentation.pipeline import SegParams


def sq(shape, y, x, h=10, w=10, val=1, base=None):
    a = np.zeros(shape, np.int32) if base is None else base
    a[y:y + h, x:x + w] = val
    return a


def test_overlap_table_and_fractions():
    la = sq((40, 40), 5, 5, val=1)                   # A1: 10x10 = 100 px
    la = sq((40, 40), 25, 25, val=2, base=la)        # A2: 100 px
    lb = sq((40, 40), 5, 10, val=1)                  # B1 covers columns 10-19 -> overlaps A1 on 5x10 = 50 px
    lb = sq((40, 40), 25, 25, h=4, w=4, val=2, base=lb)   # B2: 16 px fully inside A2
    t = overlap_table(la, lb).set_index(["a_id", "b_id"])
    assert t.loc[(1, 1), "overlap_px"] == 50 and t.loc[(1, 1), "frac_a"] == 0.5 and t.loc[(1, 1), "iou"] == pytest.approx(50 / 150)
    assert t.loc[(2, 2), "frac_b"] == 1.0 and t.loc[(2, 2), "frac_a"] == pytest.approx(0.16) and t.loc[(2, 2), "frac_min"] == 1.0
    assert len(t) == 2
    with pytest.raises(ValueError):
        overlap_table(la, lb[:30])


def test_compare_labels_criteria_and_summary():
    la = sq((40, 40), 5, 5, val=1); la = sq((40, 40), 25, 25, val=2, base=la)
    lb = sq((40, 40), 5, 10, val=1); lb = sq((40, 40), 25, 25, h=4, w=4, val=2, base=lb); lb = sq((40, 40), 33, 2, h=3, w=3, val=3, base=lb)
    pairs, oa, ob, s = compare_labels(la, lb, ColocParams(min_px=1, metric="frac_min", min_frac=0.5))
    assert s["n_A"] == 2 and s["n_B"] == 3 and s["n_coloc_A"] == 2 and s["n_coloc_B"] == 2 and s["n_B_only"] == 1 and s["n_A_only"] == 0
    assert s["overlap_px"] == 66 and s["frac_B_coloc"] == pytest.approx(2 / 3)
    # stricter: fraction of A >= 0.5 passes only for pair 1 (50/100), pair 2 has 16/100
    _, oa2, ob2, s2 = compare_labels(la, lb, ColocParams(min_px=1, metric="frac_a", min_frac=0.5))
    assert s2["n_coloc_A"] == 1 and oa2.set_index("object_id").loc[1, "coloc"] and not oa2.set_index("object_id").loc[2, "coloc"]
    assert ob2.set_index("object_id").loc[1, "best_partner_id"] == 1
    _, _, _, s3 = compare_labels(la, lb, ColocParams(min_px=60, metric="frac_min", min_frac=0.0))
    assert s3["n_coloc_A"] == 0                                           # min_px rule
    _, _, _, s4 = compare_labels(la, np.zeros_like(lb), ColocParams())
    assert s4["n_coloc_A"] == 0 and s4["n_B"] == 0 and np.isnan(s4["frac_B_coloc"])


@pytest.fixture(scope="module")
def two_channel_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("coloc_archive")
    scan = root / "Arc" / "EssenFiles" / "ScanData" / "2601" / "05"
    c2 = [(30, 30), (30, 90), (70, 60), (70, 140)]
    c3 = [(30, 30), (70, 60), (100, 20)]                    # 2 shared with C2, 1 only in C3
    for t, hhmm in enumerate(["0900", "1000"]):
        for well in ("A1", "B2"):
            for pos in (1, 2):
                d = scan / hhmm / "9"
                write_pyramid(d / f"{well}-{pos}-C2.tif", blobs((120, 180), c2, seed=t + pos))
                write_pyramid(d / f"{well}-{pos}-C3.tif", blobs((120, 180), c3, seed=7 + t + pos))
    idx = discover(root)
    proj = Project(tmp_path_factory.mktemp("proj")).ensure()
    params = {c: SegParams(smooth_sigma=1.0, thr=300, split="intensity", min_area=10) for c in ("C2", "C3")}
    d_masks = run_export(idx, ExportSelection("Arc:9", ["C2"], ["A1", "B2"]), params, proj.exports_dir, "seg_c2_masks",
                         n_jobs=1, save_masks=True).run_dir                    # saved masks
    d_plain = run_export(idx, ExportSelection("Arc:9", ["C3"], ["A1", "B2"]), params, proj.exports_dir, "seg_c3_nomasks",
                         n_jobs=1, save_masks=False).run_dir                   # masks re-created on demand
    return idx, proj, str(d_masks), str(d_plain)


def test_run_colocalization_serial_equals_parallel(two_channel_runs):
    idx, proj, d2, d3 = two_channel_runs
    job = ColocJob(ChannelRef(d2, "C2"), ChannelRef(d3, "C3"), ColocParams(min_px=5, metric="frac_min", min_frac=0.3))
    r1 = run_colocalization(idx, [job], ColocSelection(), proj.tool_dir("colocalization"), "serial", n_jobs=1, chunk_images=3)
    r2 = run_colocalization(idx, [job], ColocSelection(), proj.tool_dir("colocalization"), "par", n_jobs=2, chunk_images=3)
    s1, s2 = pd.read_csv(r1.run_dir / "summary_per_image.csv"), pd.read_csv(r2.run_dir / "summary_per_image.csv")
    key = ["well", "position", "tp_idx"]
    pd.testing.assert_frame_equal(s1.sort_values(key).reset_index(drop=True), s2.sort_values(key).reset_index(drop=True))
    assert len(s1) == 2 * 2 * 2 and r1.n_errors == 0
    assert (s1.channel == "C2~C3").all()
    assert (s1.n_A == 4).all() and (s1.n_B == 3).all()
    assert (s1.n_coloc_A == 2).all() and (s1.n_coloc_B == 2).all() and (s1.n_A_only == 2).all() and (s1.n_B_only == 1).all()
    pairs = pd.read_csv(r1.run_dir / "pairs.csv")
    assert pairs.coloc.sum() == 2 * len(s1) and {"a_id", "b_id", "overlap_px", "iou"} <= set(pairs.columns)
    objs = pd.read_csv(r1.run_dir / "objects_coloc.csv")
    assert set(objs.role) == {"A", "B"} and objs.groupby("role").coloc.sum().to_dict() == {"A": 16, "B": 16}
    meta = read_meta(r1.run_dir)
    assert meta["kind"] == "colocalization" and {s["run"] for s in meta["sources"]} == {"seg_c2_masks", "seg_c3_nomasks"}
    assert not (r1.run_dir / "_parts").exists()


def test_selection_and_vessel_checks(two_channel_runs, tmp_path):
    idx, proj, d2, d3 = two_channel_runs
    job = ColocJob(ChannelRef(d2, "C2"), ChannelRef(d3, "C3"))
    r = run_colocalization(idx, [job], ColocSelection(wells=["A1"], positions=[2], tp_start=1), proj.tool_dir("colocalization"), "sel", n_jobs=1)
    s = pd.read_csv(r.run_dir / "summary_per_image.csv")
    assert len(s) == 1 and s.iloc[0].well == "A1" and s.iloc[0].tp_idx == 1
    with pytest.raises(ValueError):
        run_colocalization(idx, [job], ColocSelection(wells=["Z9"]), proj.tool_dir("colocalization"), "none", n_jobs=1)
    other = proj.exports_dir / "other_vessel"
    other.mkdir()
    meta = read_meta(d3); meta["vessel_key"] = "Other:1"; meta["selection"]["vessel_key"] = "Other:1"
    import json; (other / "params.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="different vessels"):
        run_colocalization(idx, [ColocJob(ChannelRef(d2, "C2"), ChannelRef(str(other), "C3"))], ColocSelection(), proj.tool_dir("colocalization"), "bad", n_jobs=1)


def test_preview_figure(two_channel_runs):
    idx, proj, d2, d3 = two_channel_runs
    from incucyte.segmentation.masks import LabelSource
    from incucyte.core.archive import read_image
    sa, sb = LabelSource(open_run(d2), idx), LabelSource(open_run(d3), idx)
    la, lb = sa.get("C2", "A1", 1, 0), sb.get("C3", "A1", 1, 0)
    pairs, *_ = compare_labels(la, lb, ColocParams())
    fig = draw_coloc_preview(read_image(sa.image_path("C2", "A1", 1, 0)), read_image(sb.image_path("C3", "A1", 1, 0)), la, lb, pairs, ColocParams(), zoom=2)
    assert len(fig.axes) == 3


def test_coloc_ui_and_plotting_of_results(two_channel_runs):
    from incucyte.ui.coloc_ui import ColocViewer
    from incucyte.ui.plots_ui import PlotViewer
    idx, proj, d2, d3 = two_channel_runs
    v = ColocViewer(proj, index=idx)
    v._loading = False
    v.show()
    v.run_a.value = d2
    v.run_b.value = d3
    assert v.ch_a.value == "C2" and v.ch_b.value == "C3"
    fig, s = v.render()
    assert s["n_coloc_A"] == 2 and fig is not None
    v.min_frac.value = 0.99; v.min_px.value = 1
    fig, s2 = v.render()
    assert s2["n_coloc_A"] <= 2
    v.min_frac.value = 0.3
    v._add_pair()
    assert len(v.pairs_list) == 1
    v.ex_name.value = "ui_coloc"; v.ex_workers.value = 1
    v._export()
    assert (v.last_run_dir / "summary_per_image.csv").exists()
    p = PlotViewer(proj, kinds=("colocalization",), select=v.last_run_dir)
    p._loading = False
    p.rescan()
    assert p.run.kind == "colocalization" and p.channel.value == "C2~C3" and p.metric.value == "n_coloc_A"
    fig, agg, spec = p.build_figure()
    assert (agg["mean"] == 2).all()
