import matplotlib
matplotlib.use("Agg")

from incucyte.core.archive import discover, find_plate_maps
from incucyte.core.paths import Project
from incucyte.core.results import read_meta
from incucyte.segmentation.batch import ExportSelection, run_export
from incucyte.segmentation.pipeline import SegParams
from incucyte.ui.plots_ui import PlotViewer


def test_plot_viewer_end_to_end(archive_root, tmp_path):
    project = Project(tmp_path).ensure()
    idx = discover(archive_root)
    from incucyte.core.archive import parse_plate_map
    plate = parse_plate_map(find_plate_maps(archive_root)[0])
    run_export(idx, ExportSelection("FakeArchive:7", ["C2"], ["A1", "B2"]), {"C2": SegParams(thr=300, min_area=10)},
               project.exports_dir, "seg1", n_jobs=1, plate_map=plate)
    v = PlotViewer(project)
    v._loading = False
    v.rescan()
    assert v.run.name == "seg1" and v.channel.value == "C2" and v.metric.value == "n_objects"
    assert set(v.wells.value) == {"A1", "B2"} and v.tp.value == (0, 2)
    fig, agg, spec = v.build_figure()
    assert set(agg.series.unique()) == {"A1", "B2"} and (agg["mean"] == 4).all()
    # groups from plate-map column
    v.mode.value = "groups"; v.group_src.value = "columns"
    assert v.groups() == {"A549": ["A1"], "K562": ["B2"]}
    v.group_src.value = "manual"; v.group_text.value = "both: A1, B2\nnone: Z9"
    assert v.groups() == {"both": ["A1", "B2"]}
    v._refresh()
    assert v.last[2].mode == "groups" and v.last[1].n.max() == 2
    # gate + save
    v.filter_txt.value = "area_px > 0"
    assert v.metric.options and "n_filtered" in v.metric.options
    v.metric.value = "n_filtered"
    v.save_name.value = "fig1"
    v._save()
    d = project.tool_dir("plots") / "fig1"
    assert (d / "figure.png").exists() and read_meta(d)["sources"][0]["run"] == "seg1"
    assert read_meta(d)["count_query"] == "area_px > 0"
