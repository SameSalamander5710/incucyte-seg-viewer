import matplotlib
matplotlib.use("Agg")

from incucyte.ui.segmentation_ui import SegmentationViewer


def test_viewer_smoke(archive_root, tmp_path):
    v = SegmentationViewer(archive_root, tmp_path / "Exports", default_workers=2)
    v._loading = False
    v._on_dataset()
    assert v.channel.value == "C2" and v.well.value == "A1" and v.frame.max == 2
    fig = v.render()
    assert fig is not None and v.last_result.n_objects == 4
    # settings are remembered per channel
    v.thr_mode.value = "manual"; v.thr.value = 500
    v.channel.value = "Ph"
    assert v.thr_mode.value == "manual" and v.thr.value == 10.0          # phase defaults loaded
    v.channel.value = "C2"
    assert v.thr.value == 500 and v.params["C2"].thr == 500
    # export through the UI path
    v.ex_wells.value = ("A1",); v.ex_pos.value = (1,); v.ex_name.value = "ui"
    v._export()
    assert (tmp_path / "Exports" / "ui" / "objects_all.csv").exists()


def test_viewer_without_data_gives_helpful_error(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError, match="No Incucyte images"):
        SegmentationViewer(tmp_path / "empty", tmp_path / "out")
