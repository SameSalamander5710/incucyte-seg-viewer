import json

import numpy as np
import pytest

from incucyte.core.archive import discover
from incucyte.core.metadata import pixel_size_um, read_diag
from incucyte.core.paths import Project
from incucyte.core.results import (KIND_SEGMENTATION, list_runs, new_run_dir, open_run, read_meta, write_meta)
from incucyte.segmentation.batch import ExportSelection, run_export
from incucyte.segmentation.masks import LabelSource
from incucyte.segmentation.pipeline import SegParams

PARAMS = {"C2": SegParams(smooth_sigma=1.0, thr_mode="manual", thr=300, split="intensity", min_area=10)}


@pytest.fixture()
def project(tmp_path):
    return Project(tmp_path).ensure()


def make_run(archive_root, project, name, save_masks):
    idx = discover(archive_root)
    sel = ExportSelection("FakeArchive:7", ["C2"], ["A1"], positions=[1], tp_stop=1)
    return idx, run_export(idx, sel, PARAMS, project.exports_dir, name, n_jobs=1, save_masks=save_masks).run_dir


def test_run_header_and_registry(archive_root, project):
    _, d = make_run(archive_root, project, "r1", False)
    meta = read_meta(d)
    assert meta["kind"] == KIND_SEGMENTATION and meta["schema_version"] == 2 and meta["vessel_key"] == "FakeArchive:7"
    run = open_run(d)
    assert run.channels == ["C2"] and run.channel_params("C2")["thr"] == 300 and not run.has_masks
    assert [r.name for r in list_runs(project, kind="segmentation")] == ["r1"]
    assert list_runs(project, kind="colocalization") == []


def test_legacy_v1_run_is_recognised(project):
    d = project.exports_dir / "old"
    d.mkdir()
    (d / "params.json").write_text(json.dumps({"selection": {"vessel_key": "A:1", "channels": ["C3"]},
                                               "params_by_channel": {"C3": {}}}))
    run = open_run(d)
    assert run.kind == "segmentation" and run.schema_version == 1 and run.vessel_key == "A:1"


def test_downstream_run_folders_are_listed(project):
    d = new_run_dir(project.tool_dir("colocalization"), "c1")
    write_meta(d, "colocalization", {"x": 1}, sources=[{"run": "r1", "kind": "segmentation", "channel": "C2"}])
    runs = list_runs(project)
    assert runs[0].kind == "colocalization" and runs[0].meta["sources"][0]["run"] == "r1"
    with pytest.raises(FileExistsError):
        new_run_dir(project.tool_dir("colocalization"), "c1")


def test_label_source_masks_equal_regenerated(archive_root, project):
    idx, d_saved = make_run(archive_root, project, "with_masks", True)
    _, d_plain = make_run(archive_root, project, "no_masks", False)
    a = LabelSource(open_run(d_saved), idx).get("C2", "A1", 1, 0)
    b = LabelSource(open_run(d_plain), idx).get("C2", "A1", 1, 0)       # regenerated from params.json
    assert a.max() == 4 and np.array_equal(a, b)
    assert LabelSource(open_run(d_plain), idx).get("C2", "A1", 1, 99) is None


def test_pixel_size_from_diag(tmp_path):
    import zipfile
    scan = tmp_path / "ScanData" / "2601" / "05" / "0900"
    (scan / "7").mkdir(parents=True)
    log = ("Model: Incucyte SX5\n  10x:\n    Installed position:  Slot B\n      Image Resolution:  1.24 microns/pixel\n"
           "  20x:\n      Image Resolution:  0.62 microns/pixel\n  Front tray; ExpID=7; ExpType=\"Standard\"; Mag=20x; New=0\n")
    with zipfile.ZipFile(scan / "Diag.zip", "w") as zf:
        zf.writestr("Diag.log", log)
    img = scan / "7" / "A1-1-C2.tif"
    assert read_diag(str(scan / "Diag.zip"))["resolution"] == {"10x": 1.24, "20x": 0.62}
    assert pixel_size_um(img) == 0.62
    assert pixel_size_um(tmp_path / "nowhere" / "x" / "A1-1-C2.tif") is None
