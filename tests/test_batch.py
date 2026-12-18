import json

import pandas as pd
import pytest

from incucyte.core.archive import discover, find_plate_maps, parse_plate_map
from incucyte.segmentation.batch import ExportSelection, run_export, select_images
from incucyte.segmentation.pipeline import SegParams

PARAMS = {"C2": SegParams(smooth_sigma=1.0, thr_mode="manual", thr=300, split="intensity", min_area=10),
          "Ph": SegParams(polarity="deviation", thr=5, min_area=10)}


def sel(**kw):
    base = dict(vessel_key="FakeArchive:7", channels=["C2"], wells=["A1", "B2"])
    base.update(kw)
    return ExportSelection(**base)


def test_select_images(archive_root):
    idx = discover(archive_root)
    assert len(select_images(idx, sel())) == 2 * 2 * 3                  # wells x positions x tps
    assert len(select_images(idx, sel(tp_start=1, tp_stop=2))) == 2 * 2 * 2
    assert len(select_images(idx, sel(tp_step=2))) == 2 * 2 * 2          # tp 0 and 2
    assert len(select_images(idx, sel(positions=[1], wells=["A1"]))) == 3


def test_export_serial_and_parallel_agree(archive_root, tmp_path):
    idx = discover(archive_root)
    plate = parse_plate_map(find_plate_maps(archive_root)[0])
    r1 = run_export(idx, sel(), PARAMS, tmp_path, "serial", n_jobs=1, plate_map=plate, chunk_frames=2)
    r2 = run_export(idx, sel(), PARAMS, tmp_path, "par", n_jobs=2, plate_map=plate, chunk_frames=2, save_masks=True)
    assert r1.n_images == r2.n_images == 12 and r1.n_errors == r2.n_errors == 0
    a = pd.read_csv(r1.files["objects_all"])
    b = pd.read_csv(r2.files["objects_all"])
    key = ["channel", "well", "position", "tp_idx", "object_id"]
    pd.testing.assert_frame_equal(a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True))
    assert len(a) == 12 * 4                                              # 4 blobs per image
    for c in ["well", "position", "channel", "timestamp", "elapsed_h", "area_px", "mean_intensity",
              "cell_type", "compound", "compound_conc"]:
        assert c in a.columns
    assert a[a.well == "A1"].cell_type.eq("A549").all() and a[a.well == "B2"].cell_type.eq("K562").all()
    s = pd.read_csv(r1.files["summary"])
    assert len(s) == 12 and (s.n_objects == 4).all() and (s.area_fraction > 0).all()
    assert (r1.run_dir / "objects" / "C2" / "A1_pos1" / "objects.csv").exists()
    assert len(list((r2.run_dir / "masks" / "C2" / "A1_pos1").glob("*.tif"))) == 3
    assert not (r1.run_dir / "_parts").exists()
    meta = json.loads(r1.files["params"].read_text())
    assert meta["params_by_channel"]["C2"]["thr"] == 300 and meta["n_images"] == 12


def test_multi_channel_uses_each_channels_params(archive_root, tmp_path):
    idx = discover(archive_root)
    r = run_export(idx, sel(channels=["C2", "Ph"], wells=["A1"], positions=[1], tp_stop=0), PARAMS, tmp_path, "mc", n_jobs=1)
    s = pd.read_csv(r.files["summary"]).set_index("channel")
    assert s.loc["C2", "n_objects"] == 4 and s.loc["Ph", "n_objects"] == 0       # flat phase image: nothing
    assert s.loc["C2", "threshold_used"] == 300 and s.loc["Ph", "threshold_used"] == 5


def test_never_overwrites(archive_root, tmp_path):
    idx = discover(archive_root)
    run_export(idx, sel(wells=["A1"], positions=[1], tp_stop=0), PARAMS, tmp_path, "x", n_jobs=1)
    with pytest.raises(FileExistsError):
        run_export(idx, sel(wells=["A1"], positions=[1], tp_stop=0), PARAMS, tmp_path, "x", n_jobs=1)


def test_empty_selection_raises(archive_root, tmp_path):
    with pytest.raises(ValueError):
        run_export(discover(archive_root), sel(wells=["Z9"]), PARAMS, tmp_path, "none", n_jobs=1)
