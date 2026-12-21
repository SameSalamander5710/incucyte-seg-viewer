import numpy as np
import pandas as pd
import pytest

from incucyte.core.paths import Project
from incucyte.core.results import list_runs, open_run, read_meta
from incucyte.core.stabilization import (StabilizationSet, UnitStab, crop_box, extract, valid_crop)


def base_image(h=60, w=90, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w)) * 1000).astype(np.uint16)


def shifted(img, dx, dy, fill=0):
    """A frame that needs the offset (dx, dy) to line up with the scene: frame[y, x] = scene[y + dy, x + dx]."""
    out = np.full_like(img, fill)
    h, w = img.shape
    ys, xs = np.mgrid[:h, :w]
    sy, sx = ys + dy, xs + dx
    ok = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    out[ok] = img[sy[ok], sx[ok]]
    return out


def test_sign_convention_and_integer_extract():
    img = np.zeros((20, 30), np.uint16)
    img[5, 7] = 9
    out = extract(img, dx=3, dy=-2, crop=(0, 0, 0, 0))
    assert out.shape == (20, 30) and out[3, 10] == 9 and out.sum() == 9          # (x+dx, y+dy)
    cropped = extract(img, 3, -2, (4, 2, 1, 1))
    assert cropped.shape == (18, 24) and cropped[3 - 1, 10 - 4] == 9
    padded = extract(np.ones((10, 10), np.uint8), dx=2, dy=0, crop=(0, 0, 0, 0), fill=7)
    assert (padded[:, :2] == 7).all() and (padded[:, 2:] == 1).all()             # region without data is filled
    rgb = extract(np.ones((10, 12, 3), np.uint8), 1, 1, (1, 1, 1, 1))
    assert rgb.shape == (8, 10, 3)
    with pytest.raises(ValueError):
        crop_box((10, 10), (5, 5, 0, 0))


def test_subpixel_extract_interpolates():
    img = np.zeros((20, 20), np.float32)
    img[10, 10] = 1.0
    out = extract(img, 0.5, 0, (0, 0, 0, 0))
    assert out[10, 10] == pytest.approx(0.5) and out[10, 11] == pytest.approx(0.5)
    u16 = extract((np.arange(400).reshape(20, 20)).astype(np.uint16), 0.5, 0.0, (2, 2, 2, 2))
    assert u16.dtype == np.uint16


def test_valid_crop_and_exact_stabilization():
    offs = [(0, 0), (4, -3), (-6, 5), (2, 2)]
    assert valid_crop([o[0] for o in offs], [o[1] for o in offs]) == (4, 6, 5, 3)
    scene = base_image()
    u = UnitStab("v", "A1", 1, scene.shape)
    for t, (dx, dy) in enumerate(offs):
        u.set_offset(t, dx, dy, "auto")
    u.auto_crop()
    assert u.crop == (4, 6, 5, 3) and u.covers_all() and u.out_shape == (60 - 8, 90 - 10)
    views = [u.apply(shifted(scene, dx, dy), t) for t, (dx, dy) in enumerate(offs)]
    # every frame, stabilized, shows exactly the same part of the scene - pixel for pixel
    for v in views[1:]:
        assert np.array_equal(v, views[0])
    # and no filled (invalid) pixels were needed: compare with the scene itself when dx,dy = 0 frame
    assert np.array_equal(views[0], scene[5:57, 4:84])


def test_labels_points_and_in_view():
    scene = np.zeros((60, 90), np.int32)
    scene[20:30, 40:55] = 3
    u = UnitStab("v", "A1", 1, scene.shape)
    u.set_offset(0, 0, 0)
    u.set_offset(1, 5, -4)
    u.auto_crop()
    frame1 = shifted(scene, 5, -4)
    lab = u.apply_labels(frame1, 1)
    assert np.array_equal(lab, u.apply_labels(scene, 0))
    # a feature at known scene position (x=47, y=25)
    x0, y0 = 47 + (-5), 25 + 4                                   # where it appears in frame 1
    sx, sy = u.transform_points([x0], [y0], [1])
    rx, ry = u.transform_points([47], [25], [0])
    assert sx[0] == pytest.approx(rx[0]) and sy[0] == pytest.approx(ry[0])
    assert np.isnan(u.transform_points([1], [1], [9])[0][0])      # frame without stabilization
    assert u.in_view(rx, ry)[0] and not u.in_view([-30], [0])[0]
    with pytest.raises(KeyError):
        u.apply(scene, 9)


def test_unit_editing_rounding_and_table():
    u = UnitStab("v", "B2", 3, (40, 50))
    u.set_offset(2, 1.4, -0.6, "aligner", quality=7.5)
    u.set_offset(0, 0, 0, "auto")
    u.set_offset(2, 2.0, 1.0, "manual")                          # overwrite keeps one row per frame
    assert u.tp_indices == [0, 2] and len(u.frames) == 2 and u.frames.set_index("tp_idx").loc[2, "source"] == "manual"
    u.set_offset(1, 0.6, 0.4)
    u.round_offsets()
    assert u.frames.set_index("tp_idx").loc[1, "dx"] == 1.0
    with pytest.raises(ValueError):
        u.set_offset(5, 0, 0, "bogus")


def test_save_load_roundtrip_and_registry(tmp_path):
    proj = Project(tmp_path).ensure()
    s = StabilizationSet(meta={"note": "t"})
    for pos, offs in ((1, [(0, 0), (3, 2), (-1, 4)]), (2, [(0, 0), (1, 1), (2, -2)])):
        u = UnitStab("vess:1", "D9", pos, (40, 60), method="phase")
        for t, (dx, dy) in enumerate(offs):
            u.set_offset(t, dx, dy, "auto", quality=5.0)
        u.auto_crop()
        s.add(u)
    d = s.save(proj.tool_dir("stabilization"), "stab1", sources=[{"run": "archive", "kind": "archive"}])
    assert (d / "offsets.csv").exists() and (d / "units.csv").exists()
    meta = read_meta(d)
    assert meta["kind"] == "stabilization" and meta["vessel_key"] == "vess:1" and meta["n_units"] == 2
    assert [r.name for r in list_runs(proj, kind="stabilization")] == ["stab1"]
    back = StabilizationSet.load(d)
    assert back.keys() == s.keys() and len(back) == 2
    u2 = back.get("vess:1", "D9", 1)
    assert u2.crop == s.get("vess:1", "D9", 1).crop and u2.offset(1) == (3.0, 2.0) and u2.method == "phase"
    assert u2.frames.equals(s.get("vess:1", "D9", 1).frames)
    with pytest.raises(FileExistsError):
        s.save(proj.tool_dir("stabilization"), "stab1")
    with pytest.raises(ValueError, match="nothing to save"):
        StabilizationSet().save(proj.tool_dir("stabilization"), "empty")


def test_transform_table_for_objects():
    s = StabilizationSet()
    u = UnitStab("v", "A1", 1, (60, 90))
    u.set_offset(0, 0, 0)
    u.set_offset(1, 4, -3)
    u.auto_crop()
    s.add(u)
    df = pd.DataFrame({"well": ["A1", "A1", "A1", "B1"], "position": [1, 1, 1, 1], "tp_idx": [0, 1, 7, 0],
                       "centroid_x_px": [20.0, 16.0, 5.0, 3.0], "centroid_y_px": [30.0, 33.0, 5.0, 3.0]})
    out = s.transform_table(df, "v")
    assert out.loc[0, "centroid_x_px_stab"] == pytest.approx(out.loc[1, "centroid_x_px_stab"])   # same object in both frames
    assert out.loc[0, "centroid_y_px_stab"] == pytest.approx(out.loc[1, "centroid_y_px_stab"])
    assert out.loc[[0, 1], "in_view"].all()
    assert np.isnan(out.loc[2, "centroid_x_px_stab"]) and np.isnan(out.loc[3, "centroid_x_px_stab"])
    assert not out.loc[[2, 3], "in_view"].any()
