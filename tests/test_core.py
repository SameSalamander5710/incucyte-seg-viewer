import numpy as np
import pytest

from incucyte.core.archive import discover, parse_plate_map, read_image, find_plate_maps
from incucyte.segmentation.pipeline import SegParams, segment, measure_objects, estimate_background
from conftest import blobs


def test_discover(archive_root):
    df = discover(archive_root)
    assert len(df) == 3 * 2 * 2 * 2          # timepoints x wells x positions x channels
    assert set(df.channel) == {"C2", "Ph"} and set(df.well) == {"A1", "B2"}
    assert df.vessel_key.unique().tolist() == ["FakeArchive:7"]
    assert sorted(df.tp_idx.unique()) == [0, 1, 2]
    assert df.groupby("tp_idx").elapsed_h.first().round(2).tolist() == [0.0, 1.0, 2.0]
    assert df.timestamp.min().year == 2026


def test_reads_full_resolution_page(archive_root):
    df = discover(archive_root)
    img = read_image(df.path.iloc[0])
    assert img.shape == (120, 180)


def test_plate_map(archive_root):
    pm = parse_plate_map(find_plate_maps(archive_root)[0])
    a1 = pm[pm.well == "A1"].iloc[0]
    assert a1.cell_type == "A549" and a1.compound == "Control" and a1.compound_conc == 100
    assert pm[pm.well == "B2"].iloc[0].cell_type == "K562"


P = dict(smooth_sigma=0.0, seed_sigma=0.0, thr=300, min_area=10, max_area=5000)


def test_counts_isolated_blobs():
    img = blobs((120, 180), [(30, 30), (30, 90), (70, 60), (70, 140)])
    r = segment(img, SegParams(**P, split="none"))
    assert r.n_objects == 4


def two_touching():
    # centres 3 sigma apart: saddle ~67 % of peak (a ~33 % dip), fully merged at threshold 200
    return blobs((80, 120), [(40, 52), (40, 67)], sigma=5.0, amp=1000, noise=0)


def test_intensity_split_separates_touching_cells():
    img = two_touching()
    P2 = {**P, "thr": 200}
    assert segment(img, SegParams(**P2, split="none")).n_objects == 1
    assert segment(img, SegParams(**P2, split="intensity", split_h=10, min_dist=0)).n_objects == 2
    assert segment(img, SegParams(**P2, split="intensity", split_h=0, min_dist=0)).n_objects == 2


def test_split_dip_is_a_continuous_knob():
    img = two_touching()
    P2 = {**P, "thr": 200}
    assert segment(img, SegParams(**P2, split="intensity", split_h=10)).n_objects == 2
    assert segment(img, SegParams(**P2, split="intensity", split_h=60)).n_objects == 1


def test_distance_and_combined_split():
    img = two_touching()
    P2 = {**P, "thr": 200}
    assert segment(img, SegParams(**P2, split="combined", split_h=5)).n_objects == 2
    assert segment(img, SegParams(**P2, split="distance", split_h=5)).n_objects >= 1   # shape-only: may or may not split


def test_background_flatten_fixes_uneven_illumination():
    yy, xx = np.mgrid[:200, :300]
    ramp = (xx / 300.0 * 400).astype(np.float64)               # 0..400 illumination gradient
    img = blobs((200, 300), [(50, 50), (100, 150), (150, 250)], amp=300, base=50, noise=0)
    img = np.clip(img + ramp, 0, 65535).astype(np.uint16)
    raw = segment(img, SegParams(**{**P, "thr": 250}, split="none"))
    flat = segment(img, SegParams(**{**P, "thr": 150}, split="none", bg_size=64))
    assert flat.n_objects == 3
    assert raw.n_objects != 3


def test_polarity_and_size_filters():
    img = blobs((100, 100), [(50, 50)], amp=-60, base=128, noise=0)   # dark blob on grey
    Q = {**P, "thr": 20}
    below = segment(img, SegParams(**Q, polarity="below", split="none"))
    dev = segment(img, SegParams(**Q, polarity="deviation", split="none"))
    assert below.n_objects == 1 and dev.n_objects == 1
    tiny = segment(img, SegParams(**{**Q, "min_area": 100000}, polarity="below", split="none"))
    assert tiny.n_objects == 0


def test_auto_threshold_modes():
    img = blobs((120, 180), [(30, 30), (30, 90), (70, 60)])
    for mode in ("otsu", "li", "triangle"):
        r = segment(img, SegParams(**P, thr_mode=mode, split="none"))
        assert r.n_objects == 3, mode


def test_measure_objects_columns():
    img = blobs((120, 180), [(30, 30), (70, 60)])
    r = segment(img, SegParams(**P, split="none"))
    df = measure_objects(r.labels, img, pixel_size_um=1.24)
    assert len(df) == 2 and {"area_px", "mean_intensity", "integrated_intensity", "area_um2"} <= set(df.columns)
    assert measure_objects(np.zeros((5, 5), np.int32), np.zeros((5, 5)), 1.0).shape[0] == 0


def test_background_map_shape():
    assert estimate_background(np.random.rand(101, 203).astype(np.float32), 40).shape == (101, 203)
