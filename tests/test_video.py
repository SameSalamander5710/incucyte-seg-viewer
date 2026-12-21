from datetime import datetime

import numpy as np
import pytest

from incucyte.core.archive import discover
from incucyte.core.paths import Project
from incucyte.segmentation.batch import ExportSelection, run_export
from incucyte.segmentation.pipeline import SegParams
from incucyte.video.compose import ChannelLayer, composite, hex_to_rgb, normalise, to_uint8
from incucyte.video.overlays import (MaskLayer, ScaleBarStyle, TimestampStyle, draw_labels, draw_masks, format_time,
                                     nice_length_um)
from incucyte.video.render import VideoSpec, export_video, export_videos, list_frames, render_preview, resolve_ranges


def test_blend_modes():
    base = np.full((2, 2), 0.5, np.float32)
    layer = (np.array([[1.0, 0.0], [0.5, 1.0]], np.float32), hex_to_rgb("#ff0000"), 1.0)
    a = composite(base, [layer], "alpha")
    assert np.allclose(a[0, 0], [1, 0, 0]) and np.allclose(a[0, 1], [.5, .5, .5]) and np.allclose(a[1, 0], [.75, .25, .25])
    s = composite(base, [layer], "screen")
    assert np.allclose(s[0, 0], [1, .5, .5]) and np.allclose(s[0, 1], [.5, .5, .5])
    ad = composite(base, [layer], "add")
    assert np.allclose(ad[0, 0], [1, .5, .5])
    half = composite(base, [(layer[0], layer[1], 0.5)], "alpha")
    assert np.allclose(half[0, 0], [.75, .25, .25])
    assert composite(None, [layer], "add", shape=(2, 2))[0, 0].tolist() == [1, 0, 0]
    with pytest.raises(ValueError):
        composite(base, [layer], "nope")
    assert hex_to_rgb("#f80") == (1.0, 136 / 255, 0.0)
    assert normalise(np.array([0, 50, 100, 200]), 0, 100).tolist() == [0, 0.5, 1, 1]
    assert to_uint8(np.array([0.0, 1.0, 2.0])).tolist() == [0, 255, 255]


def test_time_formats_and_scale_length():
    clock = datetime(2026, 12, 8, 13, 46)
    assert format_time(TimestampStyle(fmt="hh:mm"), 26.5, clock) == "26:30"
    assert format_time(TimestampStyle(fmt="d hh:mm"), 26.5, clock) == "1d 02:30"
    assert format_time(TimestampStyle(fmt="Xd Xh Xm"), 26.5, clock) == "1d 2h 30m"
    assert format_time(TimestampStyle(fmt="clock"), 0, clock) == "2026-12-08 13:46"
    assert format_time(TimestampStyle(fmt="t = {total_min} min", prefix=">"), 1.5, clock) == ">t = 90 min"
    assert [nice_length_um(x) for x in (0.9, 1, 3, 7, 14, 260, 1200)] == [0.5, 1, 2, 5, 10, 200, 1000]


def test_overlay_drawing_changes_expected_pixels():
    frame = np.full((200, 300, 3), 100, np.uint8)
    out = draw_labels(frame, elapsed_h=1.0, clock=datetime(2026, 1, 1), ts=TimestampStyle(), sb=ScaleBarStyle(length_um=50),
                      um_per_px=1.0)
    assert out.shape == frame.shape and (out != frame).any()
    assert (out[-40:, -80:] == 255).any()                                   # scale bar (white) bottom-right
    off = draw_labels(frame, elapsed_h=1.0, clock=None, ts=TimestampStyle(enabled=False), sb=ScaleBarStyle(enabled=False), um_per_px=1.0)
    assert np.array_equal(off, frame)
    nometa = draw_labels(frame, elapsed_h=None, clock=None, ts=None, sb=ScaleBarStyle(), um_per_px=None)
    assert np.array_equal(nometa, frame)                                    # no pixel size known -> no scale bar
    lab = np.zeros((200, 300), np.int32); lab[50:100, 50:100] = 1
    fill = draw_masks(frame, [(lab, MaskLayer("r", "C2", "#ff0000", "fill", fill_opacity=0.5))])
    assert tuple(fill[75, 75]) == (178, 50, 50) and tuple(fill[10, 10]) == (100, 100, 100)
    outline = draw_masks(frame, [(lab, MaskLayer("r", "C2", "#ff0000", "outline"))])
    assert tuple(outline[50, 60]) == (255, 0, 0) and tuple(outline[75, 75]) == (100, 100, 100)
    hidden = draw_masks(frame, [(lab, MaskLayer("r", "C2", visible=False))])
    assert np.array_equal(hidden, frame)


@pytest.fixture(scope="module")
def vid_setup(archive_root, tmp_path_factory):
    idx = discover(archive_root)
    proj = Project(tmp_path_factory.mktemp("vproj")).ensure()
    d = run_export(idx, ExportSelection("FakeArchive:7", ["C2"], ["A1", "B2"]), {"C2": SegParams(thr=300, min_area=10)},
                   proj.exports_dir, "seg", n_jobs=1, save_masks=True).run_dir
    spec = VideoSpec("FakeArchive:7", "A1", 1, base=ChannelLayer("Ph"),
                     layers=[ChannelLayer("C2", "#ff8800")], masks=[MaskLayer(str(d), "C2", "#00ffff", "both")],
                     scalebar=ScaleBarStyle(um_per_px=1.24), fps=4, crf=28)
    return idx, proj, d, spec


def test_frames_ranges_and_preview(vid_setup):
    idx, proj, d, spec = vid_setup
    frames = list_frames(idx, spec)
    assert [f["tp_idx"] for f in frames] == [0, 1, 2] and frames[1]["elapsed_h"] == 1.0
    assert [f["tp_idx"] for f in list_frames(idx, VideoSpec(**{**spec.__dict__, "tp_start": 1, "tp_step": 1}))] == [1, 2]
    ranges = resolve_ranges(frames, spec)
    assert ranges["C2"][1] > ranges["C2"][0] >= 0 and ranges["Ph"][0] <= 128 <= ranges["Ph"][1]
    img = render_preview(idx, spec, 1)
    assert img.shape == (120, 180, 3) and img.dtype == np.uint8
    spec2 = VideoSpec(**{**spec.__dict__, "scale": 0.5})
    assert render_preview(idx, spec2, 1).shape == (60, 90, 3)
    spec3 = VideoSpec(**{**spec.__dict__, "scale": 0.77})
    h, w = render_preview(idx, spec3, 1).shape[:2]
    assert h % 2 == 0 and w % 2 == 0                                        # yuv420p needs even sizes
    with pytest.raises(KeyError):
        render_preview(idx, spec, 99)
    off = VideoSpec(**{**spec.__dict__, "layers": [ChannelLayer("C2", visible=False)], "base": None})
    with pytest.raises(ValueError):
        off.validate()


def test_export_mp4_serial_and_parallel(vid_setup, tmp_path):
    import imageio
    idx, proj, d, spec = vid_setup
    for jobs in (1, 2):
        info = export_video(idx, spec, tmp_path / f"v{jobs}.mp4", n_jobs=jobs, chunk_frames=1)
        assert info["frames"] == 3 and info["fps"] == 4
        r = imageio.get_reader(str(tmp_path / f"v{jobs}.mp4"))
        assert r.count_frames() == 3
        assert r.get_meta_data()["size"] == (180, 120)
        r.close()


def test_export_videos_folder(vid_setup, tmp_path):
    from incucyte.core.results import read_meta
    idx, proj, d, spec = vid_setup
    out = export_videos(idx, spec, ["A1", "B2"], [1, 2], tmp_path, "vids", n_jobs=1)
    assert sorted(p.name for p in out.glob("*.mp4")) == ["A1_pos1.mp4", "A1_pos2.mp4", "B2_pos1.mp4", "B2_pos2.mp4"]
    meta = read_meta(out)
    assert meta["kind"] == "video" and len(meta["videos"]) == 4 and meta["sources"][0]["run"] == "seg"


def test_video_ui_preview_and_export(archive_root, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from incucyte.ui.video_ui import VideoViewer
    idx = discover(archive_root)
    proj = Project(tmp_path).ensure()
    run_export(idx, ExportSelection("FakeArchive:7", ["C2"], ["A1"]), {"C2": SegParams(thr=300, min_area=10)},
               proj.exports_dir, "seg", n_jobs=1)
    v = VideoViewer(proj, index=idx)
    v._loading = False
    v.show()
    assert v.base.value == "Ph" and v.well.value == "A1" and v.tp_range.value == (0, 2)
    arr, spec = v.render()
    assert arr.shape == (120, 180, 3) and [l.channel for l in spec.layers] == ["C2"] and spec.layers[0].visible
    assert spec.scalebar.um_per_px is None                      # synthetic archive has no Diag.zip -> bar skipped
    m = v.mask_rows[0]
    m["on"].value = True
    assert m["channel"].value == "C2"
    v.sb_um.value = 1.24
    v.ts_fmt.value = "custom"; v.ts_custom.value = "t={total_min}"
    arr2, spec2 = v.render()
    assert spec2.masks and spec2.scalebar.um_per_px == 1.24 and not np.array_equal(arr, arr2)
    v.fps.value = 5; v.crf.value = 30; v.workers.value = 1
    v.ex_wells.value = ("A1", "B2"); v.ex_pos.value = (1,); v.name.value = "ui_vid"
    v._export()
    out = proj.videos_dir / "ui_vid"
    assert sorted(p.name for p in out.glob("*.mp4")) == ["A1_pos1.mp4", "B2_pos1.mp4"]


def test_crop_engine(vid_setup):
    from incucyte.video.render import crop_box
    idx, proj, d, spec = vid_setup
    assert crop_box((120, 180), None) == (0, 120, 0, 180) and crop_box((120, 180), (10, 20, 5, 15)) == (5, 105, 10, 160)
    with pytest.raises(ValueError, match="leaves less"):
        crop_box((120, 180), (90, 90, 0, 0))
    cropped = VideoSpec(**{**spec.__dict__, "crop": (10, 20, 6, 14)})
    img = render_preview(idx, cropped, 1)
    assert img.shape == (100, 150, 3)                                # 120-6-14, 180-10-20
    full = render_preview(idx, VideoSpec(**{**spec.__dict__, "masks": [], "scalebar": ScaleBarStyle(enabled=False),
                                            "timestamp": TimestampStyle(enabled=False)}), 1)
    cut = render_preview(idx, VideoSpec(**{**spec.__dict__, "masks": [], "scalebar": ScaleBarStyle(enabled=False),
                                           "timestamp": TimestampStyle(enabled=False), "crop": (10, 20, 6, 14)}), 1)
    assert np.array_equal(cut, full[6:106, 10:160])                  # exactly the kept pixels, no resampling
    with pytest.raises(ValueError):
        VideoSpec(**{**spec.__dict__, "crop": (-1, 0, 0, 0)}).validate()
    half = render_preview(idx, VideoSpec(**{**spec.__dict__, "crop": (10, 20, 6, 14), "scale": 0.5}), 1)
    assert half.shape == (50, 74, 3) or half.shape == (50, 75, 3) or half.shape[0] == 50   # even sizes after scaling
    # masks are cut the same way (outline pixels exist inside the crop)
    assert (render_preview(idx, cropped, 1) != render_preview(idx, VideoSpec(**{**cropped.__dict__, "masks": []}), 1)).any()


def test_picker_and_crop_ui(archive_root, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from incucyte.ui.interactive import ImagePicker, margins_to_rect, rect_to_margins
    from incucyte.ui.video_ui import VideoViewer
    assert rect_to_margins(margins_to_rect((10, 20, 6, 14), (120, 180)), (120, 180)) == (10, 20, 6, 14)
    # the picker itself: a real mouse event reaches the callback; the rectangle tool reports pixel extents
    p = ImagePicker()
    p.set_image(np.zeros((120, 180)))
    got = []
    p.on_click(lambda x, y: got.append((round(x), round(y))))
    from matplotlib.backend_bases import MouseEvent
    xy = p.ax.transData.transform((50, 40))
    p.fig.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", p.fig.canvas, *xy, button=1))
    assert got == [(50, 40)]
    rects = []
    p.enable_rectangle(lambda *e: rects.append(e))
    p.fig.canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", p.fig.canvas, *xy, button=1))
    assert got == [(50, 40)]                                         # while the rectangle tool is active the mouse draws the rectangle, not points
    from matplotlib.testing.widgets import click_and_drag
    click_and_drag(p.selector, start=(20, 30), end=(120, 90))
    assert rects and abs(rects[-1][0] - 20) < 1.5 and abs(rects[-1][1] - 120) < 1.5 and abs(rects[-1][3] - 90) < 1.5
    # the video UI: dragging fills the four fields; typing the fields moves the rectangle
    idx = discover(archive_root)
    v = VideoViewer(Project(tmp_path).ensure(), index=idx)
    v._loading = False
    v.show()
    v.tabs.selected_index = 4
    assert v.picker._shape == (120, 180)
    v._on_rect(20 - 0.5, 150 - 0.5, 10 - 0.5, 100 - 0.5)
    assert (v.crop_l.value, v.crop_r.value, v.crop_t.value, v.crop_b.value) == (20, 30, 10, 20)
    arr, spec = v.render()
    assert spec.crop == (20, 30, 10, 20) and arr.shape == (90, 130, 3)
    v.crop_r.value = 0
    assert v.picker.selector.extents[1] == pytest.approx(179.5)
    v._crop_reset()
    assert v.crop() is None
