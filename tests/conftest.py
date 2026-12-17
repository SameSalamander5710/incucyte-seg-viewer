"""Synthetic Incucyte-style archive so tests never need real data."""
from pathlib import Path

import numpy as np
import pytest
import tifffile


def blobs(shape, centres, sigma=5.0, amp=1000.0, base=80.0, seed=0, noise=3.0):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    img = np.full(shape, base, np.float64)
    for (cy, cx) in centres:
        img += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    img += np.random.default_rng(seed).normal(0, noise, shape)
    return np.clip(img, 0, 65535).astype(np.uint16)


def write_pyramid(path: Path, full: np.ndarray):
    """Mimic Incucyte TIFFs: page 0 full-res, then smaller copies, then a 1x1 dummy page."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path) as tw:
        tw.write(full)
        tw.write(full[::2, ::2])
        tw.write(np.zeros((1, 1), full.dtype))


PLATE = """<?xml version="1.0" encoding="utf-8"?>
<plateMap version="2"><wellStore><wells>
<well row="0" col="0"><items>
<wellItem type="CellType" seedingDensity="5000" seedingDensityUnits="cells / well"><referenceItem type="CellType" displayName="A549" /></wellItem>
<wellItem type="Compound" concentration="100" concentrationUnits="mg/ml"><referenceItem type="Compound" displayName="Control" /></wellItem>
</items></well>
<well row="1" col="1"><items>
<wellItem type="CellType"><referenceItem type="CellType" displayName="K562" /></wellItem>
</items></well>
</wells></wellStore></plateMap>
"""

CENTRES = [(30, 30), (30, 90), (70, 60), (70, 140)]


@pytest.fixture(scope="session")
def archive_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("Archived_Data")
    scan = root / "FakeArchive" / "EssenFiles" / "ScanData" / "2601" / "05"
    (root / "FakeArchive" / "EssenFiles" / "PlateMaps").mkdir(parents=True)
    (root / "FakeArchive" / "EssenFiles" / "PlateMaps" / "1.PlateMap").write_text(PLATE)
    for t, hhmm in enumerate(["0900", "1000", "1100"]):
        for well in ["A1", "B2"]:
            for pos in (1, 2):
                for ch in ("C2", "Ph"):
                    d = scan / hhmm / "7"
                    if ch == "C2":
                        img = blobs((120, 180), CENTRES, seed=t * 10 + pos)
                    else:
                        img = np.full((120, 180), 128, np.uint8)
                    write_pyramid(d / f"{well}-{pos}-{ch}.tif", img)
        (scan / hhmm / "7" / "Acq.xml").write_text("<x/>")      # junk file is ignored
    return root
