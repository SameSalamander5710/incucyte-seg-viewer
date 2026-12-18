"""Metadata that lives next to the images in an Incucyte archive.

* Pixel size: not stored in the TIFFs (their resolution tag is a 72 dpi placeholder) but the instrument
  diagnostics file ``<HHMM>/Diag.zip`` -> ``Diag.log`` lists the resolution of every objective ("10x: ...
  Image Resolution: 1.24 microns/pixel") and which magnification each vessel was scanned with
  ("ExpID=659; ... Mag=10x").
"""
from __future__ import annotations

import io
import re
import zipfile
from functools import lru_cache
from pathlib import Path

_MAG_HEADER = re.compile(r"^\s*(\d+(?:\.\d+)?x):\s*$")
_RESOLUTION = re.compile(r"Image Resolution:\s*([\d.]+)\s*microns/pixel", re.I)
_VESSEL_MAG = re.compile(r"ExpID=(\d+);.*?\bMag=(\d+(?:\.\d+)?x)")
_MODEL = re.compile(r"^\s*Model:\s*(.+?)\s*$")


@lru_cache(maxsize=32)
def read_diag(diag_zip: str) -> dict:
    """Parse ``Diag.zip``: ``{"resolution": {"10x": 1.24, ...}, "vessel_mag": {"659": "10x"}, "model": ...}``."""
    out = {"resolution": {}, "vessel_mag": {}, "model": None}
    try:
        with zipfile.ZipFile(diag_zip) as zf:
            name = next((n for n in zf.namelist() if n.lower().endswith(".log")), None)
            if name is None:
                return out
            with zf.open(name) as f:
                mag = None
                for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                    if "x:" in line:
                        m = _MAG_HEADER.match(line.rstrip())
                        if m:
                            mag = m.group(1)
                            continue
                    if mag and "Image Resolution" in line:
                        m = _RESOLUTION.search(line)
                        if m:
                            out["resolution"].setdefault(mag, float(m.group(1)))
                            mag = None
                            continue
                    if "ExpID=" in line:
                        m = _VESSEL_MAG.search(line)
                        if m:
                            out["vessel_mag"].setdefault(m.group(1), m.group(2))
                    elif out["model"] is None:
                        m = _MODEL.match(line)
                        if m:
                            out["model"] = m.group(1)
    except (OSError, zipfile.BadZipFile):
        pass
    return out


def pixel_size_um(image_path: str | Path) -> float | None:
    """Pixel size in micrometres for an image of an archive, or ``None`` if the archive does not say.

    Looks for ``Diag.zip`` in the scan folder (parent of the vessel folder)."""
    p = Path(image_path)
    diag = p.parent.parent / "Diag.zip"
    if not diag.exists():
        return None
    info = read_diag(str(diag))
    mag = info["vessel_mag"].get(p.parent.name)
    if mag is None and len(set(info["vessel_mag"].values())) == 1:   # single objective used in this scan
        mag = next(iter(info["vessel_mag"].values()))
    return info["resolution"].get(mag) if mag else None


def instrument_model(image_path: str | Path) -> str | None:
    diag = Path(image_path).parent.parent / "Diag.zip"
    return read_diag(str(diag))["model"] if diag.exists() else None
