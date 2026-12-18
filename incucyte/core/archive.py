"""Discover and read data from an Incucyte archive.

Incucyte archive layout (what the instrument exports)::

    <archive>/EssenFiles/ScanData/<YYMM>/<DD>/<HHMM>/<vessel>/<Well>-<Position>-<Channel>.tif
    <archive>/EssenFiles/PlateMaps/<id>.PlateMap

* ``YYMM/DD/HHMM`` is the scan time, ``<vessel>`` the vessel/scan id (e.g. ``659``).
* Channel codes seen so far: ``Ph`` (phase), ``C1``/``C2``/``C3`` (fluorescence
  channels) and ``Seed`` (seeding image). See ``CHANNEL_LABELS`` to rename them.
* Every TIFF is a multi-page pyramid. Page 0 is the full-resolution image; the
  other pages are down-sampled copies (and a 1x1 dummy), so we only ever read page 0.
"""
from __future__ import annotations

import os
import re
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

# Friendly names for channel codes. Edit freely - they are only used for display and
# for the `channel_label` column in the exports. (C2 = Orange and C3 = NIR is an
# assumption based on the usual Incucyte SX5 layout; check against your instrument.)
CHANNEL_LABELS = {
    "Ph": "Phase",
    "Seed": "Seed",
    "C1": "Green",
    "C2": "Orange",
    "C3": "NIR",
}

# Which channels are phase-like (image centred on mid-grey, cells are dark *and* bright
# relative to the background) -> different default segmentation settings.
PHASE_CHANNELS = {"Ph"}

FILE_RE = re.compile(
    r"^(?P<well>[A-Za-z]{1,2})(?P<wcol>\d{1,2})-(?P<position>\d+)-(?P<channel>[A-Za-z0-9]+)\.tiff?$"
)
_YYMM = re.compile(r"^\d{4}$")
_DD = re.compile(r"^\d{2}$")
_HHMM = re.compile(r"^\d{4}$")

INDEX_COLUMNS = [
    "archive", "vessel", "vessel_key", "well", "position", "channel", "channel_label",
    "timestamp", "tp_idx", "elapsed_h", "path",
]


def channel_label(code: str) -> str:
    return CHANNEL_LABELS.get(code, code)


def channel_display(code: str) -> str:
    """``'C2'`` -> ``'C2 (Orange)'``."""
    lab = CHANNEL_LABELS.get(code)
    return f"{code} ({lab})" if lab and lab != code else code


def well_sort_key(well: str):
    m = re.match(r"([A-Za-z]+)(\d+)", well)
    return (len(m.group(1)), m.group(1), int(m.group(2))) if m else (9, well, 0)


# --------------------------------------------------------------------------- discovery
def extract_zips(root: str | Path) -> list[Path]:
    """Unzip every ``*.zip`` directly inside ``root`` next to itself (skips ones already
    extracted). Returns the extraction folders. Convenience so you can drop the zip in."""
    root = Path(root)
    done = []
    for z in sorted(root.glob("*.zip")):
        dest = root / z.stem
        if dest.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():  # guard against path traversal
                if not (root / member).resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"Unsafe path in zip: {member}")
            zf.extractall(root)
        done.append(dest)
    return done


def discover(root: str | Path) -> pd.DataFrame:
    """Walk ``root`` and return one row per image file found (page-0 TIFFs only).

    Columns: see ``INDEX_COLUMNS``. ``tp_idx`` is the 0-based index of the scan time among
    all scan times of that vessel; ``elapsed_h`` is hours since the vessel's first scan.
    """
    root = Path(root)
    rows = []
    for dirpath, _dirnames, filenames in os.walk(root):
        tifs = [f for f in filenames if f.lower().endswith((".tif", ".tiff"))]
        if not tifs:
            continue
        d = Path(dirpath)
        try:
            vessel, hhmm, dd, yymm = d.name, d.parent.name, d.parent.parent.name, d.parent.parent.parent.name
        except IndexError:
            continue
        if not (_HHMM.match(hhmm) and _DD.match(dd) and _YYMM.match(yymm)):
            continue
        ts = pd.Timestamp(year=2000 + int(yymm[:2]), month=int(yymm[2:]), day=int(dd),
                          hour=int(hhmm[:2]), minute=int(hhmm[2:]))
        parts = d.relative_to(root).parts
        archive = parts[0] if "ScanData" in parts and parts[0] != "EssenFiles" else root.name
        for f in tifs:
            m = FILE_RE.match(f)
            if not m:
                continue
            ch = m.group("channel")
            rows.append((archive, vessel, f"{archive}:{vessel}", f"{m.group('well').upper()}{int(m.group('wcol'))}",
                         int(m.group("position")), ch, channel_label(ch), ts, str(d / f)))
    if not rows:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    df = pd.DataFrame(rows, columns=["archive", "vessel", "vessel_key", "well", "position", "channel",
                                     "channel_label", "timestamp", "path"])
    first = df.groupby("vessel_key")["timestamp"].transform("min")
    df["elapsed_h"] = (df["timestamp"] - first).dt.total_seconds() / 3600.0
    df["tp_idx"] = df.groupby("vessel_key")["timestamp"].rank(method="dense").astype(int) - 1
    df = df.sort_values(["vessel_key", "channel", "well", "position", "timestamp"]).reset_index(drop=True)
    return df[INDEX_COLUMNS]


def path_lookup(index: pd.DataFrame) -> dict:
    """``{(vessel_key, channel, well, position, tp_idx): path}`` for O(1) image lookups."""
    return dict(zip(zip(index.vessel_key, index.channel, index.well, index.position, index.tp_idx), index.path))


# ----------------------------------------------------------------------------- plate map
def find_plate_maps(root: str | Path) -> list[Path]:
    return sorted(Path(root).rglob("*.PlateMap"))


def parse_plate_map(path: str | Path) -> pd.DataFrame:
    """Parse an Incucyte ``.PlateMap`` into one row per annotated well.

    Columns: well, cell_type, seeding_density, seeding_density_units, compound,
    compound_conc, compound_conc_units, growth_condition (missing -> NaN).
    """
    root = ET.parse(path).getroot()
    rows = []
    for w in root.findall(".//wellStore/wells/well"):
        items = w.findall("./items/wellItem")
        if not items:
            continue
        r = {"well": f"{chr(ord('A') + int(w.get('row')))}{int(w.get('col')) + 1}"}
        for it in items:
            typ = it.get("type")
            ref = it.find("referenceItem")
            name = ref.get("displayName") if ref is not None else None
            if typ == "CellType":
                r.update(cell_type=name, seeding_density=_num(it.get("seedingDensity")),
                         seeding_density_units=it.get("seedingDensityUnits"))
            elif typ == "Compound":
                r.update(compound=name, compound_conc=_num(it.get("concentration")),
                         compound_conc_units=it.get("concentrationUnits"))
            elif typ == "GrowthCondition":
                r.update(growth_condition=name)
            else:  # any other annotation type: keep as its own column
                r[typ.lower()] = name
        rows.append(r)
    return pd.DataFrame(rows)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ------------------------------------------------------------------------------- images
def read_image(path: str | Path) -> np.ndarray:
    """Read page 0 (full resolution) of an Incucyte TIFF, untouched (uint16 for
    fluorescence, uint8 for phase)."""
    return tifffile.imread(str(path), key=0)


@lru_cache(maxsize=24)
def read_image_cached(path: str) -> np.ndarray:
    """Same as ``read_image`` but memoised (used by the interactive viewer)."""
    img = read_image(path)
    img.setflags(write=False)
    return img
