"""Results registry: the contract through which tools hand data to each other.

Every tool writes its output into its own folder and puts a ``params.json`` next to the data::

    {"kind": "segmentation" | "colocalization" | ...,
     "schema_version": 2, "created": "...", "incucyte_version": "...",
     "sources": [{"run": "<folder name>", "kind": "...", "channel": "C2"}],   # what it was built from
     ... tool specific fields ...}

A downstream tool therefore needs nothing but the folder: it never imports the code of the tool
that produced it. Folders written by v0.1 (no ``kind`` field) are recognised as segmentation runs.
"""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from incucyte import __version__

SCHEMA_VERSION = 2
KIND_SEGMENTATION = "segmentation"
KIND_COLOCALIZATION = "colocalization"
META_NAME = "params.json"


def make_header(kind: str, sources: list[dict] | None = None) -> dict:
    return {"kind": kind, "schema_version": SCHEMA_VERSION, "created": datetime.now().isoformat(timespec="seconds"),
            "incucyte_version": __version__, "python": platform.python_version(), "sources": sources or []}


def write_meta(run_dir: str | Path, kind: str, fields: dict, sources: list[dict] | None = None) -> dict:
    meta = {**make_header(kind, sources), **fields}
    (Path(run_dir) / META_NAME).write_text(json.dumps(meta, indent=2, default=str))
    return meta


def read_meta(run_dir: str | Path) -> dict | None:
    p = Path(run_dir) / META_NAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


def new_run_dir(root: str | Path, name: str | None = None, prefix: str = "run") -> Path:
    """Create ``root/<name>`` (default ``<prefix>_YYYYmmdd_HHMMSS``); refuse to reuse a non-empty folder."""
    name = (name or "").strip() or datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S")
    d = Path(root) / name
    if d.exists() and any(d.iterdir()):
        raise FileExistsError(f"{d} already exists - choose another name (nothing is overwritten).")
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class RunInfo:
    """A finished result folder (of any tool)."""
    path: Path
    kind: str
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def created(self) -> str:
        return self.meta.get("created", "")

    @property
    def schema_version(self) -> int:
        return int(self.meta.get("schema_version", 1))

    @property
    def vessel_key(self) -> str | None:
        return self.meta.get("vessel_key") or self.meta.get("selection", {}).get("vessel_key")

    @property
    def channels(self) -> list[str]:
        return list(self.meta.get("selection", {}).get("channels", []))

    @property
    def has_masks(self) -> bool:
        return (self.path / "masks").is_dir()

    @property
    def label(self) -> str:
        ch = ",".join(self.channels)
        return f"{self.name}  [{self.kind}{': ' + ch if ch else ''}]"

    def channel_params(self, channel: str) -> dict | None:
        """Segmentation settings used for ``channel`` (dict for ``SegParams.from_dict``)."""
        return (self.meta.get("params_by_channel") or {}).get(channel)

    def file(self, name: str) -> Path:
        return self.path / name

    def summary(self) -> pd.DataFrame:
        return pd.read_csv(self.path / "summary_per_image.csv")

    def objects(self, channels: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
        df = pd.read_csv(self.path / "objects_all.csv", usecols=columns)
        if channels is not None and "channel" in df.columns:
            df = df[df["channel"].isin(channels)]
        return df


def _kind_of(meta: dict) -> str | None:
    if meta.get("kind"):
        return meta["kind"]
    if "params_by_channel" in meta and "selection" in meta:     # written by v0.1
        return KIND_SEGMENTATION
    return None


def open_run(path: str | Path) -> RunInfo:
    meta = read_meta(path)
    if meta is None or _kind_of(meta) is None:
        raise FileNotFoundError(f"{path} is not a result folder (no readable {META_NAME}).")
    return RunInfo(Path(path), _kind_of(meta), meta)


def list_runs(project, kind: str | None = None) -> list[RunInfo]:
    """All result folders of the project (``Exports/*`` and ``Analysis/*/*``), newest first."""
    candidates: list[Path] = []
    for root in (project.exports_dir,):
        if root.is_dir():
            candidates += [d for d in root.iterdir() if d.is_dir()]
    if project.analysis_dir.is_dir():
        for tool in project.analysis_dir.iterdir():
            if tool.is_dir():
                candidates += [d for d in tool.iterdir() if d.is_dir()]
    runs = []
    for d in candidates:
        meta = read_meta(d)
        k = _kind_of(meta) if meta else None
        if k and (kind is None or k == kind):
            runs.append(RunInfo(d, k, meta))
    return sorted(runs, key=lambda r: (r.created, r.name), reverse=True)
