"""Access to the label images of a finished segmentation run.

Downstream tools (colocalization, video, tracking) need *masks*, not just the objects table.
``LabelSource`` returns them from the saved ``masks/`` folder when the run was exported with
"save label masks", and otherwise **regenerates them** from the exact settings stored in the run's
``params.json`` (segmentation is deterministic, so the labels equal the ``object_id`` values in
``objects_all.csv``). Either way the caller gets the same thing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import tifffile

from incucyte.core.archive import path_lookup, read_image
from incucyte.core.results import RunInfo
from .pipeline import SegParams, segment


class LabelSource:
    def __init__(self, run: RunInfo, index: pd.DataFrame | None = None, cache_size: int = 16, lut: dict | None = None):
        """``index``: archive index (``core.archive.discover``); or pass a ready ``lut`` (``path_lookup`` result,
        possibly restricted to the images you need - handy when sending work to other processes)."""
        if run.kind != "segmentation":
            raise ValueError(f"{run.name} is a '{run.kind}' run, not a segmentation run.")
        if lut is None and index is None:
            raise ValueError("give either the archive index or a lookup table")
        self.run, self._lut = run, (lut if lut is not None else path_lookup(index))
        self._cache: dict = {}
        self._cache_size = cache_size
        self._params: dict[str, SegParams] = {}

    @property
    def vessel_key(self) -> str | None:
        return self.run.vessel_key

    def mask_file(self, channel: str, well: str, position: int, tp_idx: int):
        return self.run.path / "masks" / channel / f"{well}_pos{position}" / f"tp{tp_idx:04d}.tif"

    def image_path(self, channel: str, well: str, position: int, tp_idx: int):
        return self._lut.get((self.vessel_key, channel, well, int(position), int(tp_idx)))

    def params(self, channel: str) -> SegParams:
        if channel not in self._params:
            d = self.run.channel_params(channel)
            if d is None:
                raise KeyError(f"Run '{self.run.name}' has no settings for channel {channel}.")
            self._params[channel] = SegParams.from_dict(d)
        return self._params[channel]

    def get(self, channel: str, well: str, position: int, tp_idx: int) -> np.ndarray | None:
        """int32 label image, or ``None`` if the image does not exist in the archive/run."""
        key = (channel, well, int(position), int(tp_idx))
        if key in self._cache:
            return self._cache[key]
        f = self.mask_file(*key)
        if f.exists():
            labels = tifffile.imread(str(f)).astype(np.int32)
        else:
            path = self.image_path(*key)
            if path is None:
                return None
            labels = segment(read_image(path), self.params(channel)).labels
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = labels
        return labels
