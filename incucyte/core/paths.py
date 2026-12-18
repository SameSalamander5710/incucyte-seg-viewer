"""Standard project folders, so every tool reads and writes in the same places."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Project:
    """Folder layout (all inside the repo root, all git-ignored except the README/.gitkeep files)::

        Archived_Data/            raw Incucyte archives (input)
        Exports/<run>/            segmentation runs
        Analysis/<tool>/<name>/   outputs of downstream tools (colocalization, tracking, ...)
        Videos/                   exported mp4 files
    """
    root: Path

    @classmethod
    def find(cls, start: str | Path | None = None) -> "Project":
        """Project whose root is the nearest parent folder (or ``start`` itself) holding ``pyproject.toml``."""
        here = Path(start or Path.cwd()).resolve()
        for p in [here, *here.parents]:
            if (p / "pyproject.toml").exists():
                return cls(p)
        return cls(here)

    @property
    def archive_dir(self) -> Path:
        return self.root / "Archived_Data"

    @property
    def exports_dir(self) -> Path:
        return self.root / "Exports"

    @property
    def analysis_dir(self) -> Path:
        return self.root / "Analysis"

    @property
    def videos_dir(self) -> Path:
        return self.root / "Videos"

    def tool_dir(self, tool: str) -> Path:
        """``Analysis/<tool>/`` - parent of that tool's runs."""
        return self.analysis_dir / tool

    def ensure(self) -> "Project":
        for d in (self.archive_dir, self.exports_dir, self.analysis_dir, self.videos_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self
