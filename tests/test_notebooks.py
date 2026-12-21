"""Every notebook is valid JSON, starts with the bootstrap cell and is listed on the home page."""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def test_notebooks_have_bootstrap_and_are_listed():
    nbs = sorted(NB_DIR.glob("*.ipynb"))
    names = [p.stem for p in nbs]
    assert names == ["00_home", "01_segmentation", "02_plot_results", "03_colocalization", "04_tracking",
                     "05_video_export", "07_custom_analysis"]
    home = "".join("".join(c["source"]) for c in load(NB_DIR / "00_home.ipynb")["cells"] if c["cell_type"] == "markdown")
    for p in nbs:
        nb = load(p)
        assert nb["nbformat"] == 4
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert "pyproject.toml" in "".join(code[0]["source"]) and "sys.path.insert" in "".join(code[0]["source"])
        assert all(not c.get("outputs") for c in code), f"{p.name} has stored outputs (clear them before committing)"
        if p.stem not in ("00_home",):
            assert p.stem in home, f"{p.stem} missing from the 00_home table"
