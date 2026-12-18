# Adding a new tool

Example: a hypothetical "06 spheroid size" tool.

1. **Engine** - put the logic in a new module in the right layer, e.g. `incucyte/analysis/spheroids.py`. Read inputs with
   `incucyte.core.results` (`list_runs`, `open_run`, `RunInfo.objects()/summary()`) and `LabelSource` for masks. Do not import
   other L2 modules.
2. **Output** - create the folder with `new_run_dir(project.tool_dir("spheroids"), name)` and finish with
   `write_meta(dir, "spheroids", {...}, sources=[...])`. If it produces per-image numbers, also write a
   `summary_per_image.csv` with the standard id columns so notebook 02 can plot it.
3. **UI** - `incucyte/ui/spheroids_ui.py` (ipywidgets; call the engine, show previews, a "run/export" button).
4. **Notebook** - `notebooks/06_spheroids.ipynb`: the bootstrap cell, a short description, one cell calling `launch(...)`.
   Add a row to `notebooks/00_home.ipynb` and the README table.
5. **Tests** - `tests/test_spheroids.py` using the synthetic archive in `tests/conftest.py`.

Nothing in 01-05 needs to change. If your tool needs something an older tool already contains, move that code down a layer
instead of importing across.
