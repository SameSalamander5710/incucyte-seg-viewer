"""Enforce the layering rules from docs/architecture.md."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "incucyte"
LAYER = {"core": 0, "segmentation": 1, "analysis": 2, "video": 2, "ui": 3}


def imports(py: Path):
    tree = ast.parse(py.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:                                  # relative import: resolve against the file's package
                base = py.relative_to(PKG.parent).with_suffix("").parts[:-node.level]
                mod = ".".join(base + ((node.module,) if node.module else ()))
            else:
                mod = node.module or ""
            yield mod
        elif isinstance(node, ast.Import):
            for a in node.names:
                yield a.name


def test_layering():
    problems = []
    for py in PKG.rglob("*.py"):
        rel = py.relative_to(PKG).parts
        if len(rel) < 2:
            continue
        pkg = rel[0]
        for mod in imports(py):
            parts = mod.split(".")
            if parts[0] != "incucyte" or len(parts) < 2 or parts[1] not in LAYER or parts[1] == pkg:
                continue
            if LAYER[parts[1]] >= LAYER[pkg]:
                problems.append(f"{'/'.join(rel)} imports {mod} (layer {pkg} may not import {parts[1]})")
    assert not problems, "\n".join(problems)
