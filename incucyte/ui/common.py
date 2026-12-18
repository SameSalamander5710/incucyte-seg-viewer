"""Small widget helpers shared by the UI modules."""
from __future__ import annotations

import ipywidgets as W

STYLE = {"description_width": "110px"}
WIDE = W.Layout(width="360px")


def slider(cls, desc, value, lo, hi, step, width="360px", **kw):
    """Slider that only fires when released (``continuous_update=False``)."""
    return cls(value=value, min=lo, max=hi, step=step, description=desc, continuous_update=False,
               style=STYLE, layout=W.Layout(width=width), **kw)


def set_opts(dd, options, prefer=None):
    """Set dropdown options and select ``prefer`` if available, else the first option
    (ipywidgets leaves the value as None when options are filled in after creation)."""
    values = [o[1] if isinstance(o, tuple) else o for o in options]
    dd.options = options
    dd.value = prefer if prefer in values else (values[0] if values else None)


def dropdown(desc, options=(), value=None, width="360px"):
    return W.Dropdown(options=list(options), value=value, description=desc, style=STYLE,
                      layout=W.Layout(width=width))


def show(widget, visible: bool):
    widget.layout.display = "" if visible else "none"
