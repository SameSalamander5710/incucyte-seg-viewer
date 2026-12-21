"""Mouse interaction on an image: click points and a draggable rectangle (matplotlib + ipympl).

``ImagePicker`` owns ONE figure that is shown as a widget (needs the ipympl backend: put ``%matplotlib widget`` at the top
of the notebook). Without ipympl it still works programmatically (``click``, ``set_rectangle``) and ``widget`` shows a hint,
so the numeric fields of a tool keep working.

Coordinates are image pixels: x to the right, y downwards, (0, 0) = centre of the top-left pixel.
"""
from __future__ import annotations

from typing import Callable

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np

HINT = ("<span style='color:#b00'>Mouse selection needs the interactive matplotlib backend: run <code>%matplotlib widget</code> "
        "at the top of the notebook (package <code>ipympl</code>). The number fields still work.</span>")


class ImagePicker:
    def __init__(self, figsize=(7.0, 5.2)):
        with plt.ioff():
            self.fig, self.ax = plt.subplots(figsize=figsize)
        self.ax.set_axis_off()
        self.fig.subplots_adjust(0, 0, 1, 1)
        canvas = self.fig.canvas
        self.interactive = isinstance(canvas, W.DOMWidget)
        if self.interactive:
            for attr, val in (("toolbar_visible", False), ("header_visible", False), ("footer_visible", False),
                              ("resizable", False)):
                if hasattr(canvas, attr):
                    setattr(canvas, attr, val)
        self.widget = canvas if self.interactive else W.HTML(HINT)
        self._img = None
        self._shape = None
        self._marks: dict = {}
        self._click_cb: Callable | None = None
        self._rect_cb: Callable | None = None
        self.selector = None
        self._silent = False
        self._cid = self.fig.canvas.mpl_connect("button_press_event", self._on_press)

    # -------------------------------------------------------------------- image / view
    def set_image(self, arr: np.ndarray, vmin: float | None = None, vmax: float | None = None, cmap: str = "gray"):
        arr = np.asarray(arr)
        self._shape = arr.shape[:2]
        if self._img is None:
            self._img = self.ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        else:
            self._img.set_data(arr)
            self._img.set_extent((-0.5, arr.shape[1] - 0.5, arr.shape[0] - 0.5, -0.5))
            if arr.ndim == 2:
                self._img.set_clim(vmin, vmax)
        self.set_view(None)
        self.redraw()

    def set_view(self, view: tuple | None):
        """``view=(x0, x1, y0, y1)`` in pixels, or None for the whole image."""
        if self._shape is None:
            return
        h, w = self._shape
        x0, x1, y0, y1 = view if view else (-0.5, w - 0.5, h - 0.5, -0.5)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(max(y0, y1), min(y0, y1))
        self.redraw()

    def redraw(self):
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------------ clicks
    def on_click(self, callback: Callable[[float, float], None] | None):
        """``callback(x, y)`` in image pixels for every left click inside the image."""
        self._click_cb = callback

    def _on_press(self, event):
        if event.inaxes is not self.ax or event.button != 1 or event.xdata is None:
            return
        if self.selector is not None and self.selector.active:
            return                                                   # the rectangle tool owns the mouse
        self.click(event.xdata, event.ydata)

    def click(self, x: float, y: float):
        """Same as a mouse click at image position (x, y) (used by the mouse handler and by tests)."""
        if self._click_cb:
            self._click_cb(float(x), float(y))

    def mark(self, name: str, x: float | None, y: float | None, marker: str = "+", color: str = "#ff3b30", size: float = 18,
             lw: float = 1.6, label: str | None = None):
        """Show (or move) a marker; ``x=None`` removes it."""
        m = self._marks.get(name)
        if x is None:
            if m is not None:
                m.remove()
                del self._marks[name]
        elif m is None:
            self._marks[name], = self.ax.plot([x], [y], marker=marker, color=color, ms=size, mew=lw, ls="none", label=label)
        else:
            m.set_data([x], [y])
        self.redraw()

    # --------------------------------------------------------------------- rectangle
    def enable_rectangle(self, on_select: Callable[[float, float, float, float], None], color: str = "#00e5ff"):
        """Draggable/resizable rectangle; ``on_select(x0, x1, y0, y1)`` in image pixels after each change."""
        from matplotlib.widgets import RectangleSelector
        self._rect_cb = on_select
        self.selector = RectangleSelector(self.ax, self._on_rect, useblit=False, button=[1], interactive=True,
                                          minspanx=3, minspany=3, spancoords="pixels",
                                          props=dict(facecolor=color, edgecolor=color, alpha=0.2, fill=True),
                                          handle_props=dict(markeredgecolor=color, markerfacecolor="white"))
        self.selector.set_active(True)

    def _on_rect(self, press, release):
        if self._silent or self._rect_cb is None or self.selector is None:
            return
        x0, x1, y0, y1 = self.selector.extents
        self._rect_cb(min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))

    def set_rectangle(self, x0: float, x1: float, y0: float, y1: float):
        """Move the rectangle from code (no callback)."""
        if self.selector is None:
            return
        self._silent = True
        try:
            self.selector.extents = (x0, x1, y0, y1)
            self.selector.set_visible(True)
        finally:
            self._silent = False
        self.redraw()

    def hide_rectangle(self):
        if self.selector is not None:
            self.selector.set_visible(False)
            self.selector.clear()
            self.redraw()


def rect_to_margins(extents, shape) -> tuple[int, int, int, int]:
    """Rectangle ``(x0, x1, y0, y1)`` in image pixels -> margins to cut ``(left, right, top, bottom)``."""
    h, w = shape[:2]
    x0, x1, y0, y1 = extents
    left, right = int(round(x0 + 0.5)), int(round(w - (x1 + 0.5)))
    top, bottom = int(round(y0 + 0.5)), int(round(h - (y1 + 0.5)))
    return max(left, 0), max(right, 0), max(top, 0), max(bottom, 0)


def margins_to_rect(margins, shape) -> tuple[float, float, float, float]:
    """Margins ``(left, right, top, bottom)`` -> rectangle ``(x0, x1, y0, y1)`` in image pixels."""
    h, w = shape[:2]
    l, r, t, b = margins
    return l - 0.5, w - r - 0.5, t - 0.5, h - b - 0.5
