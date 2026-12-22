"""When a point-cloud layer rebuilds: once per change, and only if seen.

A snapshot change sets a layer's data, then its filter and focus masks,
each of which used to rebuild every point cloud; and a hidden layer was
rebuilt for nobody.  Layers built on `Redraw` rebuild once when a `hold()`
ends, and a hidden layer rebuilds when it is shown again.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np


def same_mask(a, b) -> bool:
    """Whether two keep-masks (None = keep all) show the same points."""
    if a is None or b is None:
        return a is b
    return a is b or (a.shape == b.shape and np.array_equal(a, b))


class Redraw:
    """Mixin for GalaxyLayer and HaloLayer: they set `_visible` and
    `_actors` and implement `_rebuild()`."""

    _hold = 0
    _pending = False

    @contextmanager
    def hold(self):
        """Rebuild at most once, when the outermost hold ends."""
        self._hold += 1
        try:
            yield
        finally:
            self._hold -= 1
            if not self._hold and self._pending:
                self._redraw()

    def _redraw(self) -> None:
        if self._hold or not self._visible:
            self._pending = True
            return
        self._pending = False
        self._rebuild()

    def set_colouring(self, color_mode, colormap: str | None = None) -> None:
        """Colour-by and its colormap together, in one rebuild."""
        with self.hold():
            if colormap is not None:
                self.colormap = colormap
            self.color_mode = color_mode

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        self._visible = bool(value)
        for actor in self._actors:
            actor.SetVisibility(self._visible)
        if self._visible and self._pending:
            self._redraw()
