"""A layer rebuilds once per change, and only when it is shown."""

import numpy as np

from visage.scene.redraw import Redraw, same_mask


class Layer(Redraw):
    def __init__(self, visible=True):
        self._visible = visible
        self._actors = []
        self._colormap = "viridis"
        self._color_mode = "mass"
        self.rebuilds = 0

    @property
    def colormap(self):
        return self._colormap

    @colormap.setter
    def colormap(self, value):
        if value != self._colormap:
            self._colormap = value
            self._redraw()

    @property
    def color_mode(self):
        return self._color_mode

    @color_mode.setter
    def color_mode(self, value):
        if value != self._color_mode:
            self._color_mode = value
            self._redraw()

    def _rebuild(self):
        self.rebuilds += 1


def test_held_changes_rebuild_once():
    layer = Layer()
    with layer.hold():
        layer._redraw()  # new data
        with layer.hold():  # nested: still one
            layer._redraw()  # a filter mask
        layer._redraw()  # a focus mask
        assert layer.rebuilds == 0
    assert layer.rebuilds == 1
    with layer.hold():
        pass  # nothing changed: nothing rebuilt
    assert layer.rebuilds == 1


def test_hidden_layer_rebuilds_when_shown():
    layer = Layer(visible=False)
    layer._redraw()
    layer._redraw()
    assert layer.rebuilds == 0
    layer.visible = True
    assert layer.rebuilds == 1
    layer.visible = True  # nothing pending
    assert layer.rebuilds == 1


def test_colour_and_colormap_together_rebuild_once():
    layer = Layer()
    layer.set_colouring("ssfr", "RdYlBu")
    assert layer.rebuilds == 1
    layer.set_colouring("ssfr", "RdYlBu")  # no change
    assert layer.rebuilds == 1


def test_same_mask():
    a = np.array([True, False, True])
    assert same_mask(None, None)
    assert not same_mask(a, None) and not same_mask(None, a)
    assert same_mask(a, a.copy())
    assert not same_mask(a, ~a)
    assert not same_mask(a, np.ones(4, bool))
