"""ViSAGE's use of SAGE26's black-hole and star-formation-history fields."""

from __future__ import annotations

import numpy as np
import pytest


def test_bulge_history_is_topped_up_only_when_short():
    from visage.hd.adapter import _bulge_history

    disk = np.array([1.0, 2.0, 3.0])
    old = np.stack([disk, np.zeros(3)])  # older SAGE26: bulge history empty
    fixed = _bulge_history(old, bulge_raw=3.0)
    assert fixed[1].sum() == pytest.approx(3.0)
    assert fixed.sum() == pytest.approx(old.sum())  # nothing lost
    # The disk's age mix: the moved stars have its shape.
    np.testing.assert_allclose(fixed[1] / fixed[1].sum(), disk / disk.sum())
    # A fixed SAGE26 history already sums to BulgeMass: left alone.
    new = np.stack([disk, np.array([0.5, 1.0, 1.5])])
    np.testing.assert_array_equal(_bulge_history(new, bulge_raw=3.0), new)


def test_a_newborn_black_hole_draws_no_quasar():
    """SAGE26's black holes start at zero: a dwarf's first event 'accretes'
    a tiny black hole whole; nothing an observer would see."""
    from test_hd_galaxy import _disk

    from visage.hd.model import recipe_from_sage
    import dataclasses

    g = dataclasses.replace(_disk(), dt_myr=263.0)  # (a snapshot's step)
    assert (
        recipe_from_sage(dataclasses.replace(g, qso_accretion=50.0)).agn == 0
    )
    assert recipe_from_sage(dataclasses.replace(g, qso_accretion=1e7)).agn > 0
