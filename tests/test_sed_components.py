"""Intracluster light (visage/sed/components.py)."""

from __future__ import annotations

import numpy as np
import pytest

from visage.sed import components as cp
from visage.sed import mock_image as mi


def test_nfw_integrates_to_one_inside_the_virial_radius():
    x = np.linspace(1e-4, 1, 20000)
    s = mi.nfw_projected(x, 6.0)
    assert np.trapezoid(2 * np.pi * x * s, x) == pytest.approx(1, abs=0.01)
    assert mi.nfw_projected(np.array([1.2]), 6.0)[0] == 0


def test_missing_concentration_uses_the_mass_relation():
    c = mi._concentration(np.array([0.0, 7.0]), np.array([2e12, 2e12]))
    assert c[0] == pytest.approx(5.71) and c[1] == 7


def test_ics_grid_matches_each_galaxys_own_integral():
    """The intracluster light from the templates' redshift grid agrees
    with integrating each galaxy's spectrum (within 0.003 mag)."""
    import numpy as np

    from visage.sed import components as c

    rng = np.random.default_rng(3)
    n = 60
    formed = 10 ** rng.uniform(7, 11, n)
    _, ages, zs, _ = c.stellar_table()  # BC03, as Mentari has it
    iz = rng.integers(0, len(zs), n)
    ia = rng.integers(0, len(ages), n)
    z = rng.uniform(0.005, 1.2, n)
    d_l = 10 ** rng.uniform(26, 28.5, n)  # cm
    bands = ("galex_fuv", "sdss_r", "kids_i")
    exact = c._ics_mags(formed, iz, ia, z, d_l, bands)
    grid = c._ics_mags_grid(formed, iz, ia, z, d_l, bands)
    assert (np.isfinite(exact) == np.isfinite(grid)).all()
    ok = np.isfinite(exact)
    assert np.abs(exact - grid)[ok].max() < 0.003
