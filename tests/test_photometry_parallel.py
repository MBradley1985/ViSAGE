"""Photometry in worker processes: the cone split into chunks, and the SSP
grids kept on disk so no worker rebuilds them."""

from __future__ import annotations

import numpy as np

from visage.sed import photometry as ph
from visage.sed import ssp_grid


def test_chunks_cover_every_row_once():
    rng = np.random.default_rng(3)
    snaps = rng.integers(40, 64, 50_000)
    chunks = ph._chunks(snaps, 6)
    rows = np.concatenate(chunks)
    assert len(rows) == len(snaps) and len(np.unique(rows)) == len(snaps)
    for c in chunks:
        assert np.all(np.diff(c) > 0)  # sorted, as compute_photometry wants
        assert len(np.unique(snaps[c])) == 1  # one shell each
    assert len(chunks[0]) >= len(chunks[-1])  # biggest first


def test_grid_settings_follow_the_dust_model():
    cf = ph._grid_settings(dict(dust_model="charlot_fall"))
    assert len(cf) == len(ssp_grid.METALLICITY_NODES)
    assert not any(args[1] for args in cf)  # bare SSPs: dust applied later
    calz = ph._grid_settings(dict(dust=True))
    assert all(args[1] for args in calz)
    solar = ph._grid_settings(dict(use_metallicity=False))
    assert [a[0] for a in solar] == [0.0]


def test_grid_cache_round_trips_exactly(tmp_path, monkeypatch):
    monkeypatch.setenv("VISAGE_CACHE", str(tmp_path))
    wave, ages, cum = np.linspace(1e3, 1e4, 7), np.arange(5.0), np.ones((5, 7))
    ssp_grid._save("abc", wave, ages, cum)
    got = ssp_grid._load("abc")
    for a, b in zip(got, (wave, ages, cum), strict=True):
        np.testing.assert_array_equal(a, b)
    assert ssp_grid._load("missing") is None
    base = dict(logzsol=0.0, dust_type=0, imf_type=1)
    k1 = ssp_grid._cache_key(base, ("mist", "miles"))
    assert k1 == ssp_grid._cache_key(dict(base), ("mist", "miles"))
    assert k1 != ssp_grid._cache_key(
        base | {"logzsol": -0.4}, ("mist", "miles")
    )
    assert k1 != ssp_grid._cache_key(base, ("padova", "miles"))
