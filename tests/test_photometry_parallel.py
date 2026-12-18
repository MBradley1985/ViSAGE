"""Photometry in worker processes: the cone split into chunks, the same
numbers as one process."""

from __future__ import annotations

import numpy as np

from visage.sed import photometry as ph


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


def test_workers_give_the_serial_numbers(tmp_path, monkeypatch):
    from test_sed_photometry import make_cone

    monkeypatch.setattr(ph, "CHUNK_MIN", 50)
    path, _, _ = make_cone(tmp_path, n=300)
    kw = dict(bands=("sdss_g", "sdss_r"), lines=True)
    one = ph.compute_photometry(path, **kw)
    many = ph.compute_photometry_parallel(path, workers=2, **kw)
    for k, v in one.items():
        if not k.startswith("_"):
            np.testing.assert_array_equal(many[k], v)
