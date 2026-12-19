"""Catalogue export: written a chunk of rows at a time (bounded memory),
with the same files whatever the chunk size, and the values as stored."""

from __future__ import annotations

import filecmp

import h5py
import numpy as np
import pytest

from visage.utils import catalogue


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("cat")
    rng = np.random.default_rng(3)
    for rank, n in enumerate((400, 300)):
        with h5py.File(d / f"model_{rank}.hdf5", "w") as f:
            f.create_group("Header/Misc").attrs["num_cores"] = 2
            g = f.create_group("Snap_5")
            for k in ("Posx", "Posy", "Posz", "StellarMass"):
                g[k] = rng.random(n, dtype=np.float32)
            g["Type"] = rng.integers(0, 2, n).astype(np.int32)
            g["GalaxyIndex"] = np.arange(n, dtype=np.int64) + 1000 * rank
            g["SFHMassDisk"] = rng.random((n, 6), dtype=np.float32)
    return d / "model_0.hdf5"


@pytest.fixture(autouse=True)
def _fixed_metadata(monkeypatch):
    monkeypatch.setattr(
        catalogue, "_build_metadata", lambda **k: {"exported": "fixed"}
    )


@pytest.mark.parametrize(
    "fmt,ext",
    [("csv", "csv"), ("txt", "txt"), ("fits", "fits"), ("hdf5", "h5")],
)
def test_chunks_give_the_same_file(run, tmp_path, monkeypatch, fmt, ext):
    rows = np.random.default_rng(4).permutation(700)[:500]  # any order
    whole = tmp_path / f"whole.{ext}"
    catalogue.write_catalogue(run, 5, "z=0", rows, whole, fmt)
    monkeypatch.setattr(catalogue, "_CHUNK_BYTES", 200)  # a few rows each
    seen = []
    pieces = tmp_path / f"pieces.{ext}"
    catalogue.write_catalogue(
        run, 5, "z=0", rows, pieces, fmt, progress=lambda d, n: seen.append(d)
    )
    assert len(seen) > 10 and seen[-1] == 500
    if fmt == "hdf5":
        with h5py.File(whole) as a, h5py.File(pieces) as b:
            for k in a["Galaxies"]:
                np.testing.assert_array_equal(
                    a["Galaxies"][k], b["Galaxies"][k]
                )
    else:
        assert filecmp.cmp(whole, pieces, shallow=False)


def test_values_are_the_stored_rows(run, tmp_path):
    rows = np.array([650, 3, 399, 400, 0])  # across both rank files
    out = tmp_path / "c.h5"
    catalogue.write_catalogue(run, 5, "z=0", rows, out, "hdf5")
    stored = {}
    for rank in (0, 1):
        with h5py.File(run.with_name(f"model_{rank}.hdf5")) as f:
            for k in ("GalaxyIndex", "SFHMassDisk"):
                stored.setdefault(k, []).append(f["Snap_5"][k][()])
    with h5py.File(out) as f:
        for k, parts in stored.items():
            np.testing.assert_array_equal(
                f["Galaxies"][k], np.concatenate(parts)[rows]
            )


def test_fits_reads_back(run, tmp_path):
    from astropy.io import fits

    rows = np.arange(700)[::7]
    out = tmp_path / "c.fits"
    catalogue.write_catalogue(run, 5, "z=0", rows, out, "fits")
    with fits.open(out) as hdul:
        t = hdul["GALAXIES"].data
        assert len(t) == len(rows)
        ids = np.concatenate([np.arange(400), np.arange(300) + 1000])[rows]
        np.testing.assert_array_equal(t["GalaxyIndex"], ids)
        assert "SFHMassDisk" not in t.names  # 2-D: HDF5 only, as before


def test_hdf5_export_compression_is_a_choice(run, tmp_path):
    rows = np.array([650, 3, 399, 400, 0])
    on, off = tmp_path / "on.h5", tmp_path / "off.h5"
    catalogue.write_catalogue(run, 5, "z=0", rows, on, "hdf5")
    catalogue.write_catalogue(run, 5, "z=0", rows, off, "hdf5", compress=False)
    with h5py.File(on) as a, h5py.File(off) as b:
        assert a["Galaxies/GalaxyIndex"].compression == "gzip"
        assert b["Galaxies/GalaxyIndex"].compression is None
        np.testing.assert_array_equal(
            a["Galaxies/SFHMassDisk"], b["Galaxies/SFHMassDisk"]
        )
