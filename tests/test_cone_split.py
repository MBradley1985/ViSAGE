"""A lightcone split into files by observed redshift, with an index that
opens them as one: every galaxy once, every value unchanged."""

from __future__ import annotations

import json

import h5py
import numpy as np

from visage.io import cone_split as cs


def _cone(path, n=50_000, seed=1):
    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.0, 0.6, n)) ** 1.0
    rng.shuffle(z)  # rows not in redshift order, as LightSAGE writes them
    with h5py.File(path, "w") as f:
        f.attrs["Survey"] = "test"
        f.create_dataset(
            "redshift_observed", data=z, compression="gzip", shuffle=True
        )
        f.create_dataset("ra", data=rng.uniform(174, 186, n))
        f.create_dataset("dec", data=rng.uniform(-3, 2, n))
        d = f.create_dataset(
            "StellarMass", data=rng.lognormal(0, 1, n).astype("f4")
        )
        d.attrs["Units"] = "1e10 Msun/h"
        f.create_dataset("SFHMassDisk", data=rng.random((n, 7)).astype("f4"))
        f.create_group("SageOutputHeader").attrs["hubble_h"] = 0.6774
    return z


def test_split_and_index(tmp_path):
    cone = tmp_path / "gama_G12.h5"
    z = _cone(cone)
    with h5py.File(cone, "r") as f:
        want = {
            k: f[k][()]
            for k in ("redshift_observed", "ra", "StellarMass", "SFHMassDisk")
        }
    pieces = cs.split(cone, gb=0.0005, growth=1.0, progress=lambda m: None)
    assert len(pieces) > 2
    # The whole cone is gone; the index has its name.
    index = tmp_path / "gama_G12.h5"
    assert index.is_file() and index.stat().st_size < 100_000

    edges, total = [], 0
    for p in pieces:
        with h5py.File(p, "r") as g:
            lo, hi = g.attrs["PieceRedshiftRange"]
            zz = g["redshift_observed"][()]
            assert zz.min() >= lo and (zz.max() < hi or p == pieces[-1])
            assert g["StellarMass"].attrs["Units"] == "1e10 Msun/h"
            assert g["SageOutputHeader"].attrs["hubble_h"] == 0.6774
            assert g["redshift_observed"].compression == "gzip"
            assert abs(lo * 100 - round(lo * 100)) < 1e-9  # boundaries at 0.01
            edges.append((lo, hi))
            total += len(zz)
    assert total == len(z)
    assert all(a[1] == b[0] for a, b in zip(edges, edges[1:], strict=False))

    # The index reads as the original cone, rows grouped by file.
    order = np.concatenate(
        [
            np.flatnonzero(
                (z >= lo) & ((z <= hi) if i == len(edges) - 1 else (z < hi))
            )
            for i, (lo, hi) in enumerate(edges)
        ]
    )
    with h5py.File(index, "r") as f:
        for k, v in want.items():
            np.testing.assert_array_equal(f[k][()], v[order])
        assert list(f.attrs["Pieces"]) == [p.name for p in pieces]
    listing = json.loads((tmp_path / "gama_G12_files.json").read_text())
    assert listing["galaxies"] == len(z)
    assert [x["file"] for x in listing["files"]] == [p.name for p in pieces]


def test_index_again_after_new_columns(tmp_path):
    cone = tmp_path / "c.h5"
    _cone(cone, n=20_000)
    pieces = cs.split(cone, gb=0.0005, growth=1.0, progress=lambda m: None)
    for p in pieces:  # photometry adds a column to each file
        with h5py.File(p, "a") as g:
            g["mag_obs_sdss_r"] = np.full(g["ra"].shape[0], 20.0, "f4")
    cs.index(cone)
    with h5py.File(cone, "r") as f:
        assert f["mag_obs_sdss_r"].shape == (20_000,)
        assert np.all(f["mag_obs_sdss_r"][()] == 20.0)


def test_a_small_cone_is_one_file(tmp_path):
    cone = tmp_path / "c.h5"
    _cone(cone, n=1000)
    pieces = cs.split(cone, gb=3.5, progress=lambda m: None)
    assert len(pieces) == 1
    assert pieces[0].name.startswith("c_z0.00-0.6")
