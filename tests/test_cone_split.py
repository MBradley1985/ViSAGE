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


def _release_cone(path, n=20_000, seed=2):
    """A cone as LightSAGE + photometry leave it: doubles, histories,
    headers; and the SAGE26 rank file it came from."""
    rng = np.random.default_rng(seed)
    sage = path.parent / "sage"
    sage.mkdir()
    with h5py.File(sage / "model_0.hdf5", "w") as f:
        g = f.create_group("Snap_49")
        d = g.create_dataset("StellarMass", data=np.ones(3, "f4"))
        d.attrs["Units"], d.attrs["Description"] = (
            "1.0e10 Msun/h",
            "Mass of stars.",
        )
        g.create_dataset("Len", data=np.ones(3, "i4"))
    snap = rng.integers(45, 50, n)
    with h5py.File(path, "w") as f:
        f.create_dataset("redshift_observed", data=rng.uniform(0, 0.6, n))
        f.create_dataset("redshift_cosmological", data=rng.uniform(0, 0.6, n))
        f.create_dataset("ra", data=rng.uniform(174, 186, n))
        f.create_dataset("dec", data=rng.uniform(-3, 2, n))
        f.create_dataset("SnapNum", data=snap.astype("i8"))
        f.create_dataset("Type", data=(rng.random(n) < 0.3).astype("i8"))
        f.create_dataset("Len", data=rng.integers(5, 5000, n).astype("i8"))
        f.create_dataset("StellarMass", data=rng.lognormal(-2, 1, n))  # f8
        f.create_dataset("GalaxyIndex", data=np.arange(n, dtype="i8"))
        f.create_dataset("SFHMassDisk", data=rng.random((n, 50)))
        f.create_dataset("MHMetalsDisk", data=rng.random((n, 50)))
        m = f.create_dataset(
            "mag_obs_sdss_r", data=rng.uniform(15, 25, n).astype("f4")
        )
        m.attrs["Units"] = "AB mag"
        m.attrs["Description"] = "Observed-frame apparent AB magnitude"
        h = f.create_group("SageOutputHeader")
        h.create_group("Simulation").attrs.update(
            dict(
                hubble_h=0.6774,
                omega_matter=0.3089,
                omega_lambda=0.6911,
                box_size=100.0,
                particle_mass=0.0327,
                SimulationDir=np.bytes_(b"input/microuchuu/trees"),
            )
        )
        h.create_group("Misc").attrs.update(
            dict(
                sage26_version=np.bytes_(b"1.1.2"),
                git_SHA_reference=np.bytes_(b"abc123"),
            )
        )
        f.create_group("LightconeOutputHeader").attrs.update(
            dict(
                ramin=174.0,
                ramax=186.0,
                decmin=-3.0,
                decmax=2.0,
                zmin=0.0,
                zmax=0.6,
                unique=0,
            )
        )
        f.create_group("PhotometryHeader").attrs["IMF"] = "Chabrier 2003"
    return sage


def test_release_finish(tmp_path):
    from astropy.io import fits

    from visage.io import cone_release as rel

    cone = tmp_path / "g12.h5"
    sage = _release_cone(cone)
    with h5py.File(cone, "r") as f:
        want_sfh = f["SFHMassDisk"][()]
        want_m = f["StellarMass"][()]
    pieces = cs.split(
        cone, gb=0.002, growth=1.0, progress=lambda m: None, sage_dir=sage
    )
    assert len(pieces) > 1
    with h5py.File(
        pieces[0], "r"
    ) as g:  # SAGE26's type and labels at the split
        assert g["StellarMass"].dtype == np.float32
        assert (
            rel._text(g["StellarMass"].attrs["Description"])
            == "Mass of stars."
        )
        assert g["ra"].dtype == np.float64  # LightSAGE's own: unchanged
    sums = rel.finish(pieces, sage, workers=1, progress=lambda m: None)
    index = cs.index(tmp_path / "g12.h5", pieces, sums)
    for p in pieces:
        with h5py.File(p, "r") as g:
            assert not any(rel.is_history(k) for k in g)
            hdr = g["ReleaseHeader"]
            assert hdr.attrs["hubble_h"] == 0.6774
            assert abs(hdr.attrs["Area_deg2"] - 59.9) < 0.5
            assert "no -5 log h" in hdr.attrs["Magnitudes"]
            assert (
                "Ishiyama" in hdr.attrs["Cite"]
                and "arXiv" not in hdr.attrs["Cite"]
            )
            assert (
                hdr["CompletenessMassLimit"].shape[0] == 5
            )  # snapshots 45-49
        with h5py.File(rel.histories_path(p), "r") as h:
            assert h["SFHMassDisk"].shape[1] == 50 and "ReleaseHeader" in h
        with fits.open(p.with_suffix(".fits")) as hl:
            cols = hl["GALAXIES"].columns
            i = cols.names.index("StellarMass")
            assert not cols[i].unit  # h has no FITS form (it would read hours)
            hdr = hl["GALAXIES"].header
            assert hdr[f"TCOMM{i + 1}"].startswith(
                "[1.0e10 Msun/h] Mass of stars"
            )
            j = cols.names.index("mag_obs_sdss_r")
            assert cols[j].unit == "mag"
            assert "SFHMassDisk" not in cols.names
            assert hl[0].header["hubble_h"] == 0.6774
            assert "COMPLETENESS" in hl
    # The index still opens every column, histories too, values unchanged.
    with h5py.File(index, "r") as f:
        got_sfh, got_m = f["SFHMassDisk"][()], f["StellarMass"][()]
    order = np.argsort(want_m)
    assert np.allclose(np.sort(got_m), want_m[order].astype("f4"))
    assert np.allclose(np.sort(got_sfh.sum(1)), np.sort(want_sfh.sum(1)))
    listing = json.loads((tmp_path / "g12_files.json").read_text())
    e = listing["files"][0]
    assert len(e["sha256"]) == 64 and len(e["fits"]["sha256"]) == 64
    assert e["histories"]["sha256"] == rel.sha256(
        rel.histories_path(pieces[0])
    )
    # Again: nothing to move, the same answer.
    again = rel.finish(pieces, sage, workers=1, progress=lambda m: None)
    assert again[pieces[0].name] and set(again) == set(sums)
