"""SAGE26's SED files (MentariSEDOn): <name>_sed_<task>.hdf5 beside each
rank file -- told apart from rank files, and read for a box's magnitudes."""

from __future__ import annotations

import h5py
import numpy as np

from visage.io import sage_files as sf


def _run(tmp_path, ranks=2, sed=True):
    for r in range(ranks):
        with h5py.File(tmp_path / f"model_{r}.hdf5", "w") as f:
            f.create_dataset("Snap_63/GalaxyIndex", data=np.arange(3) + 10 * r)
            f.create_group("Header/Misc").attrs["num_cores"] = ranks
        if sed:
            with h5py.File(tmp_path / f"model_sed_{r}.hdf5", "w") as f:
                g = f.create_group("Snap_63")
                g["GalaxyIndex"] = np.arange(3) + 10 * r
                g["Mag_Sdss_r"] = (np.arange(3) - 20.0 - r).astype(np.float32)
                g["Mag_TwoMass_Ks"] = np.full(3, -22.0, np.float32)
                g["Wavelength"] = np.linspace(100, 1e6, 7)
    return tmp_path / "model_0.hdf5"


def test_sed_and_histories_files_are_not_rank_files(tmp_path):
    first = _run(tmp_path)
    # Mentari's histories file, left while it runs or after it failed.
    with h5py.File(tmp_path / "model_histories_0.hdf5", "w") as f:
        f.create_dataset("Snap_63/MHMetalsDisk", data=np.zeros((3, 64)))
    assert sf.is_side_file(tmp_path / "model_sed_0.hdf5")
    assert sf.is_side_file(tmp_path / "model_histories_0.hdf5")
    assert not sf.is_side_file(first)
    assert sf.first_files(tmp_path) == [first]
    assert sf.sed_file(first) == tmp_path / "model_sed_0.hdf5"
    assert sf.galaxy_files(first) == [first, tmp_path / "model_1.hdf5"]


def test_a_box_gets_sage26s_magnitudes(tmp_path):
    from visage.io.galaxy_reader import box_sed_mags

    first = _run(tmp_path)
    rows = np.array([1, 4, 5])  # rank 0's second; rank 1's second, third
    mags = box_sed_mags(first, 63, rows)
    np.testing.assert_array_equal(mags["mag_rest_sdss_r"], [-19, -20, -19])
    assert set(mags) == {"mag_rest_sdss_r", "mag_rest_2mass_ks"}


def test_no_sed_files_no_magnitudes(tmp_path):
    from visage.io.galaxy_reader import box_sed_mags

    first = _run(tmp_path, sed=False)
    assert box_sed_mags(first, 63, np.arange(2)) == {}
    assert sf.sed_file(first) is None


def test_a_box_gets_sage26s_dust(tmp_path):
    from visage.io.galaxy_reader import box_sed

    first = _run(tmp_path)
    with h5py.File(tmp_path / "model_sed_1.hdf5", "a") as f:
        f["Snap_63/TauV_ISM"] = np.array([0.1, 0.2, 0.3], np.float32)
    with h5py.File(tmp_path / "model_sed_0.hdf5", "a") as f:
        f["Snap_63/TauV_ISM"] = np.array([0.4, 0.5, 0.6], np.float32)
    mags, other = box_sed(first, 63, np.array([0, 5]))
    np.testing.assert_allclose(other["TauV_ISM"], [0.4, 0.3])
    assert "mag_rest_sdss_r" in mags


def test_a_box_galaxys_spectrum_is_sage26s(tmp_path):
    from visage.sed.photometry import L_SUN_ERG_S
    from visage.sed.spectrum import box_spectrum, has_box_spectra, plot_png

    first = _run(tmp_path)
    wave = np.geomspace(912.0, 1e6, 7)
    for r in range(2):
        with h5py.File(tmp_path / f"model_{r}.hdf5", "a") as f:
            f["Header/Simulation"] = h5py.Empty("f")
            f["Header/Simulation"].attrs["hubble_h"] = 0.7
            g = f["Snap_63"]
            g["StellarMass"] = np.full(3, 1.0, np.float32)
        with h5py.File(tmp_path / f"model_sed_{r}.hdf5", "a") as f:
            g = f["Snap_63"]
            del g["Wavelength"]
            g["Wavelength"] = wave
            spec = np.outer(np.arange(3) + 1.0 + 10 * r, np.ones(7))
            g["Spectrum"] = spec.astype(np.float32)
            g["SpectrumYoung"] = (0.25 * spec).astype(np.float32)
            g["SpectrumOld"] = (1.0 * spec).astype(np.float32)
    assert has_box_spectra(first, 63)
    s = box_spectrum(first, 63, 4, "x")  # rank 1's second galaxy
    to_nu = wave**2 / 2.99792458e18
    np.testing.assert_allclose(s.lnu["observed"], 12.0 * to_nu)
    np.testing.assert_allclose(s.lnu["intrinsic"], 1.25 * 12.0 * to_nu)
    assert s.rest and s.mags["sdss_r"] == -20.0
    want = 12.0 * to_nu * L_SUN_ERG_S / (4 * np.pi * (10 * 3.0857e18) ** 2)
    np.testing.assert_allclose(s.fnu_ujy(), want * 1e29, rtol=1e-4)
    assert plot_png(s)[:4] == b"\x89PNG"


def test_a_box_galaxys_young_and_old_colours(tmp_path):
    from visage.sed.spectrum import galaxy_young_old

    first = _run(tmp_path)
    wave = np.geomspace(912.0, 3e4, 400)
    for r in range(2):
        with h5py.File(tmp_path / f"model_sed_{r}.hdf5", "a") as f:
            g = f["Snap_63"]
            del g["Wavelength"]
            g["Wavelength"] = wave
            blue = np.outer(np.ones(3), (wave / 5000.0) ** -3.0)  # L_lambda
            red = np.outer(np.ones(3), (wave / 5000.0) ** 1.0)
            g["SpectrumYoung"] = blue.astype(np.float32)
            g["SpectrumOld"] = red.astype(np.float32)
    young, old = galaxy_young_old(first, 4, snap_num=63)
    assert young[1] > 1 > young[0]  # blue: more B, less I than V
    assert old[0] > 1 > old[1]
    assert galaxy_young_old(first, 4, snap_num=62) == ((), ())


def test_box_sed_columns_are_read_only_when_used(tmp_path):
    from visage.io.galaxy_reader import box_sed

    first = _run(tmp_path)
    mags, _ = box_sed(first, 63, np.array([1, 4, 5]))
    col = mags["mag_rest_sdss_r"]
    assert not col.loaded
    assert col[1] == -20.0 and not col.loaded  # one row: read alone
    np.testing.assert_array_equal(np.asarray(col), [-19, -20, -19])
    assert col.loaded
    shared: dict = {}
    a = col.subset(np.array([True, False, True]), shared)
    b = mags["mag_rest_2mass_ks"].subset(np.array([True, False, True]), shared)
    assert a.rows is b.rows  # one copy of the rows for every column
    np.testing.assert_array_equal(np.asarray(a), [-19, -19])
    assert not b.loaded and len(b) == 2
    # As an array in expressions: arithmetic, comparisons, ufuncs.
    np.testing.assert_array_equal(col - col, [0, 0, 0])
    np.testing.assert_array_equal(col > -19.5, [True, False, True])
    assert np.isfinite(col).all()


def test_box_sed_rows_fetched_together_read_the_same(tmp_path):
    """A group's rows fetched in one visit (before an HD build) give what
    reading them one by one gives, without reading the columns whole."""
    from visage.io.galaxy_reader import box_sed
    from visage.io.sed_columns import fetch

    for ranks in (1, 2):
        run = tmp_path / f"r{ranks}"
        run.mkdir()
        first = _run(run, ranks=ranks)
        rows = np.array([2, 0, 1] if ranks == 1 else [1, 4, 5, 3])
        mags, _ = box_sed(first, 63, rows)
        one = {
            k: [float(c[i]) for i in range(len(rows))] for k, c in mags.items()
        }
        mags, _ = box_sed(first, 63, rows)
        fetch(mags.values(), [2, 0, 1])
        for k, c in mags.items():
            assert [float(c[i]) for i in range(len(rows))] == one[k]
            assert not c.loaded and c._some


def test_a_box_galaxys_card_has_sage26s_colour(tmp_path):
    from types import SimpleNamespace

    from visage.io.galaxy_reader import box_sed
    from visage.utils.galaxy_info import box_light_summary

    first = _run(tmp_path)
    with h5py.File(tmp_path / "model_sed_0.hdf5", "a") as f:
        f["Snap_63/Mag_Sdss_g"] = np.array([-19.3, -19.4, -19.5], np.float32)
        f["Snap_63/TauV_ISM"] = np.array([0.5, 0.0, 0.1], np.float32)
    with h5py.File(tmp_path / "model_sed_1.hdf5", "a") as f:
        f["Snap_63/Mag_Sdss_g"] = np.zeros(3, np.float32)
        f["Snap_63/TauV_ISM"] = np.zeros(3, np.float32)
    mags, other = box_sed(first, 63, np.arange(6))
    rows = dict(
        box_light_summary(SimpleNamespace(sed_mags=mags, sage_sed=other), 0)
    )
    assert rows["M_r"] == "-20.00 AB"
    assert rows["g − r (rest)"] == "0.70"
    assert rows["A_V (dust)"].startswith("0.54")
    empty = SimpleNamespace(sed_mags={}, sage_sed={})
    assert box_light_summary(empty, 0) == []


def test_colour_by_g_minus_r_uses_sage26s_magnitudes():
    from types import SimpleNamespace

    from visage.scene.galaxy_layer import GalaxyLayer

    g = np.array([-19.0, -20.3, -20.0, np.nan], np.float32)
    r = np.array([-19.0, -21.0, -20.45, -20.0], np.float32)
    snap = SimpleNamespace(
        count=4, sed_mags={"mag_rest_sdss_g": g, "mag_rest_sdss_r": r}
    )
    layer = SimpleNamespace(_color_mode="colour_gr")
    v = GalaxyLayer._compute_colors(layer, snap)
    # g − r of 0, 0.7, 0.45 over 0-0.9; no colour drawn at the bottom.
    np.testing.assert_allclose(v, [0.0, 0.7 / 0.9, 0.5, 0.0], atol=1e-6)
    no_u = SimpleNamespace(_color_mode="colour_ur")
    assert not GalaxyLayer._compute_colors(no_u, snap).any()
