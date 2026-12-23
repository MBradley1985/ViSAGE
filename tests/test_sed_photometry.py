"""Photometry from SAGE26's own light (visage/sed/photometry.py): SAGE26's
Mentari spectra (MentariSEDOn, MentariOutput 2), carried into a cone by
LightSAGE, observed through the filters at each galaxy's redshift."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from visage.sed import photometry as ph
from visage.sed.cosmology import MPC_TO_CM

C_ANG = 2.99792458e18
H = 0.7


def make_cone(tmp_path, n=40, l_nu=1e20, z=0.05, snap=60, young=False):
    """A cone of `n` galaxies whose spectrum is flat in L_nu (L_sun/Hz),
    and the SAGE26 output folder its header points to (model_0.hdf5 and
    the SED file beside it, holding the spectral grid)."""
    sage = tmp_path / "sage"
    sage.mkdir()
    wave = np.geomspace(500.0, 3e6, 3000)
    with h5py.File(sage / "model_0.hdf5", "w") as f:
        f.create_dataset(f"Snap_{snap}/GalaxyIndex", data=np.arange(n))
    with h5py.File(sage / "model_sed_0.hdf5", "w") as f:
        f.create_dataset(f"Snap_{snap}/Wavelength", data=wave)
        f["Header"] = h5py.Empty("f")
        f["Header"].attrs["MentariCommit"] = "abc123"
        f["Header"].attrs["DustFrom"] = "ColdDust"
    path = tmp_path / "cone.h5"
    spec = np.full((n, len(wave)), l_nu) * C_ANG / wave**2  # L_lambda
    d_c = 200.0  # Mpc/h, comoving
    with h5py.File(path, "w") as f:
        f["StellarMass"] = np.full(n, 1.0)  # 1e10 Msun/h
        f["BulgeMass"] = np.full(n, 0.2)
        f["SnapNum"] = np.full(n, snap, np.int32)
        f["redshift_cosmological"] = np.full(n, z)
        f["redshift_observed"] = np.full(n, z)
        f["distance"] = np.full(n, d_c)
        f["SfrDisk"] = np.full(n, 1.0)
        f["SfrBulge"] = np.zeros(n)
        f["ColdGas"] = np.full(n, 0.5)
        f["MetalsColdGas"] = np.full(n, 0.01)
        f["TauV_ISM"] = np.linspace(0.0, 1.0, n).astype(np.float32)
        f["TauV_BC"] = np.zeros(n, np.float32)
        f["EtaISM"] = np.full(n, -0.7, np.float32)
        f["Spectrum"] = spec.astype(np.float32)
        if young:
            f["SpectrumYoung"] = (0.3 * spec).astype(np.float32)
            f["SpectrumOld"] = (0.7 * spec).astype(np.float32)
            edges = np.tile(np.linspace(0, 0.03, 31), (n, 1))  # Mpc/h
            stars = np.zeros((n, 30))
            stars[:, 20:] = 1.0  # old stars outside
            sfr = np.zeros((n, 30))
            sfr[:, :5] = 1.0  # young ones in the middle
            f["DiscRadii"], f["DiscStars"], f["DiscSFR"] = edges, stars, sfr
        sim = f.create_group("SageOutputHeader/Simulation")
        sim.attrs.update(hubble_h=H, omega_matter=0.3, omega_lambda=0.7)
        run = f.create_group("SageOutputHeader/Runtime")
        run.attrs["OutputDir"] = str(sage) + "/"
    return path, d_c, wave


def _ab(f_nu_cgs):
    return -2.5 * np.log10(f_nu_cgs) - 48.6


def test_flat_spectrum_gives_its_own_magnitude(tmp_path):
    path, d_c, _ = make_cone(tmp_path)
    out = ph.compute_photometry(path, bands=("sdss_r", "2mass_ks"))
    l_nu = 1e20 * ph.L_SUN_ERG_S
    d_l = 1.05 * d_c / H * MPC_TO_CM
    want_obs = _ab(1.05 * l_nu / (4 * np.pi * d_l**2))
    assert not any(k.startswith("mag_rest_") for k in out)  # SAGE26's
    for b in ("sdss_r", "2mass_ks"):
        np.testing.assert_allclose(
            out[f"mag_obs_{b}"], want_obs, atol=3e-3
        )  # (the filter on the spectrum's grid)
    assert "SAGE26" in out["_settings"]["Method"]
    assert out["_settings"]["MentariCommit"] == "abc123"


def test_galaxies_without_a_spectrum_have_no_magnitude(tmp_path):
    """Below MentariSpectraMinLogMass SAGE26 writes NaN: no light, not
    zero flux (which made a magnitude of ~701)."""
    path, _, _ = make_cone(tmp_path)
    with h5py.File(path, "a") as f:
        spec = f["Spectrum"][:]
        spec[1] = np.nan
        f["Spectrum"][...] = spec
    out = ph.compute_photometry(path, bands=("sdss_r",))
    m = out["mag_obs_sdss_r"]
    assert np.isnan(m[1])
    assert np.isfinite(np.delete(m, 1)).all()


def test_the_grid_is_kept_with_the_cone_and_stale_columns_go(tmp_path):
    path, _, wave = make_cone(tmp_path)
    with h5py.File(path, "a") as f:  # what an FSPS-era cone had
        f["DustUmin"] = np.zeros(40)
        f["disk_mag_obs_sdss_r"] = np.zeros(40)
        f["mag_rest_sdss_r"] = np.zeros(40)
    res = ph.compute_photometry(path, bands=("sdss_r",))
    ph.write_photometry(path, res)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["MentariHeader/Wavelength"], wave)
        assert f["MentariHeader"].attrs["MentariCommit"] == "abc123"
        assert "DustUmin" not in f and "disk_mag_obs_sdss_r" not in f
        assert "mag_rest_sdss_r" not in f  # (ViSAGE's old copy of Mag_)
        assert "TauV_ISM" in f  # SAGE26's own, kept
        assert "_wave" not in f["PhotometryHeader"].attrs
    # The SAGE26 folder gone: the cone's own copy of the grid is used.
    (tmp_path / "sage" / "model_sed_0.hdf5").unlink()
    again = ph.compute_photometry(path, bands=("sdss_r",))
    np.testing.assert_array_equal(
        again["mag_obs_sdss_r"], res["mag_obs_sdss_r"]
    )


def test_spectra_in_the_histories_file_are_found(tmp_path):
    path, _, _ = make_cone(tmp_path)
    before = ph.compute_photometry(path, bands=("sdss_r",))
    with h5py.File(path, "a") as f:
        spec = f["Spectrum"][:]
        del f["Spectrum"]
    with h5py.File(tmp_path / "cone_histories.h5", "w") as h:
        h["Spectrum"] = spec
    after = ph.compute_photometry(path, bands=("sdss_r",))
    np.testing.assert_array_equal(
        after["mag_obs_sdss_r"], before["mag_obs_sdss_r"]
    )


def test_a_run_without_spectra_says_how_to_get_them(tmp_path):
    path, _, _ = make_cone(tmp_path)
    with h5py.File(path, "a") as f:
        del f["Spectrum"]
    with pytest.raises(ph.NoSpectra, match="MentariOutput 2"):
        ph.compute_photometry(path, bands=("sdss_r",))


def test_lines_are_dimmed_by_sage26s_dust(tmp_path):
    path, _, _ = make_cone(tmp_path)
    out = ph.compute_photometry(path, bands=("sdss_r",), lines=True)
    seen, intr = out["LineLum_Halpha"], out["LineLumIntr_Halpha"]
    assert seen[0] == pytest.approx(intr[0])  # tau_V = 0
    assert np.all(np.diff(seen / intr) < 0)  # dimmer as tau_V grows
    assert np.all(intr > 0)


def test_annuli_place_young_light_by_star_formation(tmp_path):
    path, _, _ = make_cone(tmp_path, young=True)
    out = ph.compute_photometry(path, bands=("sdss_r",))
    ring = out["AnnulusLight_sdss_r"][0]
    assert ring.sum() == pytest.approx(1.0, rel=1e-5)
    assert ring[:5].sum() == pytest.approx(0.3, rel=1e-3)  # the young light
    assert ring[20:].sum() == pytest.approx(0.7, rel=1e-3)  # the old light


def test_young_light_is_dimmed_by_its_birth_clouds_too(tmp_path):
    """SAGE26's SpectrumYoung/SpectrumOld are dust-free: the annuli take
    them through Mentari's dust, birth clouds on the young alone."""
    path, _, _ = make_cone(tmp_path, young=True)
    with h5py.File(path, "a") as f:
        f["TauV_ISM"][...] = 0.0
        f["TauV_BC"][...] = 1.0
    out = ph.compute_photometry(path, bands=("sdss_r",))
    ring = out["AnnulusLight_sdss_r"][0]
    lam = 6166.0 / 1.05  # r's pivot, at rest at the galaxy's z = 0.05
    young = 0.3 * np.exp(-((lam / 5500.0) ** ph.ETA_BC))
    assert ring[:5].sum() == pytest.approx(young / (young + 0.7), rel=2e-2)


def test_the_stars_alone_are_young_and_old_together(tmp_path):
    path, _, _ = make_cone(tmp_path, young=True)
    store: dict = {}
    ph.compute_photometry(
        path, bands=("sdss_r",), rows=np.array([3]), spectra_out=store
    )
    np.testing.assert_allclose(store["intrinsic"][0], 1e20, rtol=1e-6)


def test_spectra_kept_for_the_viewer(tmp_path):
    path, _, wave = make_cone(tmp_path)
    store: dict = {}
    ph.compute_photometry(
        path, bands=("sdss_r",), rows=np.array([3]), spectra_out=store
    )
    np.testing.assert_array_equal(store["wave"], wave)
    np.testing.assert_allclose(store["observed"][0], 1e20, rtol=1e-6)
    assert "intrinsic" not in store  # no SpectrumYoung/Old in this run


def test_a_coarse_grid_still_gives_a_flat_spectrum_its_magnitude():
    """SAGE26's far infrared has a few points across a Herschel band: the
    filter's normalisation is taken on the same samples as the flux."""
    wave = np.geomspace(1e5, 3e7, 25)  # coarse, as Safarzadeh's templates
    proj = ph._FilterProjector("spire_250", wave)
    lnu = np.full((1, len(wave)), 3.0)
    assert proj.project(lnu, 0.0)[0] == pytest.approx(3.0, rel=1e-12)


def test_the_stage_says_why_without_spectra(tmp_path, capsys):
    path, _, _ = make_cone(tmp_path)
    with h5py.File(path, "a") as f:
        del f["Spectrum"]
    with pytest.raises(SystemExit) as stop:
        ph.main(["--input", str(path), "--bands", "sdss_r", "--workers", "1"])
    assert stop.value.code == 2
    assert "MentariOutput 2" in capsys.readouterr().err
    assert not ph.has_spectra(path)


def test_the_dust_recorded_is_the_dust_sage26_ran():
    assert ph._dust_text({"DustFrom": "none"}) == "none"
    assert "Safarzadeh" in ph._dust_text({"DustFrom": "ColdDust"})
    two = ph._dust_text({"DustFrom": b"ColdDust", "MentariSEDOn": 2})
    assert "surface density" in two and "Safarzadeh" not in two
