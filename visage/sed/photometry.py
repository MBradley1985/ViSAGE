"""Synthetic broadband photometry for a LightSAGE lightcone, from SAGE26's
Mentari spectra.

SAGE26 makes each galaxy's light itself (MentariSEDOn, by the method of
Mentari: Triani, Croton & Sinha 2020; Triani et al. 2023): Bruzual &
Charlot (2003) stars from its star-formation and metal histories, Charlot &
Fall (2000) dust, and the absorbed light re-emitted in the infrared.  With
MentariOutput = 2 it writes each galaxy's rest-frame spectrum (Spectrum,
L_sun/A on Wavelength), which LightSAGE carries into the cone.  This module
observes those spectra, as a telescope would (references in
docs/physics/photometry.md):

  - Observed frame: K-corrected at each galaxy's own observed redshift
    (interpolated from a fine redshift grid within its snapshot shell),
    with luminosity distance D_L = (1 + z_obs) D_C(z_cos) (peculiar
    velocities included; Davis et al. 2011, ApJ 741, 67).
  - Intergalactic absorption: Madau (1995) on the observed frame
    (visage/sed/igm.py).
  - Emission lines (``lines``): each galaxy's HII regions (visage/sed/
    nebular.py), through the dust SAGE26 found for it.
  - Resolved discs (DarkSAGEMode): each annulus's share of the light, by
    its stars; HI line widths at the galaxy's inclination.

Output: `mag_obs_<band>` datasets written into the same lightcone HDF5
file (float32, AB magnitudes, at each galaxy's own redshift). Rest-frame
magnitudes are SAGE26's own (`Mag_<band>`, carried in by LightSAGE):
ViSAGE makes none. The settings used are
recorded in the file's `PhotometryHeader` attributes, and SAGE26's spectral
grid and SED header in `MentariHeader`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from collections.abc import Callable

import h5py
import numpy as np

from visage.system import native_path
from visage.sed.cosmology import MPC_TO_CM, luminosity_distance_mpc
from visage.sed import igm
from visage.sed.filters import DEFAULT_BANDS, filter_transmission

L_SUN_ERG_S = 3.839e33  # erg/s, Mentari's: the L_sun of SAGE26's spectra
PC_TO_CM = 3.0856775814913673e18
C_ANG = 2.99792458e18  # A/s
# Galaxies observed at once: bounds the (chunk, n_wave) spectra in memory.
GROUP_CHUNK = 4000
# Mentari's birth-cloud slope (SAGE26 sed/mentari_sed.py ETA_BC).
ETA_BC = -1.3

ProgressCB = Callable[[int, int, int, int], None]  # (done, total, snap, -1)

# Redshift points per snapshot shell at which the K-correction shape is
# computed (interpolated to each galaxy's own redshift between them).
N_KZ = 6


class NoSpectra(RuntimeError):
    pass


def _trapz_weights(x: np.ndarray) -> np.ndarray:
    """Per-point trapezoidal weights for a (possibly non-uniform) grid x,
    such that sum(f * weights) approximates trapz(f, x)."""
    w = np.zeros_like(x)
    w[1:-1] = (x[2:] - x[:-2]) / 2.0
    w[0] = (x[1] - x[0]) / 2.0
    w[-1] = (x[-1] - x[-2]) / 2.0
    return w


class _FilterProjector:
    """Precomputes everything about one band that doesn't depend on the
    spectrum or redshift, then projects batches of rest-frame composite
    spectra through it at an arbitrary (small, per-group) redshift shift.

    Derivation (photon-counting AB magnitude convention, as SAGE26's
    Mentari and FSPS's filter curves use): for a rest-frame specific luminosity L_nu,rest(lambda)
    [L_sun/Hz] observed at redshift z through a fixed observed-frame filter
    R(lambda_obs), substituting lambda_rest = lambda_obs/(1+z) gives

        f_nu_eff(z) = (1+z) * [ ∫ L_nu,rest(lambda) R((1+z) lambda) dlambda/lambda ]
                              / [ ∫ R(lambda_obs) dlambda_obs/lambda_obs ]

    i.e. shift the FILTER (evaluated at the spectrum's own fixed wavelength
    grid), not the spectrum — the ``project()`` numerator below — then the
    caller applies the (1+z) prefactor and the distance conversion (which
    differ between rest-frame/10pc and observed-frame/luminosity-distance).
    z=0 reduces this to the ordinary rest-frame projection.

    The denominator is the same integral, ∫ R((1+z) lambda) dlambda/lambda,
    taken on the same samples (without the IGM): both integrals then make
    the same error where the spectrum's grid is coarse across a band (SAGE26's
    far infrared has a few points per Herschel band), so a flat spectrum
    gives its own magnitude exactly, as in Mentari's compute_mab.
    """

    def __init__(self, band: str, ssp_wave: np.ndarray) -> None:
        filt_wave, filt_trans = filter_transmission(band)
        self.band = band
        self._filt_wave = filt_wave
        self._filt_trans = filt_trans
        self._ssp_wave = ssp_wave
        self._dw = _trapz_weights(ssp_wave)

    def project(self, spectra: np.ndarray, z: float) -> np.ndarray:
        """f_nu_eff (L_sun/Hz per Msun formed) for a batch of rest-frame
        composite spectra (n_obj, n_wave) — NOT yet distance/prefactor
        corrected; see the class docstring."""
        shifted_r = np.interp(
            self._ssp_wave * (1.0 + z),
            self._filt_wave,
            self._filt_trans,
            left=0.0,
            right=0.0,
        )
        base = shifted_r / self._ssp_wave * self._dw
        denom = float(base.sum())
        if denom <= 0:  # the band is off the spectrum's grid
            return np.zeros(len(spectra))
        weights = base
        if z > 0 and self._filt_wave[0] / (1.0 + z) < igm.LY_ALPHA_A:
            weights = base * igm.transmission(self._ssp_wave, z)
        # Verified benign: this matmul reliably trips spurious divide/
        # overflow/invalid FPE flags on Apple's Accelerate BLAS backend
        # without corrupting the result (checked element-by-element against
        # an independent computation) — suppressed rather than left as
        # alarming noise on every run.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return spectra @ weights / denom


def _mag_from_fnu(f_nu: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = -2.5 * np.log10(np.maximum(f_nu, 1e-300)) - 48.6
    return mag.astype(np.float32)


def _resolve_alist(
    header_val: str,
    override: str | Path | None,
    lightcone_path: Path,
) -> Path | None:
    """Find the scale-factor list. An explicit ``override`` (the absolute
    ALIST_FILE the wizard already has) wins; otherwise the header value is
    tried as-is (absolute or CWD-relative) and, if relative, resolved against
    the lightcone file's directory and its ancestors — since the header path
    is relative to the original SAGE run dir, not wherever we run now.
    Returns the first existing path, or None."""
    candidates: list[Path] = []
    if override:
        candidates.append(native_path(override))
    hv = native_path(header_val)
    candidates.append(hv)
    if not hv.is_absolute():
        base = lightcone_path.resolve().parent
        for anc in [base, *base.parents]:
            candidates.append(anc / hv)
        candidates.append(base / hv.name)  # last resort: basename only
    for c in candidates:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


def _in_band(wave, spec, lam):
    """Mean of each row of `spec` within +-10% of rest wavelength `lam`
    (one per row): one wavelength alone could land on a feature."""
    whole = np.cumsum(spec, axis=1)
    rows = np.arange(len(lam))
    lo = np.clip(np.searchsorted(wave, lam * 0.9), 0, len(wave) - 2)
    hi = np.clip(np.searchsorted(wave, lam * 1.1), lo + 1, len(wave) - 1)
    return (whole[rows, hi] - whole[rows, lo]) / (hi - lo)


def _dimmed(wave, young, old, tau, ci) -> tuple:
    """SAGE26's young and old starlight through its dust, as Mentari dims
    them (Charlot & Fall 2000): the young behind their birth clouds and the
    diffuse ISM, the old behind the ISM alone. Undimmed without dust."""
    if tau["TauV_ISM"] is None:
        return young, old

    def t(name, eta):
        v = np.nan_to_num(np.asarray(tau[name][ci], float))[:, None]
        return v * (wave[None, :] / 5500.0) ** eta

    eta = np.nan_to_num(np.asarray(tau["EtaISM"][ci], float))[:, None]
    ism = np.exp(-t("TauV_ISM", eta))
    bc = np.exp(-t("TauV_BC", ETA_BC)) if tau["TauV_BC"] is not None else 1.0
    return young * bc * ism, old * ism


def _sage_dir(f: h5py.File, path: Path) -> Path | None:
    """SAGE26's output folder, from the cone's header (OutputDir, relative
    to where SAGE26 ran when not absolute)."""
    run = f.get("SageOutputHeader/Runtime")
    if run is None or "OutputDir" not in run.attrs:
        return None
    out = run.attrs["OutputDir"]
    out = out.decode() if isinstance(out, bytes) else str(out)
    cand = [native_path(out)]
    sim = f.get("SageOutputHeader/Simulation")
    if not cand[0].is_absolute() and sim is not None:
        for key in ("SimulationDir", "FileWithSnapList"):
            v = sim.attrs.get(key)
            v = v.decode() if isinstance(v, bytes) else v
            if v and Path(v).is_absolute():
                for anc in Path(v).parents:
                    cand.append(anc / out)
    return next((c for c in cand if c.is_dir()), None)


def sed_header(path: str | Path, sage_dir: str | Path | None = None):
    """(Wavelength in A, SAGE26's SED Header attributes) for a cone: from
    the cone's own MentariHeader, else from SAGE26's first SED file (the
    folder from the cone's header, or `sage_dir`)."""
    from visage.io.sage_files import first_files, sed_file

    path = Path(path)
    with h5py.File(path, "r", locking=False) as f:
        if "MentariHeader" in f and "Wavelength" in f["MentariHeader"]:
            g = f["MentariHeader"]
            return np.asarray(g["Wavelength"], float), dict(g.attrs)
        d = Path(sage_dir) if sage_dir else _sage_dir(f, path)
    if d is not None:
        for first in first_files(d):
            sf = sed_file(first)
            if sf is None:
                continue
            with h5py.File(sf, "r", locking=False) as s:
                for k in s:
                    if k.startswith("Snap_") and "Wavelength" in s[k]:
                        attrs = (
                            dict(s["Header"].attrs) if "Header" in s else {}
                        )
                        return np.asarray(s[k]["Wavelength"], float), attrs
    raise NoSpectra(
        f"{path.name}: SAGE26's spectral grid (Wavelength) wasn't found. "
        "Run SAGE26 with MentariSEDOn 1 or 2 and MentariOutput 2, and keep its "
        "output folder (or pass --sage-dir)."
    )


def _dust_text(attrs) -> str:
    """The dust in SAGE26's light, from its SED header: none, or Mentari's
    (MentariSEDOn 1) or with Trayford's dust surface density and Dale's
    emission (MentariSEDOn 2)."""
    src = attrs.get("DustFrom", "ColdDust")
    src = src.decode() if isinstance(src, bytes) else str(src)
    if src == "none":
        return "none"
    if int(attrs.get("MentariSEDOn", 1)) == 2:
        return (
            "Charlot & Fall 2000 as Mentari (Lagos+19 birth clouds, the ISM's "
            f"dust surface density as Trayford+20), from SAGE26's {src}; "
            "re-emitted in the IR (Dale+14)"
        )
    return (
        "Charlot & Fall 2000 as Mentari (Lagos+19 birth clouds, Trayford+20 "
        f"ISM), from SAGE26's {src}; re-emitted in the IR (Dale+14, "
        "Safarzadeh+16)"
    )


def has_spectra(path: str | Path) -> bool:
    """Whether a cone has SAGE26's spectra (MentariOutput 2): all its
    light, spectra, mock images and spectroscopy come from them."""
    try:
        with h5py.File(path, "r", locking=False) as f:
            src, side = _spectra_source(f, Path(path))
            if side is not None:
                side.close()
        return True
    except (OSError, NoSpectra):
        return False


def _spectra_source(f: h5py.File, path: Path):
    """The Spectrum dataset of a cone: in the file, or in its histories
    file once released (row i is row i)."""
    if "Spectrum" in f:
        return f, None
    from visage.io.cone_release import histories_path

    side = histories_path(path)
    if side.is_file():
        h = h5py.File(side, "r", locking=False)
        if "Spectrum" in h:
            return h, h
        h.close()
    raise NoSpectra(
        f"{path.name} has no Spectrum: SAGE26 makes it with MentariSEDOn 1 or 2 "
        "and MentariOutput 2 (a run with MentariOutput 0 or 1 has "
        "magnitudes only: Mag_*, MagApp_*)."
    )


def compute_photometry(
    path: str | Path,
    bands: tuple[str, ...] = DEFAULT_BANDS,
    alist: str | Path | None = None,
    progress_cb: ProgressCB | None = None,
    rows: np.ndarray | None = None,
    spectra_out: dict | None = None,
    lines: bool = False,
    sage_dir: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """Observe SAGE26's spectra of every galaxy in a lightcone HDF5 file
    (or just `rows`, sorted row indices): AB magnitudes in `bands`.

    ``lines``: each galaxy's emission lines from its HII regions (visage/
    sed/nebular.py) as ``LineLum_<line>`` (erg/s, through its dust),
    ``LineLumIntr_<line>`` (erg/s, no dust) and ``LineFlux_<line>``
    (erg/s/cm^2, observed).  (SAGE26's spectra have no nebular emission,
    so it isn't in the magnitudes.)
    ``spectra_out``: a dict to fill with rest-frame spectra (L_sun/Hz) of
    every galaxy -- "wave" (Angstrom) and "observed" (SAGE26's, through its
    dust, with its emission) -- for a few ``rows`` only.
    ``alist`` is accepted for the older callers (unused: the spectra are
    already made).

    Returns a dict of ``mag_obs_<band>`` -> (N,) float32 arrays (the
    rest-frame ones are SAGE26's ``Mag_<band>``), aligned to the file's row order (or to ``rows``); the
    settings used are under the key ``"_settings"``.
    """
    path = Path(path)
    wave, sed_attrs = sed_header(path, sage_dir)
    sel = slice(None) if rows is None else np.asarray(rows)
    with h5py.File(path, "r", locking=False) as f:

        def get(name: str) -> np.ndarray | None:
            return np.asarray(f[name][sel]) if name in f else None

        stellar_mass_raw = get("StellarMass")
        if stellar_mass_raw is None:
            raise KeyError(f"{path} has no StellarMass — not a lightcone file")
        n = len(stellar_mass_raw)
        snapnum = get("SnapNum")
        if snapnum is None:
            raise KeyError(f"{path} has no SnapNum")
        z_cos = get("redshift_cosmological")
        z_obs = get("redshift_observed")
        if z_cos is None:
            z_cos = z_obs
        if z_cos is None:
            raise KeyError(f"{path} has no redshift field")
        if z_obs is None:
            z_obs = z_cos
        # Each shell's redshift range over the whole file (its galaxies
        # with stars): the K-correction grid spans it, so a subset of rows
        # (a chunk of a parallel run) gets exactly the whole run's values.
        if rows is None:
            all_snap, all_z, all_m = snapnum, z_obs, stellar_mass_raw
        else:
            zname = (
                "redshift_observed"
                if "redshift_observed" in f
                else "redshift_cosmological"
            )
            all_snap = np.asarray(f["SnapNum"])
            all_z = np.asarray(f[zname])
            all_m = np.asarray(f["StellarMass"])
        shell_z = {}
        lit = all_m > 0
        for s_ in np.unique(all_snap[lit]):
            zs = all_z[lit & (all_snap == s_)]
            shell_z[int(s_)] = (float(zs.min()), float(zs.max()))
        del all_snap, all_z, all_m, lit
        dist = get("distance")  # comoving, Mpc/h
        tau = {k: get(k) for k in ("TauV_ISM", "TauV_BC", "EtaISM")}
        sfr_now = sum(
            get(k).astype(np.float64)
            for k in ("SfrDisk", "SfrBulge")
            if k in f
        )
        if lines:
            cold = get("ColdGas")
            metals_cold = get("MetalsColdGas")
        spin = pos = None
        if all(f"Spin{c}" in f for c in "xyz") and all(
            f"Pos{c}" in f for c in "xyz"
        ):
            spin = np.column_stack([get(f"Spin{c}") for c in "xyz"])
            disc_spin = get("SpinStars")  # the disc's own, with annuli
            if disc_spin is not None:
                has = (disc_spin != 0).any(axis=1)
                spin = np.where(has[:, None], disc_spin, spin)
            pos = np.column_stack([get(f"Pos{c}") for c in "xyz"])
        discs = {
            k: get(k)
            for k in (
                "DiscRadii",
                "DiscStars",
                "DiscSFR",
                "DiscHI",
                "DiscVcirc",
            )
        }
        bulge_mass = get("BulgeMass")
        bulge_r = get("BulgeRadius")
        sim = f["SageOutputHeader"]["Simulation"].attrs
        hubble_h = float(sim["hubble_h"])
        omega_m = float(sim["omega_matter"])
        omega_l = float(sim["omega_lambda"])

    mfac = 1.0e10 / max(hubble_h, 1e-6)
    stellar_mass = stellar_mass_raw.astype(np.float64) * mfac
    has_light = stellar_mass > 0
    if isinstance(sfr_now, int):  # (no SFR columns)
        sfr_now = np.zeros(n)

    extra = {}
    # The galaxy's inclination, for its HI line and its picture.
    cos_i = None
    if spin is not None:
        from visage.sed import dust as dm

        cos_i = dm.cos_inclination(spin, pos)
        extra["CosInclination"] = cos_i.astype(np.float32)
    # Resolved discs (DarkSAGEMode): each annulus's share of the disc's
    # light -- its old stars placed by DiscStars, its young ones (SAGE26's
    # SpectrumYoung, under 10 Myr) by DiscSFR, each through the dust as
    # Mentari dims it (else by its stars alone, the same share in every
    # band).
    shares = disc_old = disc_new = None
    if discs["DiscRadii"] is not None and discs["DiscStars"] is not None:
        from visage.sed import dust as dm

        edges = discs["DiscRadii"].astype(np.float64) * 1e3 / hubble_h
        rb = bulge_r * 1e3 / hubble_h if bulge_r is not None else np.zeros(n)
        bulge_m = (
            bulge_mass.astype(np.float64) * mfac
            if bulge_mass is not None
            else np.zeros(n)
        )
        shares = dm.annulus_shares(
            discs["DiscStars"].astype(np.float64) * mfac, bulge_m, rb, edges
        )
        none = np.zeros(n)
        disc_old = dm.annulus_shares(
            discs["DiscStars"].astype(np.float64), none, none, edges
        )
        disc_new = disc_old
        if discs["DiscSFR"] is not None:
            disc_new = dm.annulus_shares(
                discs["DiscSFR"].astype(np.float64), none, none, edges
            )
            quiet = discs["DiscSFR"].sum(axis=1) <= 0
            disc_new[quiet] = disc_old[quiet]
        d_l = luminosity_distance_mpc(z_obs, hubble_h, omega_m, omega_l)
        d_a = d_l / (1 + np.maximum(z_obs, 0.0)) ** 2
        extra["FibreLight"] = dm.light_within(
            1.5 / 206265 * d_a * 1e3, edges, shares
        ).astype(np.float32)
        if (
            discs["DiscHI"] is not None
            and discs["DiscVcirc"] is not None
            and cos_i is not None
        ):
            from visage.sed import hi_line

            extra["W50_HI"] = hi_line.widths(
                discs["DiscHI"] * mfac,
                discs["DiscVcirc"],
                np.sqrt(np.maximum(1 - cos_i**2, 0.0)),
            ).astype(np.float32)

    if lines:
        from visage.sed import nebular as nb

        line_wave = np.array([w[0] for w, _ in nb.LINES.values()])
        z_gas = np.where(
            cold > 0,
            metals_cold.astype(np.float64)
            / np.maximum(cold.astype(np.float64), 1e-30),
            1e-4,
        )
        ssfr_now = sfr_now / np.maximum(stellar_mass, 1.0)
        gas_logu = nb.kashino_inoue_logu(z_gas, ssfr_now, stellar_mass)
        gas_log_ne = nb.kashino_inoue_log_ne(ssfr_now, stellar_mass)
        # L_sun per Msun/yr of current star formation (Gutkin et al. 2016).
        hii_per_sfr = (
            nb.hii_lines_per_sfr(z_gas, gas_logu, gas_log_ne) / L_SUN_ERG_S
        )
        line_intr = sfr_now[:, None] * hii_per_sfr
        # Through the birth clouds and the diffuse ISM, as SAGE26's Mentari
        # dims its youngest stars.
        seen_t = np.ones_like(line_intr)
        if tau["TauV_ISM"] is not None:
            t = (
                np.nan_to_num(tau["TauV_ISM"].astype(float))[:, None]
                * (line_wave[None] / 5500.0)
                ** np.nan_to_num(tau["EtaISM"].astype(float))[:, None]
            )
            if tau["TauV_BC"] is not None:
                t = (
                    t
                    + np.nan_to_num(tau["TauV_BC"].astype(float))[:, None]
                    * (line_wave[None] / 5500.0) ** ETA_BC
                )
            seen_t = np.exp(-t)
        line_seen = line_intr * seen_t

    projectors = {b: _FilterProjector(b, wave) for b in bands}
    to_nu = wave**2 / C_ANG  # L_lambda (per A) -> L_nu (per Hz)
    ring_light, pivots = {}, {}
    if shares is not None:
        ring_light = {b: disc_old.astype(np.float32) for b in bands}
        for band in bands:
            w, t = filter_transmission(band)
            pivots[band] = np.sqrt(
                np.trapezoid(t * w, w) / np.trapezoid(t / w, w)
            )

    # Luminosity distance, peculiar velocities included (Davis et al. 2011):
    # D_L = (1 + z_obs) D_C(z_cos).
    if dist is not None:
        d_c_cm = dist.astype(np.float64) / hubble_h * MPC_TO_CM
        d_l_cm = (1.0 + z_obs) * d_c_cm
    else:
        d_l_cm = (
            luminosity_distance_mpc(z_cos, hubble_h, omega_m, omega_l)
            * MPC_TO_CM
        )
    flux: dict[str, np.ndarray] = {}
    for band in bands:
        flux[f"mag_obs_{band}"] = np.zeros(n)
    unique_snaps = np.unique(snapnum)

    f = h5py.File(path, "r", locking=False)
    src, side = _spectra_source(f, path)
    spec_ds = src["Spectrum"]
    young_ds = old_ds = None
    # SAGE26's young and old stars' light, no dust (MentariOutput 2): for
    # the annuli, and together the stars alone for the viewer.
    want_parts = shares is not None or spectra_out is not None
    if want_parts and "SpectrumYoung" in src and "SpectrumOld" in src:
        young_ds, old_ds = src["SpectrumYoung"], src["SpectrumOld"]
    file_rows = np.arange(n) if rows is None else np.asarray(rows)
    try:
        for k_done, snap in enumerate(unique_snaps, 1):
            idx = np.where(has_light & (snapnum == snap))[0]
            s = int(snap)
            if len(idx) == 0:
                if progress_cb is not None:
                    progress_cb(k_done, len(unique_snaps), s, -1)
                continue
            z_lo, z_hi = shell_z[s]
            kz = np.linspace(z_lo, z_hi, N_KZ)
            if kz[-1] - kz[0] < 1e-6:
                kz = kz[:1]
            for start in range(0, len(idx), GROUP_CHUNK):
                ci = idx[start : start + GROUP_CHUNK]
                # SAGE26's spectra (h5py wants increasing rows).
                spec = np.asarray(spec_ds[file_rows[ci]], dtype=np.float64)
                # (SAGE26 writes no spectrum, NaN, below its
                # MentariSpectraMinLogMass: no light, not zero light.)
                has_light[ci[np.isnan(spec).all(axis=1)]] = False
                spec = np.nan_to_num(spec, nan=0.0)
                lnu = spec * to_nu
                if young_ds is not None:
                    young = np.nan_to_num(
                        np.asarray(young_ds[file_rows[ci]], float), nan=0.0
                    )
                    old = np.nan_to_num(
                        np.asarray(old_ds[file_rows[ci]], float), nan=0.0
                    )
                    if spectra_out is not None:
                        arr = spectra_out.setdefault(
                            "intrinsic", np.zeros((n, len(wave)))
                        )
                        arr[ci] = (young + old) * to_nu
                if young_ds is not None and shares is not None:
                    # Each annulus's share of the disc's light in each band
                    # (at the band's rest wavelength): young light where
                    # DiscSFR is, old where DiscStars is.
                    young, old = _dimmed(wave, young, old, tau, ci)
                    zr = z_obs[ci]
                    for band in bands:
                        lam = pivots[band] / (1 + zr)
                        light = (
                            disc_old[ci] * _in_band(wave, old, lam)[:, None]
                            + disc_new[ci]
                            * _in_band(wave, young, lam)[:, None]
                        )
                        tot = light.sum(axis=1, keepdims=True)
                        ring_light[band][ci] = np.where(
                            tot > 0,
                            light / np.maximum(tot, 1e-300),
                            disc_old[ci],
                        )
                if spectra_out is not None:
                    spectra_out.setdefault("wave", wave)
                    arr = spectra_out.setdefault(
                        "observed", np.zeros((n, len(wave)))
                    )
                    arr[ci] = lnu
                zg = z_obs[ci]
                for band in bands:
                    proj = projectors[band]
                    # K-correction shape at each galaxy's own z_obs.
                    fk = np.stack(
                        [(1.0 + z) * proj.project(lnu, z) for z in kz]
                    )  # (n_kz, chunk)
                    if len(kz) > 1:
                        j = np.clip(
                            np.searchsorted(kz, zg) - 1, 0, len(kz) - 2
                        )
                        t = np.clip((zg - kz[j]) / (kz[j + 1] - kz[j]), 0, 1)
                        cols = np.arange(len(ci))
                        f_eff = (1 - t) * fk[j, cols] + t * fk[j + 1, cols]
                    else:
                        f_eff = fk[0]
                    flux[f"mag_obs_{band}"][ci] = (
                        f_eff * L_SUN_ERG_S / (4 * np.pi * d_l_cm[ci] ** 2)
                    )
            if progress_cb is not None:
                progress_cb(k_done, len(unique_snaps), s, -1)
    finally:
        if side is not None:
            side.close()
        f.close()

    out: dict = {}
    for name, f_nu in flux.items():
        mag = _mag_from_fnu(f_nu)
        mag[~has_light] = np.nan
        out[name] = mag
    out.update(extra)
    out.update({f"AnnulusLight_{b}": v for b, v in ring_light.items()})
    if lines:
        out["LogU_HII"] = gas_logu.astype(np.float32)
        for k, name in enumerate(nb.LINES):
            # float64: bright galaxies' lines pass float32's 3.4e38 erg/s
            seen_erg = line_seen[:, k] * L_SUN_ERG_S
            out[f"LineLum_{name}"] = seen_erg
            out[f"LineLumIntr_{name}"] = line_intr[:, k] * L_SUN_ERG_S
            out[f"LineFlux_{name}"] = (
                seen_erg / (4 * np.pi * d_l_cm**2)
            ).astype(np.float32)

    def _s(v):
        return v.decode() if isinstance(v, bytes) else str(v)

    out["_settings"] = {
        "Method": (
            "SAGE26's Mentari spectra (MentariSEDOn, MentariOutput 2), "
            "observed through each filter"
        ),
        "SED": _s(
            sed_attrs.get(
                "Description",
                "Galaxy light by Mentari's method (Triani et al. 2020, 2023)",
            )
        ),
        "MentariCommit": _s(sed_attrs.get("MentariCommit", "?")),
        "Dust": _dust_text(sed_attrs),
        "KCorrection": "per galaxy at z_obs",
        "LuminosityDistance": "(1+z_obs) D_C(z_cos)",
        "IGM": "Madau 1995",
        "NebularEmission": (
            "HII regions: Gutkin+16 grids, gas Z = cold-gas Z, log U from "
            "Kashino & Inoue 2019, through SAGE26's birth-cloud and ISM dust"
            if lines
            else "none"
        ),
        "_wave": wave,
        "_sed_attrs": sed_attrs,
    }
    return out


_LINE_FIELDS = {
    "LogU_HII": (
        "log ionisation parameter of the HII regions (Kashino & Inoue 2019)",
        "",
    ),
}
# What older cones had from ViSAGE's own SED synthesis (its dust and AGN): removed when the photometry is written again.  (TauV_ISM, TauV_BC
# and LIR are SAGE26's now, carried by LightSAGE.)
_OLD_FIELDS = (
    "LAGN",
    "EddingtonRatio",
    "LogU_AGN",
    "AGNObscured",
    "DustUmin",
    "DustMassCold",
    "DustToGas",
    "LDust",
)
# (mag_rest_: ViSAGE's copies of SAGE26's own Mag_, no longer made.)
_OLD_PREFIXES = (
    "LineLumAGN_",
    "agn_mag_obs_",
    "disk_mag_",
    "bulge_mag_",
    "mag_rest_",
)
_EXTRA_FIELDS = {
    "CosInclination": ("|cos| of the angle between spin and sight line", ""),
    "FibreLight": ("Share of the stars' light inside a 3 arcsec fibre", ""),
    "W50_HI": ("HI line width at half the peak, as inclined", "km/s"),
}


# ── In parallel ──────────────────────────────────────────────────────
# Each galaxy's magnitudes depend on that galaxy alone, so the cone is split
# into chunks of rows (one snapshot shell each, big shells split again) and
# worked by a pool of processes.  The results are the serial ones, row for
# row.

# Memory a worker may use: a chunk's spectra (GROUP_CHUNK x ~8,000 doubles,
# a few copies); kept generous.
WORKER_BYTES = int(1.5 * 1024**3)
CHUNK_MIN, CHUNK_MAX = 2_000, 40_000


def photometry_workers() -> int:
    """Processes for photometry: system.workers(), as many as fit in the
    memory cap."""
    from visage import system
    from visage.utils import budget

    most = system.workers()
    fit = max(1, (budget.cap_bytes() - budget.OVERHEAD_BYTES) // WORKER_BYTES)
    return int(max(1, min(most, fit)))


def _chunks(snaps: np.ndarray, workers: int) -> list[np.ndarray]:
    """Sorted row indices, one snapshot shell per chunk, big shells split
    so the pool stays busy."""
    n = len(snaps)
    size = int(np.clip(n // max(1, 4 * workers), CHUNK_MIN, CHUNK_MAX))
    out = []
    for s in np.unique(snaps):
        rows = np.flatnonzero(snaps == s)
        out += [rows[k : k + size] for k in range(0, len(rows), size)]
    # Biggest first, so no long chunk is left running alone at the end.
    return sorted(out, key=len, reverse=True)


def _chunk_photometry(path: str, rows: np.ndarray, kw: dict) -> tuple:
    """Worker: one chunk's photometry."""
    return rows, compute_photometry(path, rows=rows, **kw)


def compute_photometry_parallel(
    path: str | Path,
    workers: int | None = None,
    progress_cb: ProgressCB | None = None,
    keep_workers: bool = False,
    **kw,
) -> dict[str, np.ndarray]:
    """compute_photometry over the whole cone, in `workers` processes (by
    default photometry_workers()); the same results, in the file's row
    order.  One worker, or a small cone, runs serially.  `keep_workers`
    leaves them running for the next file (stop_pool() ends them)."""
    path = Path(path)
    workers = photometry_workers() if workers is None else max(1, workers)
    with h5py.File(path, "r", locking=False) as f:
        snaps = np.asarray(f["SnapNum"]) if "SnapNum" in f else None
    if snaps is None or workers <= 1 or len(snaps) < 2 * CHUNK_MIN:
        return compute_photometry(path, progress_cb=progress_cb, **kw)

    from concurrent.futures import as_completed

    chunks = _chunks(snaps, workers)
    n = len(snaps)
    out: dict[str, np.ndarray] = {}
    settings = None
    pool = _pool(workers)
    try:
        futures = [
            pool.submit(_chunk_photometry, str(path), rows, kw)
            for rows in chunks
        ]
        for done, fut in enumerate(as_completed(futures), 1):
            rows, part = fut.result()
            for name, values in part.items():
                if name == "_settings":
                    settings = values
                    continue
                arr = np.asarray(values)
                if name not in out:
                    out[name] = np.full(
                        (n, *arr.shape[1:]),
                        np.nan if arr.dtype.kind == "f" else 0,
                        dtype=arr.dtype,
                    )
                out[name][rows] = arr
            if progress_cb is not None:
                progress_cb(done, len(chunks), int(snaps[rows[0]]), -1)
    except BaseException:
        stop_pool()
        raise
    if not keep_workers:
        stop_pool()
    if settings is not None:
        out["_settings"] = settings
    return out


# One pool of workers for the process's life: several files (a cone's
# pieces) then share the workers, instead of
# starting them afresh for each (~13 s a file).
_POOL: dict = {"pool": None, "n": 0}


def _pool(workers: int):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from visage import procs

    if _POOL["pool"] is None or _POOL["n"] != workers:
        stop_pool()
        _POOL["pool"] = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=procs.watch_parent,
            initargs=(os.getpid(),),
        )
        _POOL["n"] = workers
        procs.add_cleanup(stop_pool)
    return _POOL["pool"]


def stop_pool() -> None:
    """End the workers (and release their memory)."""
    from visage import procs

    pool, _POOL["pool"], _POOL["n"] = _POOL["pool"], None, 0
    if pool is not None:
        procs.stop_pool(pool)
        procs.remove_cleanup(stop_pool)


def cone_filters(f: h5py.File) -> dict:
    """create_dataset keywords that store new columns as the cone stores its
    own: gzip + shuffle when LightSAGE wrote it with --compress (as SAGE26's
    CompressOutputOn), so a compressed cone doesn't grow back uncompressed."""
    ref = f.get("ra")
    if isinstance(ref, h5py.Dataset) and ref.compression == "gzip":
        return dict(
            compression="gzip",
            compression_opts=ref.compression_opts or 4,
            shuffle=bool(ref.shuffle),
            chunks=True,
        )
    return {}


def write_photometry(path: str | Path, results: dict[str, np.ndarray]) -> None:
    """Append/overwrite the computed magnitude datasets in the lightcone file."""
    settings = results.get("_settings", {})
    with h5py.File(path, "a") as f:
        hdr = f.require_group("PhotometryHeader")
        for k in list(hdr.attrs):
            del hdr.attrs[k]
        for k, v in settings.items():
            if not k.startswith("_"):
                hdr.attrs[k] = v
        if "_wave" in settings:
            # SAGE26's spectral grid and SED header, with the cone.
            if "MentariHeader" in f:
                del f["MentariHeader"]
            mh = f.create_group("MentariHeader")
            mh.create_dataset("Wavelength", data=settings["_wave"])
            mh["Wavelength"].attrs["Units"] = "Angstrom"
            for k, v in settings.get("_sed_attrs", {}).items():
                mh.attrs[k] = v
        filters = cone_filters(f)
        for name in [
            k for k in f if k in _OLD_FIELDS or k.startswith(_OLD_PREFIXES)
        ]:
            del f[name]
        for name, values in results.items():
            if name.startswith("_"):
                continue
            if name in f:
                del f[name]
            # Each output keeps its own dtype (line luminosities are float64).
            ds = f.create_dataset(name, data=values, **filters)
            if name.startswith(("LineLum_", "LineLumIntr_", "LineFlux_")):
                kind, line = name.split("_", 1)
                ds.attrs["Description"] = {
                    "LineLum": "Emission-line luminosity (star formation), through the galaxy's dust",
                    "LineLumIntr": "Emission-line luminosity (star formation), no dust",
                    "LineFlux": "Observed emission-line flux, through the dust",
                }[kind] + f" ({line})"
                ds.attrs["Units"] = (
                    "erg/s/cm^2" if kind == "LineFlux" else "erg/s"
                )
                ds.attrs["Source"] = (
                    "ViSAGE nebular emission (HII regions: Gutkin+16)"
                )
                continue
            if name in _LINE_FIELDS:
                ds.attrs["Description"], ds.attrs["Units"] = _LINE_FIELDS[name]
                ds.attrs["Source"] = "ViSAGE nebular emission"
                continue
            if name in _EXTRA_FIELDS:
                ds.attrs["Description"], ds.attrs["Units"] = _EXTRA_FIELDS[
                    name
                ]
                ds.attrs["Source"] = "ViSAGE"
                continue
            if name.startswith("AnnulusLight_"):
                ds.attrs["Description"] = "Share of disc light by annulus"
                ds.attrs["Units"] = ""
                ds.attrs["Source"] = "ViSAGE (by DiscStars)"
                continue
            band = name.split("mag_", 1)[1].split("_", 1)[1]
            ds.attrs["Description"] = (
                f"Observed-frame apparent AB magnitude ({band})"
            )
            ds.attrs["Units"] = "AB mag"
            ds.attrs["Source"] = (
                "SAGE26's Mentari spectrum, observed by ViSAGE"
            )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="visage-sed",
        description="Observe SAGE26's galaxy light in a LightSAGE lightcone: observed-frame AB magnitudes from SAGE26's spectra.",
    )
    p.add_argument(
        "--input",
        required=True,
        nargs="+",
        metavar="FILE",
        help="Lightcone HDF5 file(s): several (a cone's pieces) share one"
        " set of workers",
    )
    p.add_argument(
        "--bands",
        default=",".join(DEFAULT_BANDS),
        help=f"Comma-separated filter names (default: {','.join(DEFAULT_BANDS)})",
    )
    p.add_argument(
        "--lines",
        action="store_true",
        help="Nebular emission: lines and continuum in the spectra, and each "
        "galaxy's H-alpha, H-beta, [OII], [OIII], [NII], [SII] luminosities "
        "and fluxes, from its star formation.",
    )
    p.add_argument(
        "--sage-dir",
        dest="sage_dir",
        default=None,
        metavar="DIR",
        help="SAGE26's output folder, for its spectral grid (Wavelength) when "
        "the cone's header doesn't lead to it.",
    )
    p.add_argument(
        "--noise",
        action="store_true",
        help="Also write each band's flux with survey noise, and its error "
        "(flux_obs_* / fluxerr_obs_*, µJy; see visage/sed/noise.py).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=0,
        metavar="N",
        help="Processes to work in (default: every core but one, as many as "
        "the memory cap allows; on HPC every allocated core).",
    )
    p.add_argument(
        "--alist",
        default=None,
        metavar="FILE",
        help="Scale-factor list (a_list). Overrides the path recorded in the "
        "lightcone header, which may be relative and fail to resolve.",
    )
    args = p.parse_args(argv)
    # The wizard's LightSAGE run calls this from bash; inside WSL on Windows
    # that hands a Windows python /mnt/c/... paths.
    inputs = [str(native_path(x)) for x in args.input]

    bands = tuple(b.strip() for b in args.bands.split(",") if b.strip())

    def _progress(done: int, total: int, snap: int, znode: int) -> None:
        print(f"  [{done}/{total}] snap={snap} Z node={znode}", flush=True)

    try:
        import astropy  # noqa: F401
    except ImportError as exc:
        print(
            f"Error: {exc}. Photometry needs astropy, which is optional "
            "(not installed with the base ViSAGE package).\n"
            'Install it with:  pip install "sage-viewer[sed]"',
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"  bands: {', '.join(bands)}  observed frame  "
        "light: SAGE26's Mentari spectra"
    )
    workers = args.workers or photometry_workers()
    print(f"  workers: {workers} process(es)")
    try:
        for path in inputs:
            _one_file(path, args, bands, workers, _progress)
    except NoSpectra as exc:
        print(f"No photometry: {exc}", file=sys.stderr)
        sys.exit(2)
    finally:
        stop_pool()


def _kwargs(args, bands) -> dict:
    return dict(
        bands=bands,
        alist=args.alist,
        lines=args.lines,
        sage_dir=args.sage_dir,
    )


def _one_file(path, args, bands, workers, _progress) -> None:
    print(f"Computing synthetic photometry for {path} ...", flush=True)
    results = compute_photometry_parallel(
        path,
        workers=workers,
        progress_cb=_progress,
        keep_workers=True,
        **_kwargs(args, bands),
    )
    write_photometry(path, results)
    from visage.sed.components import add_components

    add_components(path, args.alist)
    n_mags = sum(1 for k in results if not k.startswith("_"))
    print(f"Wrote {n_mags} magnitude datasets into {path}")
    if args.noise:
        from visage.sed.noise import add_noise

        print(f"Added survey noise in {len(add_noise(path))} bands")


if __name__ == "__main__":
    main(sys.argv[1:])
