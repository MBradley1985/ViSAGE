"""Light outside the galaxies' own stars: the intracluster stars, as extra
magnitudes on a lightcone that has its photometry.

Intracluster stars. SAGE26 gives their mass and metals on each central, and
when they were deposited, not when they formed. They're one population of
SAGE26's metallicity, at the mass-weighted age of the central's own stars, or
the age of the deposit if that's older: they can't be younger than that.
Deposit times need SaveFullICS; a run without it gets the central's age alone,
noted in the header. The stars formed M / (1 - R) of mass, as in the
photometry.

Written as ics_mag_obs_<band>. The galaxy's mag_obs_<band> stay as they are.
(AGN light isn't ViSAGE's: older cones' agn_mag_obs_<band> and AGNObscured
are removed when this runs.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from visage.sed import igm
from visage.sed.cosmology import MPC_TO_CM, age_at_scale_factor
from visage.sed.filters import filter_transmission
from visage.sed.photometry import L_SUN_ERG_S
from visage.system import native_path

# Bruzual & Charlot (2003) populations, as Mentari (and SAGE26) use: 16
# ages from 0.3 to 13.5 Gyr at BC03's six metallicities, per Msun formed
# (data/bc03_ics.npz, cut from SAGE26's sed/data/mentari_tables.hdf5).
BC03_FILE = Path(__file__).parent / "data" / "bc03_ics.npz"
C_ANG = 2.99792458e18


def _ab_mag(wave, l_nu, z, d_l_cm, band) -> float:
    """Observed AB magnitude of L_nu (erg/s/Hz) at rest `wave`."""
    lam, t = filter_transmission(band)
    w_obs = wave * (1 + z)
    tr = np.interp(w_obs, lam, t, left=0.0, right=0.0)
    if not tr.any():
        return np.inf
    f = (1 + z) * l_nu / (4 * np.pi * d_l_cm**2) * igm.transmission(wave, z)
    top = np.trapezoid(f * tr / w_obs, w_obs)
    if top <= 0:
        return np.inf
    return -2.5 * np.log10(top / np.trapezoid(tr / w_obs, w_obs)) - 48.6


def stellar_table():
    """Rest wavelengths (A), the populations' ages (Gyr) and metallicities,
    and L_nu (erg/s/Hz) per Msun formed, (n_Z, n_age, n_wave): BC03, as
    Mentari has it."""
    with np.load(BC03_FILE) as d:
        wave = d["wave_A"].astype(float)
        lum = d["lum_lsun_per_A"].astype(float)
        ages, zs = d["age_yr"] / 1e9, d["Z"].astype(float)
    return wave, ages, zs, lum * (wave**2 / C_ANG) * L_SUN_ERG_S


def central_age_gyr(f, rows, t_snap, offset, snap=None) -> np.ndarray:
    """Mass-weighted age of the stars of galaxies `rows`, from SFHMassDisk
    and SFHMassBulge (in `f`), in bins between snapshots; `snap` their
    snapshots (else f's SnapNum)."""
    hist = f["SFHMassDisk"][rows] + f["SFHMassBulge"][rows]
    snap = f["SnapNum"][rows] if snap is None else snap
    n = hist.shape[1]
    index = np.arange(n) + 1 - offset  # see sfh_step_offset
    lo = t_snap[np.clip(index - 1, 0, len(t_snap) - 1)]
    hi = t_snap[np.clip(index, 0, len(t_snap) - 1)]
    mid = 0.5 * (lo + hi)
    age = np.clip(t_snap[snap][:, None] - mid, 0.0, None)
    return np.sum(hist * age, 1) / np.maximum(hist.sum(1), 1e-30)


def _ics_mags(formed, iz, ia, z, d_l, bands) -> np.ndarray:
    """(n, n_band) AB magnitudes of these galaxies' intracluster stars."""
    wave, _, _, table = stellar_table()
    out = np.empty((len(z), len(bands)), dtype=np.float32)
    for j, b in enumerate(bands):
        for i in range(len(z)):
            out[i, j] = _ab_mag(
                wave, formed[i] * table[iz[i], ia[i]], z[i], d_l[i], b
            )
    return out


# Redshift step of the intracluster templates' magnitude grid: each of the
# 6 x 16 templates' magnitudes at every step, then interpolated to each
# galaxy's redshift (checked against the exact integral per galaxy).
ICS_Z_STEP = 0.002


def _unit_mags(wave, spectra, zs, band) -> np.ndarray:
    """(k, len(zs)) AB magnitudes of `spectra` (k, len(wave): L_nu per unit)
    at each redshift in `zs`, seen from a luminosity distance of 1 cm."""
    lam, t = filter_transmission(band)
    out = np.full((len(spectra), len(zs)), np.inf)
    for j, z in enumerate(zs):
        w_obs = wave * (1 + z)
        tr = np.interp(w_obs, lam, t, left=0.0, right=0.0)
        on = np.flatnonzero(tr)
        if not on.size:
            continue
        sl = slice(max(on[0] - 1, 0), on[-1] + 2)  # the filter's span only
        w, tr = w_obs[sl], tr[sl]
        f = (1 + z) / (4 * np.pi) * spectra[:, sl]
        f = f * igm.transmission(wave, z)[sl]
        top = np.trapezoid(f * tr / w, w, axis=1)
        ok = top > 0
        out[ok, j] = -2.5 * np.log10(top[ok] / np.trapezoid(tr / w, w)) - 48.6
    return out


def _ics_mags_grid(formed, iz, ia, z, d_l, bands) -> np.ndarray:
    """_ics_mags, from each template's magnitudes on a redshift grid: the
    same light (template x mass formed, at the galaxy's distance) without
    integrating every galaxy's spectrum through every band."""
    wave, _, _, table = stellar_table()
    nz, na = table.shape[0], table.shape[1]
    spectra = table.reshape(nz * na, -1)
    k = iz * na + ia
    z = np.asarray(z, float)
    z0 = np.floor(z.min() / ICS_Z_STEP) * ICS_Z_STEP
    zs = np.arange(z0, z.max() + 2 * ICS_Z_STEP, ICS_Z_STEP)
    x = (z - z0) / ICS_Z_STEP
    i0 = np.clip(np.floor(x).astype(int), 0, len(zs) - 2)
    frac = x - i0
    with np.errstate(divide="ignore"):
        shift = -2.5 * np.log10(np.asarray(formed, float)) + 5 * np.log10(d_l)
    out = np.empty((len(z), len(bands)), dtype=np.float32)
    for j, b in enumerate(bands):
        u = _unit_mags(wave, spectra, zs, b)
        a, c = u[k, i0], u[k, i0 + 1]
        with np.errstate(invalid="ignore"):
            m = np.where(
                np.isfinite(a) & np.isfinite(c), a + frac * (c - a), np.inf
            )
        out[:, j] = m + shift
    return out


def add_components(path: str | Path, alist: str | Path | None = None) -> None:
    """Write the intracluster magnitudes of every band `path` has."""
    from visage.io.galaxy_reader import sfh_step_offset
    from visage.sed.spectrum import find_alist, run_settings

    path = Path(path)
    run_settings(path)
    al = find_alist(path, alist)
    with h5py.File(path, "r", locking=False) as f:
        bands = sorted(
            k[len("mag_obs_") :] for k in f if k.startswith("mag_obs_")
        )
        sim = f["SageOutputHeader"]["Simulation"].attrs
        run = f["SageOutputHeader"]["Runtime"].attrs
        hub = float(sim["hubble_h"])
        om, ol = float(sim["omega_matter"]), float(sim["omega_lambda"])
        recycle = float(run["RecycleFraction"])
        unit_gyr = (
            float(run["UnitLength_in_cm"])
            / float(run["UnitVelocity_in_cm_per_s"])
            / 3.15576e16
        )
        n = len(f["ra"])
        z = f["redshift_observed"][:].astype(float)
        d_l = (1 + z) * f["distance"][:] / hub * MPC_TO_CM
        snap = f["SnapNum"][:]
        ics = f["IntraClusterStars"][:].astype(float) * 1e10 / hub
        mz = f["MetalsIntraClusterStars"][:].astype(float) * 1e10 / hub
        scales = np.loadtxt(al)
        t_snap = age_at_scale_factor(scales, hub, om, ol)
        ics_rows = np.flatnonzero(ics > 0)
        # The deposits' timing is only saved with SaveFullICS; without it
        # the ICS age is the central's alone (no "no younger than the
        # deposit" bound), and the header says so.
        timed = all(
            k in f for k in ("ICS_sum_mt", "ICS_disrupt", "ICS_accrete")
        )
        if timed:
            m_t = f["ICS_sum_mt"][:][ics_rows].astype(float)
            dep = (f["ICS_disrupt"][:] + f["ICS_accrete"][:])[ics_rows]
            # Mass-weighted lookback (SAGE26's time) of the deposits to z = 0.
            look = m_t / np.maximum(dep, 1e-30) * unit_gyr / hub
            deposited = look - (t_snap[-1] - t_snap[snap[ics_rows]])
        else:
            deposited = np.zeros(ics_rows.size)
        # The histories: in the piece, or in its histories file once
        # released (row i is row i).
        hf = f
        if "SFHMassDisk" not in f:
            from visage.io.cone_release import histories_path

            hf = h5py.File(histories_path(path), "r", locking=False)
        try:
            offset = (
                sfh_step_offset(hf["SFHMassDisk"][ics_rows], snap[ics_rows])
                if ics_rows.size
                else 0
            )
            own = (
                central_age_gyr(hf, ics_rows, t_snap, offset, snap[ics_rows])
                if ics_rows.size
                else np.zeros(0)
            )
        finally:
            if hf is not f:
                hf.close()

    light = np.full((n, len(bands)), np.inf, dtype=np.float32)
    if ics_rows.size:
        _, ages, zs, _ = stellar_table()
        lz = np.log10(np.maximum(mz[ics_rows] / ics[ics_rows], 1e-6))
        iz = np.abs(lz[:, None] - np.log10(zs)).argmin(1)
        age = np.maximum(own, deposited)
        ia = np.abs(np.log(age[:, None] + 1e-3) - np.log(ages)).argmin(1)
        formed = ics[ics_rows] / (1 - recycle)
        # From the templates' magnitude grid: ~40x less work than each
        # galaxy's own integral, within 0.003 mag of it (one core).
        light[ics_rows] = _ics_mags_grid(
            formed, iz, ia, z[ics_rows], d_l[ics_rows], tuple(bands)
        )

    from visage.sed.photometry import cone_filters

    with h5py.File(path, "a") as f:
        filters = cone_filters(f)  # compressed as the cone is
        for j, b in enumerate(bands):
            key = f"ics_mag_obs_{b}"
            if key in f:
                del f[key]
            f.create_dataset(key, data=light[:, j], **filters)
        # An older cone's AGN light (no longer ViSAGE's).
        for key in [k for k in f if k.startswith("agn_mag_obs_")]:
            del f[key]
        if "AGNObscured" in f:
            del f["AGNObscured"]
        hdr = f["PhotometryHeader"].attrs
        if "AGNContinuum" in hdr:
            del hdr["AGNContinuum"]
        hdr["IntraclusterStars"] = (
            "SAGE26 mass, Z; age of central or deposit"
            if timed
            else "SAGE26 mass, Z; age of central's stars only (run had no "
            "SaveFullICS, so no deposit times)"
        )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="visage-components",
        description="Add intracluster light to a lightcone.",
    )
    p.add_argument("--input", required=True, metavar="FILE")
    p.add_argument("--alist", default=None, metavar="FILE")
    a = p.parse_args(argv)
    add_components(native_path(a.input), a.alist)


if __name__ == "__main__":
    main()
