"""Build the HD recipe's input (SageGalaxy) from a loaded GalaxySnapshot."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from visage.hd.model import RADIO_LOUD, SageGalaxy, jet_power_log


def _extra(snap, name, i, default=0.0):
    arr = snap.extra.get(name) if getattr(snap, "extra", None) else None
    if arr is None or i >= len(arr):
        return default
    return float(arr[i])


def _uncapped(snap, i, mass, dt_myr):
    """Radio-mode accretion (Msun) before SAGE26's cap of heating at
    cooling (runs from 2026-11-07 on), or -1 without the field.  Only a
    fallback: -1 too when the capped accretion already makes a radio-loud
    galaxy somewhere in the snapshot, so jets come from it alone."""
    v = _extra(snap, "RadioModeBHaccretionMassUncapped", i, -1.0)
    if v < 0 or _natural_radio_loud(snap, mass, dt_myr):
        return -1.0
    return v * mass


def _natural_radio_loud(snap, mass, dt_myr) -> bool:
    """Whether any galaxy's capped radio-mode accretion reaches RADIO_LOUD
    over a step of dt_myr (the most a snapshot's capped field holds, kept
    on it)."""
    peak = getattr(snap, "_radio_peak", None)
    if peak is None:
        arr = (getattr(snap, "extra", None) or {}).get(
            "RadioModeBHaccretionMass"
        )
        peak = (
            float(np.max(arr)) * mass if arr is not None and len(arr) else 0.0
        )
        try:
            snap._radio_peak = peak
        except AttributeError:
            pass
    top = SimpleNamespace(
        radio_accretion=peak, radio_accretion_uncapped=-1.0, dt_myr=dt_myr
    )
    return jet_power_log(top) >= RADIO_LOUD


# SFH bins read on demand, kept per (file, snapshot) for the session's
# recent snapshots: {(path, snap): {raw row: bins}}.
# Centrals of the recent snapshots, for finding a galaxy's neighbours:
# {id(snapshot): (rows, KD-tree)}.
_WEB_CACHE: dict = {}
# How far to look for the haloes a galaxy's cold streams come from, Mpc/h.
WEB_RADIUS = 4.0


def web_neighbours(snap, i, k=3) -> tuple:
    """Up to `k` directions to the massive haloes around galaxy `i`, at
    least 45 degrees apart, strongest (Mvir / d^2) first:
    ((dx, dy, dz, weight), ...), weight relative to the strongest."""
    pos = getattr(snap, "positions", None)
    gt = getattr(snap, "gal_type", None)
    mv = getattr(snap, "mvir", None)
    if pos is None or gt is None or mv is None or i >= len(pos):
        return ()
    key = id(snap)
    if key not in _WEB_CACHE:
        from scipy.spatial import cKDTree

        rows = np.flatnonzero((gt == 0) & (mv > 0))
        if len(rows) == 0:
            return ()
        while len(_WEB_CACHE) >= 2:
            _WEB_CACHE.pop(next(iter(_WEB_CACHE)))
        _WEB_CACHE[key] = (rows, cKDTree(pos[rows]))
    rows, tree = _WEB_CACHE[key]
    near = rows[tree.query_ball_point(pos[i], WEB_RADIUS)]
    own = getattr(snap, "central_id", None)
    gid = getattr(snap, "galaxy_id", None)
    if own is not None and gid is not None:
        near = near[gid[near] != own[i]]
    near = near[near != i]
    if len(near) == 0:
        return ()
    d = (pos[near] - pos[i]).astype(float)
    r = np.linalg.norm(d, axis=1)
    keep = r > 0.05
    d, r, near = d[keep], r[keep], near[keep]
    if len(r) == 0:
        return ()
    w = mv[near].astype(float) / r**2
    out = []
    for j in np.argsort(w)[::-1]:
        u = d[j] / r[j]
        if all(np.dot(u, o[:3]) < np.cos(np.deg2rad(45)) for o in out):
            out.append((*u, w[j] / w.max()))
        if len(out) == k:
            break
    return tuple(tuple(float(x) for x in o) for o in out)


_SFH_CACHE: dict = {}
_SFH_CACHE_SNAPS = 4


def prefetch_sfh(snap, rows, snap_table, hubble_h, omega_m) -> None:
    """Read the SFH bins of several galaxies (snapshot rows) in one go --
    a group's members before its HD build -- so each galaxy doesn't open
    the files on its own."""
    if getattr(snap, "sfh_bins", None) is not None:
        return
    if not getattr(snap, "has_sfh", False) or snap_table is None:
        return
    key = (snap.source_path, int(snap.snap_num))
    have = _SFH_CACHE.get(key, {})
    raw = [
        int(snap.sage_indices[i] if snap.sage_indices is not None else i)
        for i in rows
    ]
    need = sorted({r for r in raw if r not in have})
    if not need:
        return
    from visage.io.galaxy_reader import lightcone_sfh_bins, sfh_bins_for

    try:
        if getattr(snap, "snap_nums", None) is not None:
            # A lightcone: one file, each galaxy from its own snapshot.
            at = {
                r: int(snap.snap_nums[i])
                for r, i in zip(raw, rows, strict=True)
            }
            out = lightcone_sfh_bins(
                snap.source_path,
                need,
                [at[r] for r in need],
                snap_table.scale_factors,
                hubble_h,
                omega_m,
            )
        else:
            out = sfh_bins_for(
                snap.source_path,
                int(snap.snap_num),
                need,
                snap_table.scale_factors,
                hubble_h,
                omega_m,
            )
    except Exception:
        return
    if out is None:
        return
    if key not in _SFH_CACHE:
        while len(_SFH_CACHE) >= _SFH_CACHE_SNAPS:
            _SFH_CACHE.pop(next(iter(_SFH_CACHE)))
        _SFH_CACHE[key] = {}
    _SFH_CACHE[key].update(zip(need, out, strict=True))


def _sfh_bins(snap, i, snap_table, hubble_h, omega_m):
    """Galaxy i's SFH lookback bins, (2, n) raw, or None: from the
    snapshot if it carries them, else read from the file on demand."""
    bins = getattr(snap, "sfh_bins", None)
    if bins is not None:
        return bins[i] if i < len(bins) else None
    if not getattr(snap, "has_sfh", False) or snap_table is None:
        return None
    raw = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
    prefetch_sfh(snap, [i], snap_table, hubble_h, omega_m)
    return _SFH_CACHE.get((snap.source_path, int(snap.snap_num)), {}).get(raw)


def _bulge_history(sfh, bulge_raw: float):
    """SFH bins (2, n: disk, bulge; raw units) with the bulge's history
    made up to its mass.  Older SAGE26 outputs kept the stars mergers and
    disk instabilities moved into the bulge in the disk's history (fixed in
    SAGE26 since): the share of the disk's history that brings the bulge's
    total to BulgeMass moves over, those stars taken to have the disk's age
    mix -- as the lightcone photometry does.  A history already summing to
    BulgeMass is unchanged."""
    sfh = np.asarray(sfh, float)
    disk, bulge = sfh[0], sfh[1]
    sd = float(disk.sum())
    if sd <= 0 or bulge_raw <= 0:
        return sfh
    f = float(np.clip((bulge_raw - bulge.sum()) / sd, 0.0, 1.0))
    if f <= 0:
        return sfh
    return np.stack([disk * (1 - f), bulge + f * disk])


def _sfr_parts(snap, i) -> tuple[float, float]:
    """Disc and bulge star formation rates. A model that writes only a
    total (MIMIC's SAGE16) has no bulge rate, so HD draws all of it as
    the disc's star-forming light."""
    if getattr(snap, "sfr_split", True):
        return _field(snap, "sfr_disk", i), _field(snap, "sfr_bulge", i)
    return _field(snap, "sfr", i), 0.0


def _field(snap, name, i, default=0.0):
    arr = getattr(snap, name, None)
    if arr is None or i >= len(arr):
        return default
    return float(arr[i])


def cosmic_time_gyr(a: float, hubble_h: float, omega_m: float) -> float:
    """Age of a flat LCDM universe at scale factor `a`, Gyr."""
    ol = 1.0 - omega_m
    t_h = 9.7779 / hubble_h  # 1/H0 in Gyr
    return float(
        2.0
        / (3.0 * np.sqrt(ol))
        * t_h
        * np.arcsinh(np.sqrt(ol / omega_m) * max(a, 1e-4) ** 1.5)
    )


def _since_myr(snap, name: str, i: int, hubble_h, z, omega_m) -> float:
    """Myr since the event timed in `name`, or -1 if none.  SAGE26 writes
    the event's lookback time from z = 0, in Myr/h, so the time since it is
    that less the lookback time to the galaxy's own epoch.  A file whose
    `Units` say Gyr/h (SAGE16, as MIMIC writes it) holds the cosmic time of
    the event instead."""
    t = _extra(snap, name, i, -1.0)
    if t <= 0:
        return -1.0
    epoch = cosmic_time_gyr(1.0 / (1.0 + z), hubble_h, omega_m)
    units = (getattr(snap, "extra_units", None) or {}).get(name, "")
    if units.replace(" ", "") == "Gyr/h":
        return max(1e3 * (epoch - t / hubble_h), 0.0)
    now = cosmic_time_gyr(1.0, hubble_h, omega_m) - epoch
    return max(t / hubble_h - 1e3 * now, 0.0)


def sage_galaxy_from_snapshot(
    snap,
    i: int,
    hubble_h: float,
    snap_table=None,
    omega_m: float = 0.25,
) -> SageGalaxy:
    """One galaxy of a GalaxySnapshot, in the physical units the recipe uses.

    Snapshot masses are already in Msun; radii are Mpc/h (-> kpc).  Fields
    the loader doesn't name land raw in `snap.extra` (masses there are still
    1e10 Msun/h).  Missing optional fields read as zero, which simply turns
    the matching feature off.
    """
    kpc = 1e3 / hubble_h
    mass = 1e10 / hubble_h
    # The snapshot's redshift, and (satellites) the time since infall: SAGE
    # writes TimeOfInfall as the snapshot it became a satellite.
    z, t_inf, dt = 0.0, -1.0, 0.0
    if snap_table is not None:
        # (A lightcone's galaxies are each from their own snapshot.)
        sn = (
            snap.snap_of(i)
            if hasattr(snap, "snap_of")
            else int(getattr(snap, "snap_num", -1))
        )
        if 0 <= sn < snap_table.count:
            z = float(snap_table.snap_to_z(sn))
            if sn > 0:
                # The step from the previous snapshot (SAGE26's dT).
                dt = 1e3 * (
                    cosmic_time_gyr(
                        snap_table.snap_to_a(sn), hubble_h, omega_m
                    )
                    - cosmic_time_gyr(
                        snap_table.snap_to_a(sn - 1), hubble_h, omega_m
                    )
                )
            s_in = int(_field(snap, "time_of_infall", i))
            if 0 < s_in <= sn and int(_field(snap, "gal_type", i)) > 0:
                t_inf = cosmic_time_gyr(
                    snap_table.snap_to_a(sn), hubble_h, omega_m
                ) - cosmic_time_gyr(
                    snap_table.snap_to_a(s_in), hubble_h, omega_m
                )
    zs = getattr(snap, "redshifts", None)
    if zs is not None and i < len(zs):
        z = float(zs[i])  # its own redshift on the cone
    sfh = _sfh_bins(snap, i, snap_table, hubble_h, omega_m)
    if sfh is not None:
        sfh = _bulge_history(sfh, _field(snap, "bulge_mass", i) / mass)
    radial, height, vrot, shear = _radial(snap, i, hubble_h, z)
    rotation = _bulge_rotation(snap, i, hubble_h)
    return SageGalaxy(
        galaxy_index=int(_field(snap, "galaxy_id", i, i)),
        stellar_mass=_field(snap, "stellar_mass", i),
        bulge_mass=_field(snap, "bulge_mass", i),
        merger_bulge_mass=_field(snap, "merger_bulge_mass", i),
        instability_bulge_mass=_field(snap, "instability_bulge_mass", i),
        cold_gas=_field(snap, "cold_gas", i),
        h2_gas=_field(snap, "h2_mass", i),
        h1_gas=_field(snap, "h1_gas", i),
        metals_cold_gas=_field(snap, "metals_cold_gas", i),
        bh_mass=_field(snap, "bh_mass", i),
        sfr_disk=_sfr_parts(snap, i)[0],
        sfr_bulge=_sfr_parts(snap, i)[1],
        disk_radius_kpc=(
            _field(snap, "disk_radius", i)
            or _extra(snap, "StellarDiscScaleRadius", i)
        )
        * kpc,
        bulge_radius_kpc=_field(snap, "bulge_radius", i) * kpc,
        regime=int(_field(snap, "cgm_regime", i)),
        gtype=int(_field(snap, "gal_type", i)),
        hot_gas=_field(snap, "hot_gas", i),
        cgm_gas=_field(snap, "cgm_gas", i),
        rvir_kpc=_field(snap, "rvir", i) * kpc,
        metals_stellar_mass=_field(snap, "metals_stellar_mass", i),
        t_major_myr=_since_myr(
            snap, "TimeOfLastMajorMerger", i, hubble_h, z, omega_m
        ),
        t_minor_myr=_since_myr(
            snap, "TimeOfLastMinorMerger", i, hubble_h, z, omega_m
        ),
        qso_accretion=_extra(snap, "QuasarModeBHaccretionMass", i) * mass,
        dt_myr=dt,
        radio_accretion=_extra(snap, "RadioModeBHaccretionMass", i) * mass,
        radio_known="RadioModeBHaccretionMass"
        in (getattr(snap, "extra", None) or {}),
        radio_accretion_uncapped=_uncapped(snap, i, mass, dt),
        ics=_field(snap, "ics_mass", i),
        outflow_rate=_field(snap, "outflow_rate", i),
        mass_loading=_field(snap, "mass_loading", i, 1.5),
        mdot_stream=_extra(snap, "mdot_stream", i),
        cooling_log=_field(snap, "cooling", i),
        rcool_to_rvir=_extra(snap, "RcoolToRvir", i, -1.0),
        concentration=_field(snap, "concentration", i, 8.0),
        heating_log=_field(snap, "heating", i),
        redshift=z,
        ffb=int(_field(snap, "ffb_regime", i)),
        vel=tuple(_extra(snap, f"Vel{c}", i) for c in "xyz"),
        vmax=_field(snap, "vmax", i),
        vvir=_extra(snap, "Vvir", i),
        vel_disp=_extra(snap, "VelDisp", i),
        mvir=_field(snap, "mvir", i) * mass,
        infall_mvir=_extra(snap, "infallMvir", i) * mass,
        infall_stellar_mass=_extra(snap, "infallStellarMass", i) * mass,
        t_since_infall_gyr=t_inf,
        merge_type=int(_extra(snap, "mergeType", i)),
        merger_bulge_radius_kpc=_field(snap, "merger_bulge_radius", i) * kpc,
        instability_bulge_radius_kpc=(
            _field(snap, "instability_bulge_radius", i) * kpc
        ),
        metals_bulge=_field(snap, "metals_bulge_mass", i),
        metals_hot=_field(snap, "metals_hot_gas", i),
        metals_cgm=_field(snap, "metals_cgm_gas", i),
        metals_ics=_field(snap, "metals_ics", i),
        sfr_disk_z=_field(snap, "sfr_disk_z", i),
        ejected=_field(snap, "ejected_mass", i),
        ics_disrupt=_extra(snap, "ICS_disrupt", i) * mass,
        ics_accrete=_extra(snap, "ICS_accrete", i) * mass,
        r_heat_kpc=_extra(snap, "r_heat", i) * kpc,
        tcool_gyr=_extra(snap, "tcool", i),
        tff_gyr=_extra(snap, "tff", i),
        mdot_cool=_extra(snap, "mdot_cool", i),
        web=web_neighbours(snap, i),
        tau_v_ism=_sed_tau(snap, i, hubble_h),
        eta_ism=_sage_sed(snap, "EtaISM", i, -0.7),
        tau_disc=_disc_screen(snap, i, hubble_h),
        gas_tilt_deg=_gas_tilt(snap, i),
        cold_dust=_extra(snap, "ColdDust", i) * mass,
        hot_dust=_extra(snap, "HotDust", i) * mass,
        cgm_dust=_extra(snap, "CGMDust", i) * mass,
        disc_vrot=vrot,
        disc_shear=shear,
        sed_ratio=_sed_ratio(snap, i),
        sage_light=_sage_light(snap, i),
        **_young_old(snap, i),
        los=_los(snap, i),
        **_sed_parts(snap, i),
        radial=radial,
        disc_height_kpc=height,
        bulge_rotation=rotation,
        sfh_disk=() if sfh is None else tuple(float(v) * mass for v in sfh[0]),
        sfh_bulge=(
            () if sfh is None else tuple(float(v) * mass for v in sfh[1])
        ),
    )


# Observed-frame bands standing in for HD's B, V and I channels, first
# set the lightcone has.
SED_BANDS = (
    ("sdss_g", "sdss_r", "sdss_i"),
    ("des_g", "des_r", "des_i"),
    ("lsst_g", "lsst_r", "lsst_i"),
    ("ps1_g", "ps1_r", "ps1_i"),
)


def _sed_ratio(snap, i: int) -> tuple:
    """(f_I / f_V, f_B / f_V) from SAGE26's light: a lightcone galaxy's
    observed magnitudes, else its rest-frame ones (SAGE26's Mag_, as a
    box has them); () without them."""
    mags = getattr(snap, "sed_mags", None) or {}
    for (b, v, ir), frame in [(x, "obs") for x in SED_BANDS] + [
        (x, "rest") for x in SED_BANDS
    ]:
        keys = [f"mag_{frame}_{x}" for x in (b, v, ir)]
        if all(k in mags for k in keys):
            mb, mv, mi = (float(mags[k][i]) for k in keys)
            if not np.all(np.isfinite([mb, mv, mi])):
                return ()
            return (10 ** (-0.4 * (mi - mv)), 10 ** (-0.4 * (mb - mv)))
    return ()


def _flux(snap, key, i) -> float:
    """Flux from a lightcone magnitude, 0 if it has none."""
    mag = _extra(snap, key, i, np.inf)
    return float(10 ** (-0.4 * mag)) if np.isfinite(mag) else 0.0


def _sed_parts(snap, i: int) -> dict:
    """What a lightcone's photometry says of a galaxy's components, on HD's
    (B, V, I) bands: their colours, and shares of its light in V. Empty
    without disk and bulge magnitudes, or in a box."""
    if getattr(snap, "snap_nums", None) is None:
        return {}
    extra = getattr(snap, "extra", None)
    if extra is None:
        return {}
    for b, v, ir in SED_BANDS:
        if f"disk_mag_obs_{v}" not in extra:
            continue
        band = (b, v, ir)
        disk = [_flux(snap, f"disk_mag_obs_{x}", i) for x in band]
        bulge = [_flux(snap, f"bulge_mag_obs_{x}", i) for x in band]
        ics = [_flux(snap, f"ics_mag_obs_{x}", i) for x in band]
        host = disk[1] + bulge[1]
        if host <= 0:
            return {}

        def ratio(f):
            return (f[2] / f[1], f[0] / f[1]) if min(f) > 0 else ()

        # Halpha as a share of the V band's light, across the r band's
        # width (R = 1387 A; Fukugita et al. 1996).
        ha = _extra(snap, "LineFlux_Halpha", i, 0.0)
        f_nu = host * 3631e-23
        band_flux = f_nu * 2.998e18 / 6165.0**2 * 1387.0
        return {
            "sed_disk": ratio(disk),
            "sed_bulge": ratio(bulge),
            "sed_ics": ratio(ics),
            "bulge_share": bulge[1] / host,
            "ics_share": ics[1] / host,
            "ha_share": float(ha / band_flux) if ha > 0 else 0.0,
            "lum_v": host * float(np.sum(snap.positions[i] ** 2)),
        }
    return {}


def toomre_q(prof: dict, redshift: float) -> np.ndarray:
    """Two-fluid Toomre Q of one galaxy's annuli, as SAGE26 finds it (Romeo
    & Wiegert 2011), with kappa from the rotation curve and the gas at
    11 + 11.3 z km/s."""
    r = prof["r"][0]
    rr = np.maximum(r, 1e-4)
    if len(rr) < 2 or np.any(np.diff(rr) <= 0):
        return np.zeros(0)  # (annuli without a disc: no Q)
    v = 0.5 * (prof["vcirc"][0][1:] + prof["vcirc"][0][:-1])
    slope = np.gradient(np.log(np.maximum(v, 1.0)), np.log(rr))
    kappa = np.sqrt(np.maximum(2 * (v / rr) ** 2 * (1 + slope), 1e-6))
    sig = np.maximum(prof["sigma"][0], 1.0)
    cs = 11.0 + 11.3 * max(redshift, 0.0)
    g = 4.30e-6  # kpc (km/s)^2 / Msun
    q_s = sig * kappa / (3.36 * g * np.maximum(prof["stars"][0] * 1e6, 1.0))
    q_g = cs * kappa / (np.pi * g * np.maximum(prof["gas"][0] * 1e6, 1.0))
    w = 2 * sig * cs / (sig**2 + cs**2)
    return np.where(
        q_g >= q_s, 1 / (w / q_g + 1 / q_s), 1 / (1 / q_g + w / q_s)
    )


def disc_height_kpc(prof: dict, half_mass_kpc: float) -> float:
    """Stellar disc height at its half-mass radius: sigma^2 / (pi G Sigma),
    a self-gravitating isothermal sheet (Spitzer 1942)."""
    k = int(np.argmin(np.abs(prof["r"][0] - half_mass_kpc)))
    surface = max(float(prof["stars"][0][k]) * 1e6, 1.0)
    return float(prof["sigma"][0][k]) ** 2 / (np.pi * 4.30e-6 * surface)


def _radial(snap, i: int, hubble_h: float, redshift: float) -> tuple:
    """Disc profiles for HD, () for a run without annuli, and the stellar
    disc's height (kpc, 0 if unknown): radii (kpc), surface densities of
    stars, HI, H2 and star formation, then as the run has them dust and
    Toomre Q (empty if not)."""
    path = getattr(snap, "source_path", "")
    extra = getattr(snap, "extra", None) or {}
    if not path or "StellarDiscScaleRadius" not in extra:
        return (), 0.0, 0.0, 0.0
    from visage.io.family_binary import radial_profiles

    row = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
    p = radial_profiles(path, int(snap.snap_num), row, hubble_h)
    if p is None:  # no annuli in this file
        return (), 0.0, 0.0, 0.0
    # The model's disc radius sets the size, the annuli the shape.
    scale = _extra(snap, "StellarDiscScaleRadius", i)
    radius = _field(snap, "disk_radius", i)
    stretch = radius / scale if scale > 0 and radius > 0 else 1.0
    rows = [p[k][0] for k in ("r", "stars", "hi", "h2", "sfr")]
    rows[0] = rows[0] * stretch
    rows.append(p["dust"][0] if "dust" in p else ())
    height = vrot = shear = 0.0
    if "vcirc" in p and len(p.get("edges", [()])[0]) > 2:
        # The disc's rotation at 2.2 scale lengths (its peak for an
        # exponential disc), and the shear there, 1 - dlnV/dlnR: at
        # SAGE26's DiskRadius, the disc's physical size (the annuli's own
        # scale radius is far smaller, and its rotation is the compact
        # annulus disc's).
        e, vc = np.asarray(p["edges"][0], float), np.asarray(p["vcirc"][0])
        ok = (e > 0) & (vc > 0) & (vc < 1000)
        r22 = 2.2 * radius * 1e3 / hubble_h
        if ok.sum() > 3 and e[ok].min() < r22 < e[ok].max():
            lr, lv = np.log(e[ok]), np.log(vc[ok])
            vrot = float(np.exp(np.interp(np.log(r22), lr, lv)))
            slope = np.interp(np.log(r22), lr, np.gradient(lv, lr))
            shear = float(np.clip(1.0 - slope, 0.0, 2.0))
    if "vcirc" in p and "sigma" in p:
        rows.append(toomre_q(p, redshift))
        half = _extra(snap, "StellarDiscHalfMassRadius", i) * 1e3 / hubble_h
        if half > 0:
            height = disc_height_kpc(p, half) * stretch
    else:
        rows.append(())
    return tuple(tuple(float(v) for v in x) for x in rows), height, vrot, shear


def _disc_screen(snap, i: int, hubble_h: float) -> float:
    """A disc in annuli: the depth HD scales the annuli's dust map to.
    SAGE26's own (TauV_ISM) with its SED; without SAGE26's SED, HD's own
    estimate from the annuli (disc_screen); -1 without annuli, or when
    SAGE26's SED has no dust."""
    extra = getattr(snap, "extra", None) or {}
    path = getattr(snap, "source_path", "")
    if not path or "StellarDiscScaleRadius" not in extra:
        return -1.0
    if _has_sed(snap):
        return _sed_tau(snap, i, hubble_h)
    from visage.io.family_binary import radial_profiles

    row = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
    p = radial_profiles(path, int(snap.snap_num), row, hubble_h)
    if p is None:  # no annuli in this file
        return -1.0
    gal = type("G", (), {})()
    gal.cold_gas = _field(snap, "cold_gas", i)
    gal.metals_cold_gas = _field(snap, "metals_cold_gas", i)
    gal.h2_gas = _field(snap, "h2_mass", i)
    gal.sfr_disk, gal.sfr_bulge = _sfr_parts(snap, i)
    return disc_screen(
        p,
        _field(snap, "bulge_mass", i),
        _field(snap, "bulge_radius", i) * 1e3 / hubble_h,
        gal,
    )


def disc_screen(
    prof: dict, bulge_mass: float, bulge_r_kpc: float, gal
) -> float:
    """HD's own face-on V-band optical depth of a disc in annuli (runs
    without SAGE26's SED): each annulus a screen of its own dust
    (DustySAGE's DiscDust, or else the galaxy's dust-to-gas ratio times
    the annulus's gas; visage.hd.own_dust), weighted by its share of the
    old stars, bulge included: -ln sum(share e^-tau).  -1 if the disc has
    no gas or stars to weigh."""
    from visage.hd import own_dust as od
    from visage.sed import dust as dm

    edges = np.asarray(prof["edges"][0], float)
    area = np.pi * np.diff(edges**2) * 1e6  # pc^2
    stars = np.asarray(prof["stars"][0], float) * area
    if "dust" in prof:
        dust = np.asarray(prof["dust"][0], float) * area
    else:
        delta = float(
            od.cold_dust_ratio(
                np.array([gal.cold_gas]),
                np.array([gal.metals_cold_gas]),
                np.array([gal.h2_gas]),
                np.array([gal.sfr_disk + gal.sfr_bulge]),
            )[0]
        )
        dust = delta * np.asarray(prof["gas"][0], float) * area
    if stars.sum() + bulge_mass <= 0 or dust.sum() <= 0:
        return -1.0
    share = dm.annulus_shares(
        stars[None],
        np.array([bulge_mass]),
        np.array([bulge_r_kpc]),
        edges[None],
    )[0]
    tau = od.annulus_tau(dust[None], edges[None], np.ones(1))[0][0]
    return float(-np.log(np.sum(share * np.exp(-tau))))


def _gas_tilt(snap, i: int) -> float:
    """Angle (deg) between a disc's gas and stars' spins, from its annuli
    (SpinGas, SpinStars); -1 for a run without them."""
    extra = getattr(snap, "extra", None) or {}
    if (
        not getattr(snap, "source_path", "")
        or "StellarDiscScaleRadius" not in extra
    ):
        return -1.0
    from visage.io.family_binary import radial_profiles

    row = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
    p = radial_profiles(snap.source_path, int(snap.snap_num), row, 1.0) or {}
    if "spin_dot" not in p:
        return -1.0
    return float(np.degrees(np.arccos(np.clip(p["spin_dot"][0], -1.0, 1.0))))


def _bulge_rotation(snap, i: int, hubble_h: float) -> float:
    """The merger bulge's j / (r sigma), 0 for a run without it."""
    from visage.scene.disc_sprites import rotation

    extra = getattr(snap, "extra", None) or {}
    sigma = _extra(snap, "VelDispMergerBulge", i)
    radius = _field(snap, "merger_bulge_radius", i)
    if not getattr(snap, "source_path", "") or sigma <= 0 or radius <= 0:
        return 0.0
    if "StellarDiscScaleRadius" not in extra:
        return 0.0
    from visage.io.family_binary import radial_profiles

    row = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
    p = (
        radial_profiles(snap.source_path, int(snap.snap_num), row, hubble_h)
        or {}
    )
    if "bulge_j" not in p:
        return 0.0
    return float(
        rotation(p["bulge_j"], np.array([radius]), np.array([sigma]))[0]
    )


def _sage_sed(snap, name: str, i: int, default: float) -> float:
    """A column of SAGE26's SED (MentariSEDOn) for row `i`: in a cone with
    the others, in a box from its SED files."""
    v = _extra(snap, name, i, np.nan)
    if not np.isfinite(v):
        arr = (getattr(snap, "sage_sed", None) or {}).get(name)
        v = float(arr[i]) if arr is not None and i < len(arr) else np.nan
    return v if np.isfinite(v) else default


def _young_old(snap, i: int) -> dict:
    """sed_young, sed_old: SAGE26's young and old stars' colours (its
    SpectrumYoung and SpectrumOld), as observed on a cone, at rest in a
    box; {} without them."""
    from visage.sed.spectrum import galaxy_young_old

    path = getattr(snap, "source_path", "")
    if not path or not _sage_light(snap, i):
        return {}
    row = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
    if getattr(snap, "snap_nums", None) is not None:
        z = _extra(snap, "redshift_observed", i, np.nan)
        if not np.isfinite(z):
            z = float(snap.redshifts[i]) if snap.redshifts is not None else 0.0
        young, old = galaxy_young_old(path, row, z=max(z, 0.0))
    else:
        young, old = galaxy_young_old(path, row, snap_num=int(snap.snap_num))
    return {"sed_young": young, "sed_old": old}


def _has_sed(snap) -> bool:
    """Whether the run behind `snap` has SAGE26's SED (MentariSEDOn)."""
    extra = getattr(snap, "extra", None) or {}
    return bool(
        getattr(snap, "sed_mags", None)
        or getattr(snap, "sage_sed", None)
        or "TauV_ISM" in extra
    )


def _sed_tau(snap, i: int, hubble_h: float) -> float:
    """V-band optical depth of the galaxy's diffuse ISM: SAGE26's own
    (Mentari's TauV_ISM) with its SED; without SAGE26's SED, HD's own
    estimate from a cone's ColdDust, else -1 (HD's own from its gas)."""
    tau = _sage_sed(snap, "TauV_ISM", i, -1.0)
    if tau >= 0:
        return tau
    on_cone = getattr(snap, "snap_nums", None) is not None
    extra = getattr(snap, "extra", None) or {}
    if not _has_sed(snap) and on_cone and "ColdDust" in extra:
        return _dusty_tau(snap, i, hubble_h)
    return -1.0


def _dusty_tau(snap, i: int, h: float) -> float:
    """HD's own face-on optical depth from DustySAGE's cold dust (runs
    without SAGE26's SED; visage.hd.own_dust). Masses and radii raw."""
    from visage.hd import own_dust as od

    m_dust = _extra(snap, "ColdDust", i) * 1e10 / h
    radius = _field(snap, "disk_radius", i) * 1e3 / h
    if m_dust <= 0 or radius <= 0:
        return 0.0
    tau, _ = od.tau_eta_ism(od.sigma_dust(m_dust, radius, 1.0))
    return float(tau)


def _sage_light(snap, i: int) -> bool:
    """Whether SAGE26 gives this galaxy's light (any of its magnitudes)."""
    mags = getattr(snap, "sed_mags", None) or {}
    return any(
        np.isfinite(v[i])
        for k, v in mags.items()
        if k.startswith(("mag_rest_", "mag_obs_")) and i < len(v)
    )


def _los(snap, i: int) -> tuple:
    """Unit vector from a lightcone galaxy to the observer at the cone's
    apex (the origin); () in a box."""
    if getattr(snap, "snap_nums", None) is None:
        return ()
    p = np.asarray(snap.positions[i], float)
    n = float(np.linalg.norm(p))
    return tuple(float(v) for v in -p / n) if n > 0 else ()


def spin_vector(snap, i: int) -> np.ndarray | None:
    """Unit spin axis: the stellar disc's with annuli, else from
    Spinx/y/z, or None if the output has none."""
    extra = getattr(snap, "extra", None) or {}
    if getattr(snap, "source_path", "") and "StellarDiscScaleRadius" in extra:
        from visage.io.family_binary import radial_profiles

        row = int(snap.sage_indices[i] if snap.sage_indices is not None else i)
        p = (
            radial_profiles(snap.source_path, int(snap.snap_num), row, 1.0)
            or {}
        )
        v = p["spin_stars"][0] if "spin_stars" in p else np.zeros(3)
        if np.linalg.norm(v) > 0:
            return v / np.linalg.norm(v)
    v = np.array([_extra(snap, f"Spin{c}", i) for c in "xyz"])
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else None
