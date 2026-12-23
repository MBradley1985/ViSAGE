from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from visage.io.galaxy_reader import GalaxySnapshot
from visage.io.halo_reader import HaloSnapshot


@dataclass
class LightconeSnapshot:
    """Everything ViSAGE needs to render a lightcone through the normal
    Model/Scene/UI stack.

    A lightcone is a *flat* HDF5 point cloud in observer-frame coordinates,
    spanning all redshifts at once — no periodic box, no per-snapshot groups.
    But every SAGE field (incl. host-halo properties: Mvir/Rvir/Vmax/Vvir/Type/
    CentralGalaxyIndex) is inlined, so we can build a full GalaxySnapshot AND a
    HaloSnapshot (host haloes from the Type==0 centrals) exactly as Explore
    mode does — no tree-file reads, no coordinate transform (positions are
    already observer-frame).
    """

    galaxies: GalaxySnapshot
    halos: HaloSnapshot
    snapnum: np.ndarray  # (N,) int — per-galaxy source snapshot (time/z shell)
    halo_snapnum: np.ndarray  # (H,) int — per-host-halo source snapshot
    redshift: np.ndarray  # (N,) float — per-galaxy cosmological redshift
    hubble_h: float
    bounds: np.ndarray  # (2, 3) float — [min_xyz, max_xyz] Mpc/h
    box_extent: float  # largest axis span (Mpc/h) — used for camera/box math
    present_fields: set  # raw HDF5 field names present (for fields_available)
    a_list_path: str | None  # SAGE scale-factor list, if resolvable on disk
    header: dict
    source_path: str
    # Every snapshot's redshift and Omega_m, from the copied SAGE header
    # (None if it has none).
    snap_redshifts: np.ndarray | None = None
    omega_m: float | None = None

    @property
    def count(self) -> int:
        return self.galaxies.count


def _open_ro(path: Path) -> h5py.File:
    """Open read-only, disabling file locking when supported — lightcone files
    often live on temp/network filesystems where locking fails spuriously."""
    try:
        return h5py.File(path, "r", locking=False)
    except (TypeError, ValueError):
        return h5py.File(path, "r")


def _find(f: h5py.File, name: str) -> str | None:
    """Case-insensitive field lookup (pass-through fields are CamelCase,
    computed fields lowercase)."""
    if name in f:
        return name
    low = name.lower()
    for k in f.keys():
        if k.lower() == low:
            return k
    return None


def _read_hubble_h(f: h5py.File) -> float:
    for grp_name in ("SageOutputHeader", "Header"):
        if grp_name in f:
            grp = f[grp_name]
            sim = grp.get("Simulation") if hasattr(grp, "get") else None
            for holder in (sim, grp):
                if holder is None:
                    continue
                for key in holder.attrs:
                    if key.lower() in ("hubble_h", "hubble_constant", "h0"):
                        try:
                            return float(np.asarray(holder.attrs[key]))
                        except (TypeError, ValueError):
                            pass
    if "cosmology" in f:
        cg = f["cosmology"]
        for key in ("hubble_constant", "hubble_h", "h"):
            k = _find(cg, key) if hasattr(cg, "keys") else None
            if k is not None:
                try:
                    return float(np.asarray(cg[k][()]))
                except (TypeError, ValueError):
                    pass
    return 0.73


def _resolve_a_list(f: h5py.File) -> str | None:
    """Find the SAGE scale-factor list path recorded in the copied header."""
    for grp_name in ("SageOutputHeader", "Header"):
        if grp_name in f:
            grp = f[grp_name]
            for holder in (grp.get("Simulation"), grp):
                if holder is None:
                    continue
                for key in holder.attrs:
                    if key.lower() in ("filewithsnaplist", "snaplist"):
                        val = holder.attrs[key]
                        if isinstance(val, (bytes, np.bytes_)):
                            val = val.decode(errors="replace")
                        if val and Path(str(val)).is_file():
                            return str(val)
    return None


VERBOSE = True

# Per-galaxy fields HD and the selection card use beyond GalaxySnapshot's
# own, read into `GalaxySnapshot.extra` (whole columns, on first use).
EXTRA_FIELDS = (
    "Spinx",
    "Spiny",
    "Spinz",
    "Velx",
    "Vely",
    "Velz",
    "VelDisp",
    "TimeOfLastMajorMerger",
    "TimeOfLastMinorMerger",
    "QuasarModeBHaccretionMass",
    "RadioModeBHaccretionMass",
    "RadioModeBHaccretionMassUncapped",
    "mdot_stream",
    "RcoolToRvir",
    "infallMvir",
    "infallStellarMass",
    "mergeType",
    "ICS_disrupt",
    "ICS_accrete",
    "r_heat",
    "tcool",
    "tff",
    "mdot_cool",
    # Runs with annuli and their own dust.
    "StellarDiscScaleRadius",
    "StellarDiscHalfMassRadius",
    "GasDiscHalfMassRadius",
    "VelDispBulge",
    "ColdDust",
    "HotDust",
    "CGMDust",
    "EjectedDust",
    "DustFormationRate",
    "DustGrowthRate",
    "DustDestructionRate",
    # Where it is on the sky.
    "ra",
    "dec",
    "distance",
    "redshift_observed",
    # Dust and lines from the photometry (visage.sed).
    "TauV_ISM",
    "LineFlux_Halpha",
    "CosInclination",
    "DustMassCold",
    "DustToGas",
    "FibreLight",
    "W50_HI",
    "LDust",
)


def _fits_float32(col: np.ndarray) -> bool:
    finite = np.abs(col[np.isfinite(col)])
    return not len(finite) or finite.max() <= np.finfo(np.float32).max


class LazyColumns(dict):
    """`GalaxySnapshot.extra` for a lightcone: each field is read from the
    file (the kept rows) the first time it is asked for, so a cone of
    millions of galaxies doesn't hold columns nothing looks at."""

    def __init__(self, path, rows: np.ndarray, names) -> None:
        super().__init__()
        self._path = Path(path)
        self._rows = rows
        self._names = {n.lower(): n for n in names}

    def _load(self, name):
        if dict.__contains__(self, name):
            return dict.__getitem__(self, name)
        actual = self._names.get(str(name).lower())
        if actual is None:
            return None
        try:
            with _open_ro(self._path) as f:
                col = np.asarray(f[actual][:])[self._rows]
        except Exception:
            return None
        if col.ndim != 1:
            return None
        # (Luminosities in erg/s pass float32's range: those stay float64.)
        if col.dtype.kind == "f" and _fits_float32(col):
            col = col.astype(np.float32)
        dict.__setitem__(self, name, col)
        return col

    def get(self, name, default=None):
        col = self._load(name)
        return default if col is None else col

    def __getitem__(self, name):
        col = self._load(name)
        if col is None:
            raise KeyError(name)
        return col

    def __contains__(self, name) -> bool:
        return str(name).lower() in self._names

    def keys(self):
        return list(self._names.values())

    def items(self):
        return [(k, self[k]) for k in self.keys()]

    def __iter__(self):
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self._names)


def load_lightcone_snapshot(
    path: str | Path,
    min_stellar_mass: float = 0.0,
    min_halo_mass: float = 1.0e10,
    max_galaxies: int | None = None,
    min_particles: int | None = None,
) -> LightconeSnapshot:
    """Read a flat ``cli_lightcone`` HDF5 file into galaxies + haloes."""
    path = Path(path)
    if VERBOSE:
        print(f"  Lightcone: reading {path.name} ...")
    with _open_ro(path) as f:
        present = set(f.keys())

        def raw(name, dtype=np.float64):
            actual = _find(f, name)
            return None if actual is None else np.asarray(f[actual][:], dtype)

        posx, posy, posz = raw("Posx"), raw("Posy"), raw("Posz")
        if posx is None or posy is None or posz is None:
            raise KeyError(
                f"{path} is not a lightcone file (missing Posx/Posy/Posz)"
            )
        n_all = len(posx)
        hubble_h = _read_hubble_h(f)
        snap_z, omega_m = _read_snap_redshifts(f)
        part_mass = _read_particle_mass(f)
        phot = {}
        if "PhotometryHeader" in f:
            for k, v in f["PhotometryHeader"].attrs.items():
                if isinstance(v, (bytes, np.bytes_)):
                    v = v.decode(errors="replace")
                phot[k] = v.item() if hasattr(v, "item") else v
        a_list_path = _resolve_a_list(f)
        mfac = 1.0e10 / max(hubble_h, 1e-6)

        # Read every field we need at full length (None if absent).
        cols = {name: raw(name) for name in _RAW_FIELDS}
        cols["Posx"], cols["Posy"], cols["Posz"] = posx, posy, posz

        # Synthetic photometry (visage.sed), if this cone has been run
        # through it — dataset names are data-dependent (whichever bands/
        # frames the user picked), so discover them rather than hardcode.
        sed_names = sorted(
            n for n in present if n.startswith(("mag_rest_", "mag_obs_"))
        )
        sed_cols = {name: raw(name, np.float32) for name in sed_names}
        # (Cones photometered before ViSAGE knew SAGE26 writes no spectrum
        # below MentariSpectraMinLogMass hold ~701 there, zero flux: no
        # light.)
        for v in sed_cols.values():
            if v is not None:
                v[v > 90] = np.nan
        # SAGE26's own rest-frame magnitudes (MentariSEDOn: Mag_<band>,
        # carried in by LightSAGE), where ViSAGE's photometry hasn't
        # written that band: colours with no further work.
        from visage.sed.filters import mentari_band

        for name in sorted(n for n in present if n.startswith("Mag_")):
            key = f"mag_rest_{mentari_band(name[4:])}"
            if key not in sed_cols:
                sed_cols[key] = raw(name, np.float32)
        stellar_raw = cols.get("StellarMass")
        stellar_mass_all = (
            stellar_raw * mfac if stellar_raw is not None else np.zeros(n_all)
        )
        # A sample of galaxies with no masses (MIMIC's HOD), as the box's
        # header says: none is cut by stellar mass.
        misc = f.get("SageOutputHeader/Misc")
        massless = bool(
            misc is not None and misc.attrs.get("massless_galaxies")
        )

        header = {
            k: (
                v.decode(errors="replace")
                if isinstance(v, (bytes, np.bytes_))
                else (v.item() if hasattr(v, "item") else v)
            )
            for k, v in (
                f["LightconeOutputHeader"].attrs.items()
                if "LightconeOutputHeader" in f
                else []
            )
        }

    # ── Select galaxies: stellar-mass floor, then downsample for speed ──
    keep = stellar_mass_all >= float(min_stellar_mass)
    if massless:
        keep = np.ones(n_all, dtype=bool)
    elif min_particles and part_mass and cols.get("Mvir") is not None:
        # Resolution (visage.utils.resolution): haloes of at least
        # min_particles particles, galaxies from the stellar mass that
        # resolves them in each snapshot shell.
        cut = _resolved_cuts(
            stellar_mass_all,
            cols["Mvir"] / part_mass,
            cols.get("Type"),
            cols.get("SnapNum"),
            min_particles,
        )
        keep &= stellar_mass_all >= cut
        min_halo_mass = min_particles * part_mass * mfac
        if VERBOSE:
            print(
                f"  Lightcone: resolved haloes >= {min_particles} particles "
                f"(>= {min_halo_mass:.2e} Msun); galaxies from M* = "
                f"{np.nanmin(cut):.2e}-{np.nanmax(cut):.2e} Msun by shell"
            )
    idx = np.where(keep)[0]
    # max_galaxies=None → keep every galaxy (no downsample).
    if max_galaxies is not None and len(idx) > max_galaxies:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(idx, max_galaxies, replace=False))
    n = len(idx)

    def col(name, dtype=np.float64, mass=False):
        v = cols.get(name)
        if v is None:
            return np.zeros(n, dtype=dtype)
        out = v[idx].astype(dtype)
        return out * mfac if mass else out

    positions = np.column_stack(
        [cols["Posx"][idx], cols["Posy"][idx], cols["Posz"][idx]]
    ).astype(np.float32)

    z32 = lambda: np.zeros(n, dtype=np.float32)  # noqa: E731
    sfr_disk = col("SfrDisk", np.float32)
    sfr_bulge = col("SfrBulge", np.float32)
    # A model writing one total SFR (MIMIC's SAGE16), not disc and bulge.
    sfr_split = cols.get("SfrDisk") is not None or (
        cols.get("StarFormationRate") is None
    )
    sfr = (
        (sfr_disk + sfr_bulge)
        if sfr_split
        else col("StarFormationRate", np.float32)
    ).astype(np.float32)
    stellar_mass = col("StellarMass", np.float32, mass=True)
    ssfr = (sfr / np.where(stellar_mass > 0, stellar_mass, np.inf)).astype(
        np.float32
    )

    galaxies = GalaxySnapshot(
        omega_m=float(omega_m) if omega_m else 0.3,
        box_size=None,
        positions=positions,
        stellar_mass=stellar_mass,
        mvir=col("Mvir", np.float32),  # raw 10^10 Msun/h (as galaxy_reader)
        rvir=col("Rvir", np.float32),  # Mpc/h
        sfr=sfr,
        ssfr=ssfr,
        cold_gas=col("ColdGas", np.float32, mass=True),
        bulge_mass=col("BulgeMass", np.float32, mass=True),
        gal_type=col("Type", np.int32),
        bh_mass=col("BlackHoleMass", np.float32, mass=True),
        ics_mass=col("IntraClusterStars", np.float32, mass=True),
        ffb_regime=col("FFBRegime", np.int32),
        cgm_regime=col("Regime", np.int32),
        central_mvir=col("CentralMvir", np.float32, mass=True),
        h2_mass=col("H2gas", np.float32, mass=True),
        cgm_gas=col("CGMgas", np.float32, mass=True),
        hot_gas=col("HotGas", np.float32, mass=True),
        galaxy_id=col("GalaxyIndex", np.int64),
        central_id=col("CentralGalaxyIndex", np.int64),
        time_of_infall=col("TimeOfInfall", np.int32),
        mean_age=z32(),  # per-galaxy age across the cone is not computed
        len_particles=col("Len", np.int32),
        vmax=col("Vmax", np.float32),
        concentration=col("Concentration", np.float32),
        spin=z32(),  # lightcone stores Spinx/y/z, not a scalar Spin
        disk_radius=col("DiskRadius", np.float32),
        bulge_radius=col("BulgeRadius", np.float32),
        merger_bulge_mass=col("MergerBulgeMass", np.float32, mass=True),
        merger_bulge_radius=col("MergerBulgeRadius", np.float32),
        instability_bulge_mass=col(
            "InstabilityBulgeMass", np.float32, mass=True
        ),
        instability_bulge_radius=col("InstabilityBulgeRadius", np.float32),
        h1_gas=col("H1gas", np.float32, mass=True),
        ejected_mass=col("EjectedMass", np.float32, mass=True),
        outflow_rate=col("OutflowRate", np.float32),
        mass_loading=col("MassLoading", np.float32),
        cooling=col("Cooling", np.float32),
        heating=col("Heating", np.float32),
        sfr_bulge=sfr_bulge,
        sfr_disk=sfr_disk,
        sfr_bulge_z=col("SfrBulgeZ", np.float32),
        sfr_disk_z=col("SfrDiskZ", np.float32),
        metals_cold_gas=col("MetalsColdGas", np.float32, mass=True),
        metals_stellar_mass=col("MetalsStellarMass", np.float32, mass=True),
        metals_bulge_mass=col("MetalsBulgeMass", np.float32, mass=True),
        metals_hot_gas=col("MetalsHotGas", np.float32, mass=True),
        metals_ejected_mass=col("MetalsEjectedMass", np.float32, mass=True),
        metals_ics=col("MetalsIntraClusterStars", np.float32, mass=True),
        metals_cgm_gas=col("MetalsCGMgas", np.float32, mass=True),
        sage_indices=idx.astype(np.int64),
        snap_num=0,
        source_path=str(path),
        has_sfh=bool({"SFHMassDisk", "SFHMassBulge"} <= present),
        sfr_split=sfr_split,
        extra=LazyColumns(
            path,
            idx,
            [
                n
                for n in present
                if n.lower() in _EXTRA_LOWER or n.startswith(_PART_PREFIXES)
            ],
        ),
        sed_mags={
            name: values[idx].astype(np.float32)
            for name, values in sed_cols.items()
            if values is not None
        },
    )

    # Per-galaxy time/redshift (drives the "highlight shell" navigation).
    snapnum = col("SnapNum", np.int32)
    redshift = cols.get("redshift_cosmological")
    if redshift is None:
        redshift = cols.get("redshift_observed")
    redshift = (
        redshift[idx].astype(np.float64)
        if redshift is not None
        else np.zeros(n)
    )
    galaxies.snap_nums = snapnum
    galaxies.photometry = phot
    galaxies.redshifts = redshift

    # ── Host haloes from the Type==0 centrals ──────────────────────────
    halos, central_idx = _build_halos(galaxies, min_halo_mass, hubble_h)
    halo_snapnum = snapnum[central_idx].astype(np.int32)

    if n:
        bounds = np.vstack([positions.min(0), positions.max(0)]).astype(
            np.float64
        )
        box_extent = float(np.max(bounds[1] - bounds[0])) or 1.0
    else:
        bounds = np.zeros((2, 3), dtype=np.float64)
        box_extent = 1.0

    if VERBOSE:
        print(
            f"  Lightcone: {n:,} galaxies, {halos.count:,} host haloes "
            f"(of {n_all:,}; h={hubble_h})"
        )

    return LightconeSnapshot(
        galaxies=galaxies,
        halos=halos,
        snapnum=snapnum.astype(np.int32),
        halo_snapnum=halo_snapnum,
        redshift=redshift,
        hubble_h=hubble_h,
        bounds=bounds,
        box_extent=box_extent,
        present_fields=present,
        a_list_path=a_list_path,
        header=header,
        source_path=str(path),
        snap_redshifts=snap_z,
        omega_m=omega_m,
    )


def _read_particle_mass(f: h5py.File) -> float | None:
    """The simulation's particle mass (10^10 Msun/h) from the SAGE header
    the cone carries, or None."""
    sim = f.get("SageOutputHeader/Simulation")
    if sim is None:
        return None
    for key in sim.attrs:
        if key.lower() in ("particle_mass", "partmass"):
            try:
                v = float(np.asarray(sim.attrs[key]))
            except (TypeError, ValueError):
                return None
            return v if v > 0 else None
    return None


def _resolved_cuts(stellar_mass, halo_particles, gtype, snapnum, n):
    """Per galaxy, the stellar mass its snapshot shell is resolved from
    (visage.utils.resolution); a shell with too few centrals to tell
    takes the whole cone's value."""
    from visage.utils.resolution import resolved_stellar_mass

    sm = np.asarray(stellar_mass, float)
    cen = (
        np.asarray(gtype) == 0 if gtype is not None else np.ones(len(sm), bool)
    )
    whole = resolved_stellar_mass(sm, halo_particles, cen, n) or 0.0
    out = np.full(len(sm), whole)
    if snapnum is None:
        return out
    snapnum = np.asarray(snapnum).astype(int)
    for s in np.unique(snapnum):
        m = snapnum == s
        v = resolved_stellar_mass(sm[m], halo_particles[m], cen[m], n)
        if v is not None:
            out[m] = v
    return out


def _read_snap_redshifts(f: h5py.File):
    """(redshift of every snapshot, Omega_m) from the SAGE header the cone
    carries, each None if missing."""
    z = om = None
    hdr = f.get("SageOutputHeader")
    if hdr is None:
        return z, om
    ds = hdr.get("snapshot_redshifts")
    if isinstance(ds, h5py.Dataset) and ds.ndim == 1 and len(ds):
        z = np.asarray(ds[:], np.float64)
    sim = hdr.get("Simulation")
    if sim is not None:
        for key in sim.attrs:
            if key.lower() in ("omega_matter", "omega_m", "omega"):
                try:
                    om = float(np.asarray(sim.attrs[key]))
                except (TypeError, ValueError):
                    pass
    return z, om


def _build_halos(
    gal: GalaxySnapshot, min_halo_mass: float, hubble_h: float = 0.73
) -> tuple[HaloSnapshot, np.ndarray]:
    """Build a HaloSnapshot from the central (Type==0) galaxies — mirroring
    Explore's halo layer, sourced from the lightcone's inlined halo properties.
    Returns (halos, central_indices) so callers can align per-halo metadata
    (e.g. SnapNum) to the halo set."""
    if gal.count == 0:
        return HaloSnapshot.empty(0), np.empty(0, dtype=np.int64)

    h = hubble_h
    central = gal.gal_type == 0
    cen_mass = gal.mvir.astype(np.float64) * 1.0e10 / h  # raw→Msun for the cut
    keep = central & (cen_mass >= float(min_halo_mass))
    ci = np.where(keep)[0]

    positions = gal.positions[ci]
    masses = cen_mass[ci].astype(np.float32)
    vmax = gal.vmax[ci].astype(np.float32)
    rvir = gal.rvir[ci].astype(np.float32)
    # Vvir isn't a GalaxySnapshot field; approximate from Mvir/Rvir if needed.
    with np.errstate(divide="ignore", invalid="ignore"):
        # Vvir = sqrt(G Mvir / Rvir); G in (Mpc/h)(km/s)^2 / (Msun/h) = 4.301e-9
        mvir_h = gal.mvir[ci].astype(np.float64) * 1.0e10  # Msun/h
        rvir_h = np.maximum(gal.rvir[ci].astype(np.float64), 1e-6)  # Mpc/h
        vvir = np.sqrt(4.301e-9 * mvir_h / rvir_h).astype(np.float32)
    vvir = np.nan_to_num(vvir, nan=0.0, posinf=0.0, neginf=0.0)

    halos = HaloSnapshot(
        positions=positions.astype(np.float32),
        masses=masses,
        vmax=vmax,
        rvir=rvir,
        vvir=vvir,
        snap_num=0,
    )
    return halos, ci


_EXTRA_LOWER = {n.lower() for n in EXTRA_FIELDS}
# A galaxy's light by component, read when HD asks.
_PART_PREFIXES = tuple(f"{part}_mag_obs_" for part in ("disk", "bulge", "ics"))

# Raw HDF5 field names we read (used for presence detection + bulk read).
_RAW_FIELDS = (
    "StellarMass",
    "Mvir",
    "Rvir",
    "SfrDisk",
    "SfrBulge",
    "StarFormationRate",
    "ColdGas",
    "BulgeMass",
    "Type",
    "BlackHoleMass",
    "IntraClusterStars",
    "FFBRegime",
    "Regime",
    "CentralMvir",
    "H2gas",
    "CGMgas",
    "HotGas",
    "GalaxyIndex",
    "CentralGalaxyIndex",
    "TimeOfInfall",
    "Len",
    "Vmax",
    "Concentration",
    "DiskRadius",
    "BulgeRadius",
    "MergerBulgeMass",
    "MergerBulgeRadius",
    "InstabilityBulgeMass",
    "InstabilityBulgeRadius",
    "H1gas",
    "EjectedMass",
    "OutflowRate",
    "MassLoading",
    "Cooling",
    "Heating",
    "SfrBulgeZ",
    "SfrDiskZ",
    "MetalsColdGas",
    "MetalsStellarMass",
    "MetalsBulgeMass",
    "MetalsHotGas",
    "MetalsEjectedMass",
    "MetalsIntraClusterStars",
    "MetalsCGMgas",
    "SnapNum",
    "redshift_cosmological",
    "redshift_observed",
)
