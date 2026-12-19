from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path

import functools
import threading
from contextlib import contextmanager

import h5py
import numpy as np

from visage.io.sage_files import (
    galaxy_files,
    is_dataset,
    open_snapshot,
    snapshot_group,
)


# eq/repr off: comparing or printing a lean snapshot must not read every
# column of it from disk.
@dataclass(eq=False, repr=False)
class GalaxySnapshot:
    positions: np.ndarray  # (N, 3) float32, Mpc/h
    stellar_mass: np.ndarray  # (N,)   float32, Msun
    mvir: np.ndarray  # (N,)   float32, 10^10 Msun/h (raw)
    rvir: np.ndarray  # (N,)   float32, Mpc/h (subhalo virial radius)
    sfr: np.ndarray  # (N,)   float32, Msun/yr
    ssfr: np.ndarray  # (N,)   float32, yr^-1
    cold_gas: np.ndarray  # (N,)   float32, Msun
    bulge_mass: np.ndarray  # (N,)   float32, Msun
    gal_type: np.ndarray  # (N,)   int32, 0=central 1+=satellite
    bh_mass: np.ndarray  # (N,)   float32, Msun
    ics_mass: np.ndarray  # (N,)   float32, Msun (intra-cluster stars)
    ffb_regime: np.ndarray  # (N,)   int32, FFB regime flag
    cgm_regime: np.ndarray  # (N,)   int32, 0=cold 1=hot (Regime field)
    central_mvir: np.ndarray  # (N,)   float32, Msun (host FOF Mvir)
    h2_mass: np.ndarray  # (N,)   float32, Msun
    cgm_gas: np.ndarray  # (N,)   float32, Msun
    hot_gas: np.ndarray  # (N,)   float32, Msun
    galaxy_id: np.ndarray  # (N,)   int64
    central_id: np.ndarray  # (N,)   int64
    time_of_infall: np.ndarray  # (N,)   int32
    mean_age: np.ndarray  # (N,)   float32, Gyr
    # ── Halo structural (per-galaxy from merger trees) ────────────────
    len_particles: np.ndarray  # (N,)   int32,   DM particle count
    vmax: np.ndarray  # (N,)   float32, km/s
    concentration: np.ndarray  # (N,)   float32, NFW concentration
    spin: np.ndarray  # (N,)   float32, dimensionless
    # ── Galaxy structural ─────────────────────────────────────────────
    disk_radius: np.ndarray  # (N,) float32, Mpc/h
    bulge_radius: np.ndarray  # (N,) float32, Mpc/h
    merger_bulge_mass: np.ndarray  # (N,) float32, Msun
    merger_bulge_radius: np.ndarray  # (N,) float32, Mpc/h
    instability_bulge_mass: np.ndarray  # (N,) float32, Msun
    instability_bulge_radius: np.ndarray  # (N,) float32, Mpc/h
    # ── Gas / outflows ────────────────────────────────────────────────
    h1_gas: np.ndarray  # (N,) float32, Msun  (HI gas)
    ejected_mass: np.ndarray  # (N,) float32, Msun
    outflow_rate: np.ndarray  # (N,) float32, Msun/yr
    mass_loading: np.ndarray  # (N,) float32, dimensionless
    cooling: np.ndarray  # (N,) float32, internal SAGE units
    heating: np.ndarray  # (N,) float32, internal SAGE units
    # ── SFR components ───────────────────────────────────────────────
    sfr_bulge: np.ndarray  # (N,) float32, Msun/yr (bulge SFR)
    sfr_disk: np.ndarray  # (N,) float32, Msun/yr (disk SFR)
    sfr_bulge_z: (
        np.ndarray
    )  # (N,) float32, dimensionless (bulge SFR metallicity)
    sfr_disk_z: (
        np.ndarray
    )  # (N,) float32, dimensionless (disk SFR metallicity)
    # ── Metals ───────────────────────────────────────────────────────
    metals_cold_gas: np.ndarray  # (N,) float32, Msun
    metals_stellar_mass: np.ndarray  # (N,) float32, Msun
    metals_bulge_mass: np.ndarray  # (N,) float32, Msun
    metals_hot_gas: np.ndarray  # (N,) float32, Msun
    metals_ejected_mass: np.ndarray  # (N,) float32, Msun
    metals_ics: np.ndarray  # (N,) float32, Msun
    metals_cgm_gas: np.ndarray  # (N,) float32, Msun
    # ─────────────────────────────────────────────────────────────────
    sage_indices: np.ndarray  # (N,) int64 — row indices in raw HDF5 snap group
    snap_num: int
    # ── SAGE26's light (MentariSEDOn), as the cone or box has it ────────
    # key -> (N,) float32 AB magnitude, e.g. "mag_rest_sdss_g",
    # "mag_obs_sdss_r". Empty without SAGE26's SED.
    sed_mags: dict = field(default_factory=dict)
    # A box's other SED columns from SAGE26's SED files (TauV_ISM,
    # TauV_BC, EtaISM, LIR); a cone has them among its extra fields.
    sage_sed: dict = field(default_factory=dict)
    # ── Auto-discovered properties ──────────────────────────────────────
    # Every other per-galaxy dataset found in the snapshot group, keyed by
    # its HDF5 name.  This is what keeps the UI honest when SAGE grows a
    # new output field: it shows up as a filter and a Colour-by mode with
    # no code change here.  Values are raw (no unit conversion is possible
    # without knowing what the field means).
    extra: dict = field(default_factory=dict)
    # Each extra field's units where the file gives them (its `Units`
    # attribute), so a field one model writes differently is read right.
    extra_units: dict = field(default_factory=dict)
    # False when the model writes one total star formation rate
    # (StarFormationRate) rather than disc and bulge rates: then `sfr` is
    # that total and `sfr_disk`/`sfr_bulge` are not the model's.
    sfr_split: bool = True
    # ── Rendering ───────────────────────────────────────────────────────
    # How many galaxy glows overlap at each galaxy (utils.sizing.
    # glow_crowding), filled in by the loader's background thread.
    crowding: np.ndarray | None = None
    # ── Star-formation history, summarised ─────────────────────────────
    # Stellar mass formed (raw, 10^10 Msun/h) in each lookback-time bin of
    # SFH_AGE_EDGES, for the disk ([:, 0]) and the bulge ([:, 1]): shape
    # (N, 2, len(SFH_AGE_EDGES) - 1).  None without SFHMassDisk/Bulge
    # (SAGE's SaveFullSFH off), and None by default with them too: HD reads
    # the few rows it needs on demand (sfh_bins_for) rather than every
    # snapshot load binning every galaxy.
    sfh_bins: np.ndarray | None = None
    # Where the snapshot came from, and whether it has SFH arrays.
    source_path: str = ""
    has_sfh: bool = False
    # ── Lightcones: each galaxy is from its own snapshot ────────────────
    # (N,) source snapshot and cosmological redshift per galaxy; None in a
    # box, where every galaxy is at `snap_num`.
    snap_nums: np.ndarray | None = None
    redshifts: np.ndarray | None = None
    # The cone's PhotometryHeader (how its synthetic photometry was made;
    # empty without photometry).
    photometry: dict = field(default_factory=dict)
    # The snapshot's redshift, Omega_m and periodic box size (Mpc/h; None
    # for a lightcone): what close pairs need to turn separations along the
    # line of sight into velocities (visage.utils.environment).
    redshift: float = 0.0
    omega_m: float = 0.3
    box_size: float | None = None

    # ── Lean snapshots (load_galaxy_snapshot) ───────────────────────────
    @classmethod
    def lean(cls, source, extra_names, **held) -> GalaxySnapshot:
        """A snapshot holding only `held`; every column in LAZY_COLUMNS and
        every `extra` field is read from `source` when first used."""
        lazy = dict.fromkeys(LAZY_COLUMNS)
        snap = cls(**lazy, **held)
        for name in LAZY_COLUMNS:
            del snap.__dict__[name]
        snap.__dict__["_source"] = source
        snap.extra = LazyExtra(extra_names, source, snap)
        return snap

    def __getattr__(self, name):
        # Only reached for attributes not held: a lean snapshot's columns.
        source = self.__dict__.get("_source")
        if source is None or name not in LAZY_COLUMNS:
            raise AttributeError(name)
        value = source.column(self, name)
        self.__dict__[name] = value
        if source.on_load is not None:
            source.on_load(int(value.nbytes))
        return value

    def __repr__(self) -> str:
        return f"GalaxySnapshot(snap {self.snap_num}, {self.count:,} galaxies)"

    @property
    def is_lean(self) -> bool:
        return "_source" in self.__dict__

    def set_on_load(self, fn) -> None:
        """Call `fn(nbytes)` whenever a column is read into this snapshot."""
        source = self.__dict__.get("_source")
        if source is not None:
            source.on_load = fn

    def loaded_columns(self) -> list[str]:
        """Columns read since loading, which drop_columns() would free."""
        out = [n for n in LAZY_COLUMNS if n in self.__dict__]
        if isinstance(self.extra, LazyExtra):
            out += [f"extra[{k}]" for k in self.extra._loaded]
        return out

    def drop_columns(self) -> int:
        """Free every column read since loading; returns the bytes freed.
        They are read again if used again."""
        if not self.is_lean:
            return 0
        freed = 0
        for name in LAZY_COLUMNS:
            value = self.__dict__.pop(name, None)
            if isinstance(value, np.ndarray):
                freed += int(value.nbytes)
        if isinstance(self.extra, LazyExtra):
            freed += self.extra.drop()
        return freed

    @contextmanager
    def transient(self):
        """Read columns for a moment: within the block this thread reads
        through one open file set, and any column read in it that wasn't
        held before is dropped again at the end (and its bytes given back to
        the budget).  For summaries such as histograms that need a column
        once and must not keep it."""
        source = self.__dict__.get("_source")
        if source is None:
            yield self
            return
        before = set(self.loaded_columns())
        key = id(source)
        nested = key in _open_groups()
        try:
            if nested:
                yield self
            else:
                _open_groups()[key] = snapshot_group(
                    source.path, source.snap_num
                )
                try:
                    yield self
                finally:
                    _open_groups().pop(key, None)
        finally:
            if not nested:
                freed = 0
                for name in set(self.loaded_columns()) - before:
                    if name.startswith("extra["):
                        value = self.extra._loaded.pop(name[6:-1], None)
                    else:
                        value = self.__dict__.pop(name, None)
                    if isinstance(value, np.ndarray):
                        freed += int(value.nbytes)
                if freed and source.on_load is not None:
                    source.on_load(-freed)

    def subset(self, mask: np.ndarray) -> GalaxySnapshot:
        """The galaxies where `mask` is true, as their own snapshot.  For a
        lean snapshot the subset stays lean: a column it uses is read once
        into this (parent) snapshot and sliced, so nothing is read twice and
        unused columns are never read."""
        n = self.count
        source = self.__dict__.get("_source")
        held = {}
        for fld in dataclass_fields(self):
            if fld.name not in self.__dict__ or fld.name == "extra":
                continue
            v = self.__dict__[fld.name]
            if isinstance(v, np.ndarray) and len(v) == n:
                v = v[mask]
            elif isinstance(v, dict):
                shared: dict = {}
                v = {
                    k: (
                        a.subset(mask, shared)
                        if hasattr(a, "subset") and len(a) == n
                        else (
                            a[mask]
                            if isinstance(a, np.ndarray) and len(a) == n
                            else a
                        )
                    )
                    for k, a in v.items()
                }
            held[fld.name] = v
        if source is None:
            extra = {
                k: (
                    a[mask] if isinstance(a, np.ndarray) and len(a) == n else a
                )
                for k, a in self.extra.items()
            }
            return GalaxySnapshot(**held, extra=extra)
        lazy_held = {k: held.pop(k) for k in list(held) if k in LAZY_COLUMNS}
        part = GalaxySnapshot.lean(
            _ParentSource(self, mask), tuple(self.extra), **held
        )
        part.__dict__.update(lazy_held)
        for k, v in self.extra._loaded.items():
            part.extra._loaded[k] = v[mask]
        return part

    def row(self, i: int) -> GalaxySnapshot:
        """Galaxy `i` alone, as a one-row snapshot: what it holds is copied,
        and its other columns are read from disk for that row only (never
        counted against the memory budget).  For a snapshot that holds
        everything, `self` itself."""
        source = self.__dict__.get("_source")
        if source is None:
            return self
        names = self.extra._names if isinstance(self.extra, LazyExtra) else ()
        held = {
            k: v[i : i + 1]
            for k, v in self.__dict__.items()
            if isinstance(v, np.ndarray) and len(v) == self.count
        }
        held.update(
            {
                k: v
                for k, v in self.__dict__.items()
                if k in _HELD_FIELDS and k not in held
            }
        )
        lazy_held = {k: held.pop(k) for k in list(held) if k in LAZY_COLUMNS}
        one = GalaxySnapshot.lean(_RowSource(source), names, **held)
        one.__dict__.update(lazy_held)
        if isinstance(self.extra, LazyExtra):
            for k, v in self.extra._loaded.items():
                one.extra._loaded[k] = v[i : i + 1]
        return one

    def value(self, name: str, i: int):
        """One galaxy's value of column `name` (an attribute, or an extra
        field), without holding the whole column."""
        one = self.row(i)
        if one is self:
            col = getattr(self, name, None)
            return self.extra[name][i] if col is None else col[i]
        if name in LAZY_COLUMNS or name in one.__dict__:
            return getattr(one, name)[0]
        return one.extra[name][0]

    def sed_dust(self) -> tuple[str | None, float]:
        """The dust in this catalogue's synthetic photometry: ("charlot_fall",
        0) for each galaxy's own (TauV_ISM, CosInclination), ("calzetti",
        tau_V) for one screen for all, ("none", 0), or (None, 0) without
        photometry."""
        desc = str(self.photometry.get("Dust", "")) if self.photometry else ""
        if not self.photometry:
            return None, 0.0
        low = desc.lower()
        if low.startswith("charlot"):
            # SAGE26's Mentari dust (TauV_ISM at its own random
            # inclination, not face-on), or an older cone's own.
            return ("mentari" if "mentari" in low else "charlot_fall"), 0.0
        if low.startswith("calzetti"):
            import re

            m = re.search(r"tau_v\s*=\s*([0-9.eE+-]+)", desc, re.I)
            return "calzetti", float(m.group(1)) if m else 0.0
        if low == "none":
            return "none", 0.0
        return None, 0.0

    @property
    def is_cone(self) -> bool:
        return self.snap_nums is not None

    def snap_of(self, i: int) -> int:
        """The snapshot galaxy `i` is from."""
        if self.snap_nums is not None:
            return int(self.snap_nums[i])
        return int(self.snap_num)

    @property
    def count(self) -> int:
        return len(self.positions)

    @classmethod
    def empty(cls, snap_num: int) -> GalaxySnapshot:
        z = np.empty(0, dtype=np.float32)
        zi = np.empty(0, dtype=np.int32)
        zi64 = np.empty(0, dtype=np.int64)
        return cls(
            positions=np.empty((0, 3), dtype=np.float32),
            stellar_mass=z,
            mvir=z,
            rvir=z,
            sfr=z,
            ssfr=z,
            cold_gas=z,
            bulge_mass=z,
            gal_type=zi,
            bh_mass=z,
            ics_mass=z,
            central_mvir=z,
            ffb_regime=zi,
            cgm_regime=zi,
            h2_mass=z,
            cgm_gas=z,
            hot_gas=z,
            galaxy_id=zi64,
            central_id=zi64,
            time_of_infall=zi,
            mean_age=z,
            len_particles=zi,
            vmax=z,
            concentration=z,
            spin=z,
            disk_radius=z,
            bulge_radius=z,
            merger_bulge_mass=z,
            merger_bulge_radius=z,
            instability_bulge_mass=z,
            instability_bulge_radius=z,
            h1_gas=z,
            ejected_mass=z,
            outflow_rate=z,
            mass_loading=z,
            cooling=z,
            heating=z,
            sfr_bulge=z,
            sfr_disk=z,
            sfr_bulge_z=z,
            sfr_disk_z=z,
            metals_cold_gas=z,
            metals_stellar_mass=z,
            metals_bulge_mass=z,
            metals_hot_gas=z,
            metals_ejected_mass=z,
            metals_ics=z,
            metals_cgm_gas=z,
            sage_indices=np.empty(0, dtype=np.int64),
            snap_num=snap_num,
        )


# Every dataset this reader handles by name.  Anything else found in a
# snapshot group is picked up automatically into `GalaxySnapshot.extra`.
KNOWN_HDF5_FIELDS: frozenset[str] = frozenset(
    {
        # Core (required)
        "Posx",
        "Posy",
        "Posz",
        "StellarMass",
        "BulgeMass",
        "ColdGas",
        "Mvir",
        "SfrDisk",
        "SfrBulge",
        "Type",
        # A model's one total SFR, in place of SfrDisk and SfrBulge
        "StarFormationRate",
        # Optional, read explicitly above
        "BlackHoleMass",
        "IntraClusterStars",
        "FFBRegime",
        "Regime",
        "CentralMvir",
        "Rvir",
        "H2gas",
        "CGMgas",
        "HotGas",
        "GalaxyIndex",
        "CentralGalaxyIndex",
        "TimeOfInfall",
        "Len",
        "Vmax",
        "Concentration",
        "Spin",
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
        # Multi-column / derived inputs
        "SFHMassDisk",
        "SFHMassBulge",
    }
)


@functools.lru_cache(maxsize=32)
def massless_galaxies(hdf5_path) -> bool:
    """Whether the run's galaxies carry no masses (its header's
    Misc/massless_galaxies, set for MIMIC's HOD): then none is cut by mass."""
    try:
        with h5py.File(hdf5_path, "r") as f:
            misc = f.get("Header/Misc")
            return bool(
                misc is not None and misc.attrs.get("massless_galaxies")
            )
    except OSError:
        return False


# Datasets to leave out of discovery: bookkeeping, tree indices and internal
# SAGE state rather than physical properties worth filtering or colouring by.
# Matched case- and underscore-insensitively, so a spelling change in SAGE's
# output doesn't put them back in the UI.
IGNORED_HDF5_FIELDS: frozenset[str] = frozenset(
    {
        "DT",
        "MergeIntoID",
        "MergeIntoSnapNum",
        "SAGEHaloIndex",
        "SAGETreeIndex",
        "SimulationHaloIndex",
        "SnapNum",
        # MIMIC's IDs (its GalaxyIndex, CentralGalaxyIndex and halo ID).
        "UniqueGalaxyID",
        "UniqueCentralGalaxyID",
        "MostBoundID",
    }
)

_IGNORED_NORMALISED = frozenset(
    n.lower().replace("_", "") for n in IGNORED_HDF5_FIELDS
)


def is_ignored_field(name: str) -> bool:
    """True for bookkeeping datasets that should never reach the UI."""
    return name.lower().replace("_", "") in _IGNORED_NORMALISED


def find_sfh_datasets(grp) -> tuple[str | None, str | None]:
    """(disk, bulge) star-formation-history dataset names in `grp`.

    Matched by shape rather than an exact spelling — the SFH arrays are the
    two-dimensional "SFH…Disk"/"SFH…Bulge" pair — so a rename or a change of
    case in SAGE's output doesn't silently switch stellar age off.
    """
    disk = bulge = None
    for name, ds in grp.items():
        if not is_dataset(ds) or ds.ndim != 2:
            continue
        low = name.lower()
        if not low.startswith("sfh"):
            continue
        if "disk" in low and disk is None:
            disk = name
        elif "bulge" in low and bulge is None:
            bulge = name
    return disk, bulge


def discover_extra_fields(grp, n_rows: int | None = None) -> list[str]:
    """Names of per-galaxy datasets in `grp` this reader has no field for.

    One row per galaxy, numeric, not already handled.  Used both to read
    the values and (by Model) to list what a model actually offers.
    """
    out: list[str] = []
    for name, ds in grp.items():
        if name in KNOWN_HDF5_FIELDS or is_ignored_field(name):
            continue
        if not is_dataset(ds):
            continue
        if ds.ndim != 1 or ds.dtype.kind not in "fiu":
            continue
        if n_rows is not None and ds.shape[0] != n_rows:
            continue
        out.append(name)
    return sorted(out)


VERBOSE = True


# ── Lean snapshots: columns read when first used ──────────────────────
# A held snapshot keeps only what drawing, selection and groups need; every
# other column is read from the file the first time something uses it, then
# held under the memory budget (visage.utils.budget) until dropped.  The
# values are exactly what reading everything at once gave.

# Columns every held snapshot keeps (besides glow crowding, added by the
# loader).
VIEW_COLUMNS = (
    "positions",
    "stellar_mass",
    "mvir",
    "rvir",
    "gal_type",
    "sage_indices",
    "galaxy_id",
    "central_id",
)

_MASS = "mass"  # 10^10 Msun/h -> Msun
_F32 = "f32"
_I32 = "i32"

# attribute -> (HDF5 dataset, conversion)
_SIMPLE_COLUMNS: dict[str, tuple[str, str]] = {
    "cold_gas": ("ColdGas", _MASS),
    "bulge_mass": ("BulgeMass", _MASS),
    "bh_mass": ("BlackHoleMass", _MASS),
    "ics_mass": ("IntraClusterStars", _MASS),
    "ffb_regime": ("FFBRegime", _I32),
    "cgm_regime": ("Regime", _I32),
    "central_mvir": ("CentralMvir", _MASS),
    "h2_mass": ("H2gas", _MASS),
    "cgm_gas": ("CGMgas", _MASS),
    "hot_gas": ("HotGas", _MASS),
    "time_of_infall": ("TimeOfInfall", _I32),
    "len_particles": ("Len", _I32),
    "vmax": ("Vmax", _F32),
    "concentration": ("Concentration", _F32),
    "spin": ("Spin", _F32),
    "disk_radius": ("DiskRadius", _F32),
    "bulge_radius": ("BulgeRadius", _F32),
    "merger_bulge_mass": ("MergerBulgeMass", _MASS),
    "merger_bulge_radius": ("MergerBulgeRadius", _F32),
    "instability_bulge_mass": ("InstabilityBulgeMass", _MASS),
    "instability_bulge_radius": ("InstabilityBulgeRadius", _F32),
    "h1_gas": ("H1gas", _MASS),
    "ejected_mass": ("EjectedMass", _MASS),
    "outflow_rate": ("OutflowRate", _F32),
    "mass_loading": ("MassLoading", _F32),
    "cooling": ("Cooling", _F32),
    "heating": ("Heating", _F32),
    "sfr_bulge_z": ("SfrBulgeZ", _F32),
    "sfr_disk_z": ("SfrDiskZ", _F32),
    "metals_cold_gas": ("MetalsColdGas", _MASS),
    "metals_stellar_mass": ("MetalsStellarMass", _MASS),
    "metals_bulge_mass": ("MetalsBulgeMass", _MASS),
    "metals_hot_gas": ("MetalsHotGas", _MASS),
    "metals_ejected_mass": ("MetalsEjectedMass", _MASS),
    "metals_ics": ("MetalsIntraClusterStars", _MASS),
    "metals_cgm_gas": ("MetalsCGMgas", _MASS),
}
# Read with their own rules (_ColumnSource.column).
_SPECIAL_COLUMNS = ("sfr", "ssfr", "sfr_disk", "sfr_bulge", "mean_age")
LAZY_COLUMNS = frozenset(_SIMPLE_COLUMNS) | frozenset(_SPECIAL_COLUMNS)

# Most bytes one block of a row read holds at once.
_BLOCK_BYTES = 64 * 1024**2
# Up to this many rows of a rank file are read row by row, not in blocks.
_SPARSE_ROWS = 64


def _parts(ds) -> list[tuple[int, object]]:
    """(first global row, dataset) for each rank file's part of a column."""
    from visage.io.sage_files import MergedDataset

    if isinstance(ds, MergedDataset):
        return [
            (int(o), p)
            for o, p in zip(ds._offsets[:-1], ds._parts, strict=True)
        ]
    return [(0, ds)]


def read_rows(ds, rows: np.ndarray) -> np.ndarray:
    """``ds[rows]`` for a (possibly rank-merged) column, read in contiguous
    blocks of at most _BLOCK_BYTES, so the whole column is never in memory
    at once.  `rows` may be in any order."""
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty((len(rows), *ds.shape[1:]), dtype=ds.dtype)
    if len(rows) == 0:
        return out
    order = np.argsort(rows, kind="stable")
    srt = rows[order]
    from visage.io import rank_reads
    from visage.io.sage_files import MergedDataset

    # Read in parallel by the reader workers (a rank file, or a block of
    # rows, per job): the same values, placed as below.
    parts = ds._parts if isinstance(ds, MergedDataset) else [ds]
    if all(isinstance(p, h5py.Dataset) for p in parts):
        got = rank_reads.rows(parts, srt)
        if got is not None:
            out[order] = got
            return out
    row_bytes = max(1, int(np.prod(ds.shape[1:], dtype=np.int64)))
    row_bytes *= ds.dtype.itemsize
    block = max(1, _BLOCK_BYTES // row_bytes)
    for start, part in _parts(ds):
        n = part.shape[0]
        lo = np.searchsorted(srt, start)
        hi = np.searchsorted(srt, start + n)
        if 0 < hi - lo <= _SPARSE_ROWS:
            # A few rows (a galaxy card, a selection): read just those.
            uniq, inverse = np.unique(srt[lo:hi] - start, return_inverse=True)
            out[order[lo:hi]] = part[uniq][inverse]
            continue
        last = int(srt[hi - 1]) - start + 1 if hi > lo else 0
        while lo < hi:
            # From the first row wanted to the last (or a block's worth):
            # nothing outside them is read.
            b0 = int(srt[lo]) - start
            b1 = min(b0 + block, n, last)
            stop = np.searchsorted(srt, start + b1, side="left", sorter=None)
            stop = min(stop, hi)
            chunk = part[b0:b1]
            out[order[lo:stop]] = chunk[srt[lo:stop] - start - b0]
            lo = stop
    return out


def _read_columns(grp, names, rows=None) -> dict:
    """Columns of a snapshot group, whole or at `rows`, read in parallel
    (rank files, or blocks of a single file's columns: rank_reads.read),
    else one at a time."""
    if hasattr(grp, "read"):
        return grp.read(names, rows)
    from visage.io import rank_reads

    columns = {n: rank_reads.pieces([grp[n]]) for n in names}
    if rows is None:
        got = rank_reads.read(columns)
        return (
            got if got is not None else {n: np.asarray(grp[n]) for n in names}
        )
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    got = rank_reads.read(columns, rows[order])
    if got is None:
        return {n: read_rows(grp[n], rows) for n in names}
    out = {}
    for n, v in got.items():
        back = np.empty_like(v)
        back[order] = v
        out[n] = back
    return out


class _ColumnSource:
    """Where a lean snapshot's other columns come from, and how each is
    converted."""

    def __init__(
        self,
        path,
        snap_num,
        hubble_h,
        scale_factors,
        omega_m,
        omega_l,
        sfr_split,
        sfh_names,
    ) -> None:
        self.path = str(path)
        self.snap_num = int(snap_num)
        self.hubble_h = float(hubble_h)
        self.scale_factors = scale_factors
        self.omega_m = float(omega_m)
        self.omega_l = float(omega_l)
        self.sfr_split = bool(sfr_split)
        self.sfh_names = sfh_names  # (disk, bulge) or None
        # Called with the bytes of each column read, by whoever holds the
        # snapshot (the loader's cache); not pickled.
        self.on_load = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["on_load"] = None
        state.pop("_grp", None)
        state.pop("_row", None)
        state.pop("_extra", None)
        return state

    def _open(self):
        """The snapshot's group: one this thread already has open (a row
        read, or a transient() block), else opened for this read."""
        from contextlib import nullcontext

        from visage.io import galaxy_cache

        grp = self.__dict__.get("_grp") or _open_groups().get(id(self))
        if grp is None:
            grp = snapshot_group(self.path, self.snap_num)
        cached = galaxy_cache.cached_file(self.path, self.snap_num)
        return nullcontext(grp if cached is None else _Cached(cached, grp))

    def _raw(self, grp, name, rows, dtype):
        if name in grp:
            return read_rows(grp[name], rows)
        return np.zeros(len(rows), dtype=dtype)

    def read(self, names, rows) -> dict:
        """Raw values of HDF5 datasets `names` at `rows`."""
        with open_snapshot(self.path, self.snap_num) as grp:
            return {n: read_rows(grp[n], rows) for n in names if n in grp}

    def column(self, snap, name: str) -> np.ndarray:
        rows = snap.sage_indices
        f = 1.0e10 / self.hubble_h
        with self._open() as grp:
            if name in _SIMPLE_COLUMNS:
                ds, kind = _SIMPLE_COLUMNS[name]
                if kind == _I32:
                    return self._raw(grp, ds, rows, np.int32).astype(np.int32)
                raw = self._raw(grp, ds, rows, np.float32).astype(np.float32)
                return raw * f if kind == _MASS else raw
            if name == "sfr_disk":
                return self._raw(grp, "SfrDisk", rows, np.float32).astype(
                    np.float32
                )
            if name == "sfr_bulge":
                return self._raw(grp, "SfrBulge", rows, np.float32).astype(
                    np.float32
                )
            if name == "sfr":
                if self.sfr_split:
                    total = self._raw(
                        grp, "SfrDisk", rows, np.float32
                    ) + self._raw(grp, "SfrBulge", rows, np.float32)
                else:
                    total = read_rows(grp["StarFormationRate"], rows)
                return total.astype(np.float32)
            if name == "mean_age":
                if self.sfh_names is None:
                    return np.zeros(len(rows), dtype=np.float32)
                disk, bulge = self.sfh_names
                return _compute_mean_ages(
                    sfh_disk=read_rows(grp[disk], rows),
                    sfh_bulge=read_rows(grp[bulge], rows),
                    indices=np.arange(len(rows)),
                    snap_num=self.snap_num,
                    scale_factors=self.scale_factors,
                    hubble_h=self.hubble_h,
                    omega_m=self.omega_m,
                    omega_l=self.omega_l,
                )
        if name == "ssfr":
            sm = snap.stellar_mass
            return snap.sfr / np.where(sm > 0, sm, np.inf)
        raise KeyError(name)

    def extra(self, name: str, rows) -> np.ndarray:
        with self._open() as grp:
            return read_rows(grp[name], rows)


class _Cached:
    """A snapshot group whose columns come from its cache file when that
    holds them (a few large reads), else from the run's files: the same
    values."""

    def __init__(self, cached, grp) -> None:
        self._cached = cached
        self._grp = grp

    def __getitem__(self, name):
        if name in self._cached:
            return self._cached[name]
        return self._grp[name]

    def __contains__(self, name) -> bool:
        return name in self._grp

    def __iter__(self):
        return iter(self._grp)

    def __getattr__(self, name):
        return getattr(self._grp, name)


# Snapshot groups held open by the current thread (GalaxySnapshot.transient),
# by id of their _ColumnSource.
_OPEN = threading.local()


def _open_groups() -> dict:
    groups = getattr(_OPEN, "groups", None)
    if groups is None:
        groups = _OPEN.groups = {}
    return groups


class LazyExtra(MutableMapping):
    """`GalaxySnapshot.extra` for a lean snapshot: every auto-discovered
    field is listed, and each is read when first used."""

    def __init__(self, names, source: _ColumnSource, snap) -> None:
        self._names = tuple(names)
        self._source = source
        self._snap = snap
        self._loaded: dict[str, np.ndarray] = {}

    def __getitem__(self, name):
        hit = self._loaded.get(name)
        if hit is not None:
            return hit
        if name not in self._names:
            raise KeyError(name)
        value = self._source.extra(name, self._snap.sage_indices)
        self._loaded[name] = value
        if self._source.on_load is not None:
            self._source.on_load(int(value.nbytes))
        return value

    def __setitem__(self, name, value) -> None:
        if name not in self._names:
            self._names = (*self._names, name)
        self._loaded[name] = value

    def __delitem__(self, name) -> None:
        if name not in self._names:
            raise KeyError(name)
        self._names = tuple(n for n in self._names if n != name)
        self._loaded.pop(name, None)

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def __contains__(self, name) -> bool:
        return name in self._names

    @property
    def nbytes(self) -> int:
        return sum(int(v.nbytes) for v in self._loaded.values())

    def drop(self) -> int:
        freed = self.nbytes
        self._loaded.clear()
        return freed


class _RowSource(_ColumnSource):
    """A source for a one-row copy of a snapshot (GalaxySnapshot.value):
    its reads are never counted against the memory budget."""

    def __init__(self, source: _ColumnSource) -> None:
        self.__dict__.update(source.__getstate__())
        self._row: dict | None = None
        self._extra: dict | None = None

    def column(self, snap, name: str) -> np.ndarray:
        # A card shows most columns: read them all for the row in one pass
        # through the files rather than one pass per column.
        if self._row is None:
            self._row = {}
            with self._open() as grp:
                self._grp = grp
                try:
                    for n in LAZY_COLUMNS:
                        if n != "ssfr":
                            self._row[n] = super().column(snap, n)
                finally:
                    self._grp = None
        if name == "ssfr":
            return super().column(snap, name)
        return self._row[name]

    def extra(self, name: str, rows) -> np.ndarray:
        if self._extra is None:
            with self._open() as grp:
                self._extra = {
                    n: read_rows(grp[n], rows)
                    for n in discover_extra_fields(grp)
                }
        return self._extra[name]


class _ParentSource:
    """A subset's columns: read into the parent snapshot, then sliced."""

    def __init__(self, parent: GalaxySnapshot, mask: np.ndarray) -> None:
        self.parent = parent
        self.mask = mask
        # The parent counts what it reads; the slices are counted here.
        self.on_load = parent.__dict__["_source"].on_load
        p = parent.__dict__["_source"]
        self.path, self.snap_num = p.path, p.snap_num

    def __getstate__(self):
        state = dict(self.__dict__)
        state["on_load"] = None
        return state

    def column(self, snap, name: str) -> np.ndarray:
        return getattr(self.parent, name)[self.mask]

    def extra(self, name: str, rows) -> np.ndarray:
        return self.parent.extra[name][self.mask]


_HELD_FIELDS = frozenset(
    f.name
    for f in dataclass_fields(GalaxySnapshot)
    if f.name not in LAZY_COLUMNS and f.name != "extra"
)


def load_galaxy_snapshot(
    hdf5_path: str | Path,
    snap_num: int,
    min_stellar_mass: float = 1.0e8,
    max_galaxies: int | None = None,
    hubble_h: float | None = None,
    scale_factors: np.ndarray | None = None,
    omega_m: float | None = None,
    omega_l: float | None = None,
    min_particles: int | None = None,
    particle_mass: float | None = None,
) -> GalaxySnapshot:
    """Load one snapshot's galaxies from SAGE HDF5 output, lean: the view
    columns (VIEW_COLUMNS) now, every other column when first used.

    Parameters
    ----------
    hdf5_path:        path to SAGE HDF5 output (model_0.hdf5; an MPI run's
                      other rank files model_1.hdf5 … are read with it)
    snap_num:         snapshot index
    min_stellar_mass: minimum stellar mass in Msun (after h correction)
    min_particles:    with `particle_mass` (10^10 Msun/h), cut instead at
                      the stellar mass where this snapshot's haloes are
                      resolved with that many particles
                      (visage.utils.resolution)
    max_galaxies:     random downsample if more galaxies than this are found
    hubble_h:         Hubble parameter h (from par file)
    """
    # Prefer the cosmology + scale factors that are written into the HDF5
    # header.  Arguments are now overrides / fallbacks only.
    from visage.io.sage_header import read_sage_header

    hdr = read_sage_header(hdf5_path)
    if hubble_h is None:
        hubble_h = hdr.get("hubble_h", 0.73)
    if omega_m is None:
        omega_m = hdr.get("omega_m", 0.315)
    if omega_l is None:
        omega_l = hdr.get("omega_l", 0.685)
    if scale_factors is None:
        scale_factors = hdr.get("scale_factors", None)

    hdf5_path = Path(hdf5_path)
    group_key = f"Snap_{snap_num}"

    if VERBOSE:
        n_files = len(galaxy_files(hdf5_path))
        which = (
            hdf5_path.name
            if n_files == 1
            else f"{hdf5_path.name} + {n_files - 1} more MPI rank files"
        )
        print(f"  Galaxies: reading {which} / {group_key}...")
    f = 1.0e10 / hubble_h
    from visage.io import galaxy_cache

    with (
        open_snapshot(hdf5_path, snap_num) as grp,
        galaxy_cache.open_cached(hdf5_path, snap_num) as cached,
    ):
        if grp is None:
            if VERBOSE:
                print(
                    f"  Galaxies: group {group_key} not found — empty snapshot"
                )
            return GalaxySnapshot.empty(snap_num)

        # The columns the selection needs, whole: what decides which
        # galaxies are kept.
        try:
            for name in ("Mvir", "Type", "Posx", "Posy", "Posz"):
                grp[name]
        except KeyError as e:
            raise KeyError(
                f"Missing field {e} in {hdf5_path}:{group_key}"
            ) from e
        # Read together: one visit to each rank file for all of them.
        whole = ["Mvir", "Type"] + (
            ["StellarMass"] if "StellarMass" in grp else []
        )

        def columns(names, rows=None):
            # From the snapshot cache when it has them (a few large reads),
            # else from the run's files: the same values.
            if cached is not None and all(n in cached for n in names):
                return {
                    n: (
                        np.asarray(cached[n])
                        if rows is None
                        else np.asarray(cached[n])[rows]
                    )
                    for n in names
                }
            return _read_columns(grp, names, rows)

        cols = columns(whole)
        mvir_raw = cols["Mvir"]
        gal_type = cols["Type"].astype(np.int32)
        n_all = len(mvir_raw)
        # A model without galaxy physics (MIMIC's halos-only, HOD) writes
        # no masses or rates; Model.fields_available says which it has.
        stellar_mass = (
            cols["StellarMass"].astype(np.float32) * f
            if "StellarMass" in cols
            else np.zeros(n_all, dtype=np.float32)
        )
        del cols
        sfr_split = "SfrDisk" in grp or "StarFormationRate" not in grp
        sfh_disk_name, sfh_bulge_name = find_sfh_datasets(grp)
        has_sfh = sfh_disk_name is not None and sfh_bulge_name is not None
        extra_names = discover_extra_fields(grp, n_all)
        extra_units = {}
        for name in extra_names:
            unit = grp[name].attrs.get("Units")
            if unit is not None:
                extra_units[name] = (
                    unit.decode() if isinstance(unit, bytes) else str(unit)
                )

        if min_particles and particle_mass:
            from visage.utils.resolution import resolved_stellar_mass

            cut = resolved_stellar_mass(
                stellar_mass,
                mvir_raw / particle_mass,
                gal_type == 0,
                min_particles,
            )
            min_stellar_mass = cut if cut is not None else 0.0
            if VERBOSE:
                print(
                    f"  Galaxies: resolved (haloes >= {min_particles} "
                    f"particles) from M* = {min_stellar_mass:.2e} Msun"
                )
        if massless_galaxies(hdf5_path):
            # Galaxies with no masses at all (MIMIC's HOD): every row is one.
            mask = np.ones(n_all, bool)
        else:
            mask = (stellar_mass > min_stellar_mass) & (mvir_raw > 0)
        indices = np.where(mask)[0]

        # max_galaxies=None → load every galaxy (no downsample).
        if max_galaxies is not None and len(indices) > max_galaxies:
            rng = np.random.default_rng(42)
            indices = rng.choice(indices, max_galaxies, replace=False)

        if VERBOSE:
            print(f"  Galaxies: {len(indices):,} loaded")
        # The kept galaxies' other columns, read together.
        picked = columns(
            [
                n
                for n in (
                    "Posx",
                    "Posy",
                    "Posz",
                    "Rvir",
                    "GalaxyIndex",
                    "CentralGalaxyIndex",
                )
                if n in grp
            ],
            indices,
        )
        positions = np.column_stack(
            [picked[n] for n in ("Posx", "Posy", "Posz")]
        ).astype(np.float32)

        def _rows(name, dtype):
            if name in picked:
                return picked[name].astype(dtype)
            return np.zeros(len(indices), dtype=dtype)

        rvir = _rows("Rvir", np.float32)  # Mpc/h, no unit conversion
        galaxy_id = _rows("GalaxyIndex", np.int64)
        central_id = _rows("CentralGalaxyIndex", np.int64)

    snap_z = 0.0
    if scale_factors is not None and len(scale_factors):
        a_snap = float(scale_factors[min(snap_num, len(scale_factors) - 1)])
        snap_z = 1.0 / a_snap - 1.0 if a_snap > 0 else 0.0

    source = _ColumnSource(
        hdf5_path,
        snap_num,
        hubble_h,
        scale_factors,
        omega_m,
        omega_l,
        sfr_split,
        (sfh_disk_name, sfh_bulge_name) if has_sfh else None,
    )
    return GalaxySnapshot.lean(
        source,
        extra_names,
        redshift=snap_z,
        omega_m=float(omega_m),
        box_size=hdr.get("box_size"),
        positions=positions,
        stellar_mass=stellar_mass[indices],
        mvir=mvir_raw[indices].astype(np.float32),
        rvir=rvir,
        gal_type=gal_type[indices],
        galaxy_id=galaxy_id,
        central_id=central_id,
        extra_units=extra_units,
        sfr_split=sfr_split,
        sage_indices=indices.astype(np.int64),
        snap_num=snap_num,
        source_path=str(hdf5_path),
        has_sfh=has_sfh,
        **dict(
            zip(
                ("sed_mags", "sage_sed"),
                box_sed(hdf5_path, snap_num, indices),
                strict=True,
            )
        ),
    )


SAGE_SED_COLUMNS = ("TauV_ISM", "TauV_BC", "EtaISM", "LIR")


def box_sed(hdf5_path, snap_num: int, indices) -> tuple[dict, dict]:
    """SAGE26's SED (MentariSEDOn) of these rows: its magnitudes (Mag_<band>,
    absolute, rest frame, through the dust) as ``mag_rest_<band>`` in
    ViSAGE's band names, and its dust and infrared columns; ({}, {}) when
    the run has no SED files.  Each column is a SedColumn: only listed now,
    read when used (visage.io.sed_columns)."""
    from visage.io.sage_files import open_sed_snapshot
    from visage.io.sed_columns import SedColumn
    from visage.sed.filters import mentari_band

    mags: dict = {}
    other: dict = {}
    rows = np.asarray(indices)
    try:
        with open_sed_snapshot(hdf5_path, snap_num) as grp:
            if grp is None:
                return mags, other
            names = list(grp)
    except (OSError, KeyError):
        return {}, {}
    for name in names:
        col = SedColumn(hdf5_path, snap_num, name, rows)
        if name.startswith("Mag_"):
            mags[f"mag_rest_{mentari_band(name[4:])}"] = col
        elif name in SAGE_SED_COLUMNS:
            other[name] = col
    return mags, other


def box_sed_mags(hdf5_path, snap_num: int, indices) -> dict:
    """box_sed's magnitudes alone."""
    return box_sed(hdf5_path, snap_num, indices)[0]


def _age_lcdm(
    a: np.ndarray | float, h: float, om: float, ol: float
) -> np.ndarray:
    """Cosmic age (Gyr) at scale factor a, flat ΛCDM."""
    a = np.asarray(a, dtype=np.float64)
    H0_inv = 9.778 / max(h, 0.01)  # Gyr
    return (
        (2.0 / 3.0)
        / np.sqrt(ol)
        * np.arcsinh(np.sqrt(ol / om) * a**1.5)
        * H0_inv
    )


# Lookback-time bin edges (Gyr) for the summarised star-formation history.
SFH_AGE_EDGES = (0.0, 0.1, 0.5, 1.0, 3.0, 6.0, 10.0, 99.0)


def sfh_step_offset(sfh: np.ndarray, snap_nums) -> int:
    """How SAGE dated these (N, n_bins) histories: 1 if bin k holds the
    stars formed from snapshot k-1 to k (SAGE26 since its snapshot-lag
    fix), 0 if from k to k+1 (before it, and SAGE), told apart by whether
    any galaxy has stars in the bin of its own snapshot."""
    last = np.minimum(np.asarray(snap_nums), sfh.shape[1] - 1)
    return int(np.any(sfh[np.arange(len(sfh)), last] > 0))


def _sfh_age_bins(
    sfh_disk: np.ndarray | None,
    sfh_bulge: np.ndarray | None,
    indices: np.ndarray,
    snap_num: int,
    scale_factors: np.ndarray | None,
    hubble_h: float,
    omega_m: float,
    omega_l: float,
) -> np.ndarray | None:
    """Mass formed in each SFH_AGE_EDGES lookback bin, disk and bulge:
    (N, 2, n_bins), raw units; None without SFH arrays."""
    if (
        sfh_disk is None
        or sfh_bulge is None
        or scale_factors is None
        or len(scale_factors) == 0
        or sfh_disk.ndim != 2
    ):
        return None
    # Each bin is dated by the middle of its step (sfh_step_offset), and
    # the last step (ending now) is the current star formation, the first
    # bin.
    n = min(sfh_disk.shape[1], len(scale_factors))
    snap = min(snap_num, n - 1)
    age = _age_lcdm(scale_factors[:n], hubble_h, omega_m, omega_l)
    shift = sfh_step_offset(
        np.nan_to_num(np.asarray(sfh_disk[indices], np.float64))
        + np.nan_to_num(np.asarray(sfh_bulge[indices], np.float64)),
        np.full(len(indices), snap),
    )
    start = np.maximum(np.arange(n) - shift, 0)
    end = np.minimum(start + 1, snap)
    lookback = np.maximum(age[snap] - 0.5 * (age[start] + age[end]), 0.0)
    which = np.digitize(lookback, SFH_AGE_EDGES[1:-1])  # (n,)
    if snap - 1 + shift >= 0:
        which[snap - 1 + shift] = 0
    k = len(SFH_AGE_EDGES) - 1
    out = np.zeros((len(indices), 2, k), np.float32)
    for part, sfh in enumerate((sfh_disk, sfh_bulge)):
        rows = np.nan_to_num(np.asarray(sfh[indices][:, :n], np.float64))
        for b in range(k):
            sel = which == b
            if sel.any():
                out[:, part, b] = rows[:, sel].sum(axis=1)
    return out


def sfh_bins_for(
    path: str | Path,
    snap_num: int,
    raw_rows,
    scale_factors: np.ndarray,
    hubble_h: float,
    omega_m: float,
) -> np.ndarray | None:
    """SFH_AGE_EDGES bins (as _sfh_age_bins) for a few raw rows of a
    snapshot, read from the file on demand; None without SFH arrays."""
    rows = np.atleast_1d(np.asarray(raw_rows, np.int64))
    with open_snapshot(path, snap_num) as grp:
        if grp is None:
            return None
        disk, bulge = find_sfh_datasets(grp)
        if disk is None or bulge is None:
            return None
        order = np.argsort(rows)
        srt = rows[order]
        d = np.stack([np.asarray(grp[disk][int(r), :]) for r in srt])
        b = np.stack([np.asarray(grp[bulge][int(r), :]) for r in srt])
    out = _sfh_age_bins(
        d,
        b,
        np.arange(len(srt)),
        snap_num,
        np.asarray(scale_factors, float),
        hubble_h,
        omega_m,
        1.0 - omega_m,
    )
    res = np.empty_like(out)
    res[order] = out
    return res


def lightcone_sfh_bins(
    path: str | Path,
    raw_rows,
    snap_nums,
    scale_factors: np.ndarray,
    hubble_h: float,
    omega_m: float,
) -> np.ndarray | None:
    """SFH_AGE_EDGES bins for a few rows of a lightcone file, each dated
    from its own snapshot; None without SFH arrays."""
    from visage.io.lightcone_reader import _open_ro

    rows = np.atleast_1d(np.asarray(raw_rows, np.int64))
    snaps = np.atleast_1d(np.asarray(snap_nums, np.int64))
    with _open_ro(Path(path)) as f:
        disk, bulge = find_sfh_datasets(f)
        if disk is None or bulge is None:
            return None
        d = np.stack([np.asarray(f[disk][int(r), :]) for r in rows])
        b = np.stack([np.asarray(f[bulge][int(r), :]) for r in rows])
    a = np.asarray(scale_factors, float)
    out = None
    for k, sn in enumerate(snaps):
        one = _sfh_age_bins(
            d[k : k + 1],
            b[k : k + 1],
            np.arange(1),
            int(sn),
            a,
            hubble_h,
            omega_m,
            1.0 - omega_m,
        )
        if one is None:
            return None
        if out is None:
            out = np.zeros((len(rows),) + one.shape[1:], np.float32)
        out[k] = one[0]
    return out


def _compute_mean_ages(
    sfh_disk: np.ndarray | None,
    sfh_bulge: np.ndarray | None,
    indices: np.ndarray,
    snap_num: int,
    scale_factors: np.ndarray | None,
    hubble_h: float,
    omega_m: float,
    omega_l: float,
) -> np.ndarray:
    """Mass-weighted stellar age (Gyr) per galaxy from SFH arrays + cosmology.

    Returns zeros if SFH arrays or scale factors aren't available.
    """
    if (
        sfh_disk is None
        or sfh_bulge is None
        or scale_factors is None
        or len(scale_factors) == 0
    ):
        return np.zeros(len(indices), dtype=np.float32)

    # Per-galaxy SFH = disk + bulge.  Shape (N, n_bins)
    sfh = sfh_disk[indices].astype(np.float64) + sfh_bulge[indices].astype(
        np.float64
    )

    # SFH bin i ↔ snapshot i in SAGE's standard layout.  Use the snapshot's
    # scale factor as the formation time of that bin.
    n_bins = sfh.shape[1] if sfh.ndim == 2 else 0
    if n_bins == 0:
        return np.zeros(len(indices), dtype=np.float32)
    n = min(n_bins, len(scale_factors))
    a_bin = scale_factors[:n]
    age_bin = _age_lcdm(a_bin, hubble_h, omega_m, omega_l)
    age_now = _age_lcdm(
        scale_factors[min(snap_num, len(scale_factors) - 1)],
        hubble_h,
        omega_m,
        omega_l,
    )
    lookback = age_now - age_bin  # (n,)
    # Mass-weighted lookback ≈ mean stellar age
    sfh_clipped = sfh[:, :n]
    total = sfh_clipped.sum(axis=1)
    weighted = (sfh_clipped * lookback).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ages = np.where(total > 0, weighted / total, 0.0)
    return ages.astype(np.float32)
