from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import re
from threading import Lock

import h5py
import numpy as np
import os
from concurrent.futures import ThreadPoolExecutor

# Matches the C struct written by lhalo_binary tree code
HALO_DTYPE = np.dtype(
    [
        ("Descendant", np.int32),
        ("FirstProgenitor", np.int32),
        ("NextProgenitor", np.int32),
        ("FirstHaloInFOFgroup", np.int32),
        ("NextHaloInFOFgroup", np.int32),
        ("Len", np.int32),
        ("M_Mean200", np.float32),
        ("Mvir", np.float32),
        ("M_TopHat", np.float32),
        ("Pos", np.float32, (3,)),
        ("Vel", np.float32, (3,)),
        ("VelDisp", np.float32),
        ("Vmax", np.float32),
        ("Spin", np.float32, (3,)),
        ("MostBoundID", np.int64),
        ("SnapNum", np.int32),
        ("FileNr", np.int32),
        ("SubhaloIndex", np.int32),
        ("SubHalfMass", np.float32),
    ]
)


_RHOCRIT0 = 27.75  # critical density at z=0, units: 10^10 Msun/h per (Mpc/h)^3
_DELTA = 200.0  # virial overdensity

# Halo-mass columns of the lhalo_binary struct, in order of preference.
# The struct layout is fixed, but which of its mass columns actually carries
# the halo mass varies between tree sets: Mvir is the canonical choice and
# what SAGE itself reads, yet trees from some simulations / converters leave
# it at zero and store the mass in M_TopHat (tophat-overdensity mass) or
# M_Mean200 instead. Rather than render nothing in that case, fall back to
# the first column that is actually populated.
MASS_FIELDS = ("Mvir", "M_TopHat", "M_Mean200")

# Per-snapshot load chatter is silenced (e.g. during background preload) by
# flipping this off, so the startup browser URL isn't buried in the terminal.
VERBOSE = True


def _compute_rvir(mvir_tree: np.ndarray) -> np.ndarray:
    """Rvir in Mpc/h from Mvir in 10^10 Msun/h (z=0 approximation)."""
    return (mvir_tree / (4.0 / 3.0 * np.pi * _DELTA * _RHOCRIT0)) ** (
        1.0 / 3.0
    )


def _pick_mass_field(halos: np.ndarray) -> str:
    """Return the first column of MASS_FIELDS that carries a real halo mass.

    "Populated" means at least one finite, positive value — so a tree set that
    zeroes Mvir falls through to M_TopHat / M_Mean200. Preference order is
    strict, so files that do populate Mvir are read exactly as before.
    """
    for name in MASS_FIELDS:
        col = halos[name]
        if np.any(np.isfinite(col) & (col > 0.0)):
            return name
    return MASS_FIELDS[0]


def _compute_vvir(rvir: np.ndarray) -> np.ndarray:
    """Vvir in km/s from Rvir in Mpc/h (z=0, H0=100h km/s/(Mpc/h))."""
    # Vvir^2 = 50 * H0^2 * Rvir^2  with H0=100 km/s/(Mpc/h)
    return np.sqrt(50.0) * 100.0 * rvir


# A particle-count cut compares halo masses with N x the particle mass; the
# trees store masses as float32, so a halo of exactly N particles can sit a
# rounding error below that.
_PARTICLE_RTOL = 1.0e-6


def halo_keep(mass_raw, masses_msun, mass_cut_msun, min_mass_raw=None):
    """Which haloes pass the cut: with `min_mass_raw` (N particles' mass,
    10^10 Msun/h) those of at least N particles; otherwise those above
    `mass_cut_msun`."""
    if min_mass_raw is not None:
        return mass_raw >= np.float32(min_mass_raw * (1.0 - _PARTICLE_RTOL))
    return masses_msun > mass_cut_msun


@dataclass
class HaloSnapshot:
    positions: np.ndarray  # (N, 3) float32, Mpc/h
    masses: np.ndarray  # (N,)   float32, Msun
    vmax: np.ndarray  # (N,)   float32, km/s
    rvir: np.ndarray  # (N,)   float32, Mpc/h  (computed from Mvir)
    vvir: np.ndarray  # (N,)   float32, km/s   (computed from Rvir)
    snap_num: int

    @property
    def count(self) -> int:
        return len(self.positions)

    @classmethod
    def empty(cls, snap_num: int) -> HaloSnapshot:
        z = np.empty(0, dtype=np.float32)
        return cls(
            positions=np.empty((0, 3), dtype=np.float32),
            masses=z,
            vmax=z,
            rvir=z,
            vvir=z,
            snap_num=snap_num,
        )


# Suffixes to try for "TreeName.n": bare (lhalo_binary) then the HDF5 ones
# SAGE writes for lhalo_hdf5 / consistentrees_hdf5 trees.
TREE_SUFFIXES = ("", ".hdf5", ".h5")


def _looks_like_lhalo_binary(path: Path) -> bool:
    """Cheap header sniff: an lhalo_binary tree file starts with two int32
    counts followed by that many per-forest counts."""
    try:
        with open(path, "rb") as f:
            head = np.fromfile(f, dtype=np.int32, count=2)
            if len(head) < 2:
                return False
            nforests, nhalos = int(head[0]), int(head[1])
            if nforests <= 0 or nhalos <= 0:
                return False
            # The header must fit inside the file, and the halo records after
            # it must be a whole number of structs.
            header = 8 + 4 * nforests
            size = path.stat().st_size
            if size < header:
                return False
            return (size - header) == nhalos * HALO_DTYPE.itemsize
    except (OSError, ValueError, IndexError):
        return False


_NUMBERED_FILE = re.compile(r"^(?P<base>.+)\.(?P<idx>\d+)$")


def _discover_tree_sets(root: Path) -> list[list[Path]]:
    """Numbered lhalo_binary tree sets in `root` and its immediate subdirs.

    SAGE runs on consistent-trees ASCII usually keep a converted binary set
    alongside the ASCII file (ViSAGE reads the binary trees, not the ASCII
    ones), so this is what makes those runs show haloes.
    """
    sets: list[list[Path]] = []
    dirs = [root] + [d for d in sorted(root.iterdir()) if d.is_dir()]
    for d in dirs:
        groups: dict[str, list[tuple[int, Path]]] = {}
        for f in sorted(d.iterdir()):
            if not f.is_file():
                continue
            m = _NUMBERED_FILE.match(f.name)
            if not m:
                continue
            groups.setdefault(m.group("base"), []).append(
                (int(m.group("idx")), f)
            )
        for _base, items in groups.items():
            files = [f for _i, f in sorted(items)]
            if _looks_like_lhalo_binary(files[0]):
                sets.append(files)
    # Most files first, then most bytes — the fullest tree set wins.
    sets.sort(
        key=lambda fs: (len(fs), sum(f.stat().st_size for f in fs)),
        reverse=True,
    )
    return sets


def _resolve_tree_files(
    tree_dir: Path,
    tree_name: str,
    first_file: int,
    last_file: int,
    tree_type: str = "",
) -> list[Path]:
    """Existing tree files for the file-number range.

    The par file's TreeName usually has no extension, so "TreeName.n" may be
    a bare binary file or an HDF5 one written as "TreeName.n.hdf5".  Two
    other shapes are handled: a TreeName that is already a complete file
    name (consistent-trees ASCII names the file outright), and a run whose
    configured trees aren't readable but which keeps a converted
    lhalo_binary set nearby.
    """
    found = []
    for i in range(first_file, last_file + 1):
        for suffix in TREE_SUFFIXES:
            path = tree_dir / f"{tree_name}.{i}{suffix}"
            if path.exists():
                found.append(path)
                break
    if found:
        return found

    # TreeName given in full (e.g. "tree_0_0_0.dat" for consistent-trees
    # ASCII).  Only usable if it turns out to be a format we can read.
    exact = tree_dir / tree_name
    if exact.is_file() and (
        h5py.is_hdf5(exact) or _looks_like_lhalo_binary(exact)
    ):
        return [exact]

    # A single HDF5 file without its number ("trees.hdf5"), which SAGE
    # falls back to when the run has one tree file (Gadget4 trees).
    if first_file == last_file:
        for suffix in (".hdf5", ".h5"):
            single = tree_dir / f"{tree_name}{suffix}"
            if single.is_file() and h5py.is_hdf5(single):
                return [single]

    # Nothing configured is readable — look for a converted binary set.
    if tree_dir.is_dir():
        sets = _discover_tree_sets(tree_dir)
        if sets:
            best = sets[0]
            if VERBOSE:
                where = best[0].parent
                print(
                    f"  Haloes: no readable trees at "
                    f"{tree_dir / tree_name}"
                    + (f" (TreeType {tree_type})" if tree_type else "")
                    + f" — using the lhalo_binary set "
                    f"{best[0].name.rsplit('.', 1)[0]}.[0-{len(best) - 1}] "
                    f"in {where}"
                )
            return best
    return []


def _empty_result() -> tuple:
    """(positions, masses, vmax, rvir, vvir, mass_field) for "nothing here"."""
    return (
        np.empty((0, 3), dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        np.empty(0, dtype=np.float32),
        "",
    )


# Every snapshot of a tree file is in one array, so a file is read once and
# split by snapshot (above the mass cut) rather than read again for each of
# the run's snapshots.  A snapshot's share is handed out once and dropped:
# the loader's memory-bounded snapshot cache keeps what is resident, and a
# snapshot it evicted is simply read again.
_file_index: dict[tuple, dict] = {}
_file_locks: dict[tuple, Lock] = {}
_locks_lock = Lock()


def _split_tree_file(
    tree_file: Path,
    mass_cut_msun: float,
    hubble_h: float,
    min_mass_raw: float | None = None,
):
    """{snap: (positions, masses, vmax, rvir, vvir, mass_field)} for every
    snapshot in one lhalo_binary tree file, above the mass cut."""
    with open(tree_file, "rb") as f:
        nforests = np.fromfile(f, dtype=np.int32, count=1)[0]
        nhalos_total = np.fromfile(f, dtype=np.int32, count=1)[0]
        if nhalos_total == 0:
            return {}
        # Skip past the per-forest halo counts to reach the halo records
        # (this fromfile advances the file cursor; the values are unused).
        np.fromfile(f, dtype=np.int32, count=nforests)
        halos = np.fromfile(f, dtype=HALO_DTYPE, count=nhalos_total)

    snaps = halos["SnapNum"]
    order = np.argsort(snaps, kind="stable")
    bounds = np.flatnonzero(np.diff(snaps[order])) + 1
    out = {}
    for rows in np.split(order, bounds):
        if len(rows) == 0:
            continue
        snap_halos = halos[rows]
        # Halo mass in tree files is in units of 1e10 Msun/h, whichever
        # column holds it. Satellites carry Mvir=0, so the mass cut keeps
        # only FOF centrals (what we render as splats).
        mass_field = _pick_mass_field(snap_halos)
        mvir_tree = snap_halos[mass_field].astype(np.float32)  # 10^10 Msun/h
        masses = mvir_tree * 1.0e10 / hubble_h  # Msun
        keep = halo_keep(mvir_tree, masses, mass_cut_msun, min_mass_raw)
        rvir = _compute_rvir(mvir_tree[keep])
        out[int(snap_halos["SnapNum"][0])] = (
            np.ascontiguousarray(snap_halos["Pos"][keep]),
            masses[keep],
            snap_halos["Vmax"].astype(np.float32)[keep],
            rvir,
            _compute_vvir(rvir),
            mass_field,
        )
    return out


def _read_tree_file(
    tree_file: Path,
    snap_num: int,
    mass_cut_msun: float,
    hubble_h: float,
    box_size: float = 0.0,
    min_mass_raw: float | None = None,
) -> tuple:
    """Read one lhalo_binary tree file and return the halo columns for snap_num.

    Returns (positions, masses, vmax, rvir, vvir, mass_field) — mass_field is
    the struct column the mass was taken from (see MASS_FIELDS).
    """
    if not tree_file.exists():
        return _empty_result()
    st = tree_file.stat()  # a replaced file is read afresh
    key = (
        str(tree_file),
        st.st_size,
        st.st_mtime_ns,
        float(mass_cut_msun),
        float(hubble_h),
        min_mass_raw,
    )
    with _locks_lock:
        lock = _file_locks.setdefault(key, Lock())
    with lock:
        entry = _file_index.get(key)
        if entry is None:
            split = _split_tree_file(
                tree_file, mass_cut_msun, hubble_h, min_mass_raw
            )
            entry = {"snaps": split, "present": set(split), "served": set()}
            _file_index[key] = entry
        if snap_num not in entry["present"]:
            return _empty_result()  # no haloes of this snapshot in the file
        if snap_num in entry["served"]:
            # Handed out before and since evicted: read it again, without
            # holding the file's other snapshots a second time.
            hit = _split_tree_file(
                tree_file, mass_cut_msun, hubble_h, min_mass_raw
            ).get(snap_num)
        else:
            hit = entry["snaps"].pop(snap_num)
            entry["served"].add(snap_num)
    return hit if hit is not None else _empty_result()


def clear_cache() -> None:
    """Drop every tree file's split snapshots (used by the tests)."""
    with _locks_lock:
        _file_index.clear()
        _file_locks.clear()


def load_halo_snapshot(
    tree_dir: str | Path,
    tree_name: str,
    snap_num: int,
    first_file: int = 0,
    last_file: int = 7,
    mass_cut: float = 1.0e10,
    max_halos: int | None = None,
    hubble_h: float = 0.73,
    n_jobs: int = -1,
    box_size: float = 0.0,
    tree_type: str = "",
    index_dir: str | Path | None = None,
    min_particles: int | None = None,
    particle_mass: float | None = None,
) -> HaloSnapshot:
    """Load halo positions and masses for one snapshot from lhalo_binary tree files.

    With `index_dir` (the run's output folder) the haloes come from the
    run's halo index (visage.io.halo_index), built there first if needed:
    the trees are then read once, in bounded blocks, instead of held.

    Parameters
    ----------
    tree_dir:  directory containing the tree files
    tree_name: base name (e.g. 'trees_063'); files are tree_name.{first_file..last_file}
    snap_num:  snapshot index to extract
    mass_cut:  minimum halo mass in Msun (after h correction)
    min_particles, particle_mass (10^10 Msun/h): instead, keep haloes of at
               least this many particles (by mass, so rounding can't drop a
               halo of exactly that many)
    max_halos: optional random downsample ceiling.  None (the default)
               loads every halo — no thinning of the field.
    n_jobs:    tree files read side by side (-1 = all CPUs)

    The mass is read from the first populated column of MASS_FIELDS, so tree
    sets that leave Mvir at zero and carry the mass in M_TopHat / M_Mean200
    load correctly instead of coming back empty.
    """
    min_mass_raw = (
        float(min_particles) * float(particle_mass)
        if min_particles and particle_mass
        else None
    )
    tree_dir = Path(tree_dir)
    tree_files = _resolve_tree_files(
        tree_dir, tree_name, first_file, last_file, tree_type
    )
    if not tree_files:
        # Worth its own message: an unreadable/misnamed tree path used to look
        # exactly like a mass cut that filtered everything out.
        if VERBOSE:
            print(
                f"  Haloes: no readable tree files for "
                f"{tree_dir / tree_name}"
                + (f"  (TreeType {tree_type})" if tree_type else "")
            )
            if "ascii" in tree_type.lower():
                # Say why, rather than leaving an empty box to puzzle over.
                print(
                    "  Haloes: ASCII merger trees are not read directly — "
                    "ViSAGE needs the lhalo_binary (or HDF5) trees.  Point "
                    "SimulationDir at the converted set, or keep it beside "
                    "the ASCII file and it will be found automatically."
                )
        return HaloSnapshot.empty(snap_num)

    if index_dir is not None:
        from visage.io import halo_index

        try:
            path = halo_index.ensure(
                index_dir, tree_files, tree_type, box_size
            )
        except OSError as e:
            if VERBOSE:
                print(
                    f"  Haloes: can't write the halo index in {index_dir} "
                    f"({e}); reading the trees directly"
                )
        else:
            return halo_index.read_snapshot(
                path, snap_num, mass_cut, hubble_h, max_halos, min_mass_raw
            )

    n_files = len(tree_files)
    if VERBOSE:
        print(
            f"  Haloes: reading {n_files} tree file(s) in parallel (snap {snap_num})..."
        )

    hdf5_files = [tf for tf in tree_files if h5py.is_hdf5(tf)]
    if hdf5_files:
        # HDF5 trees (SAGE's lhalo_hdf5): read serially — h5py serialises the
        # per-tree reads anyway, and each file is scanned once then cached.
        from visage.io import hdf5_tree_reader

        results = [
            hdf5_tree_reader.read_snapshot(
                tf, snap_num, mass_cut, hubble_h, box_size, min_mass_raw
            )
            for tf in hdf5_files
        ]
    else:
        # Threads: file I/O releases the GIL, so they read side by side.
        workers = n_jobs if n_jobs and n_jobs > 0 else (os.cpu_count() or 1)
        with ThreadPoolExecutor(max(1, min(workers, len(tree_files)))) as ex:
            results = list(
                ex.map(
                    lambda tf: _read_tree_file(
                        tf,
                        snap_num,
                        mass_cut,
                        hubble_h,
                        box_size,
                        min_mass_raw,
                    ),
                    tree_files,
                )
            )

    results = [r for r in results if len(r[0]) > 0]
    if not results:
        if VERBOSE:
            print(f"  Haloes: none found above mass cut ({mass_cut:.1e} Msun)")
        return HaloSnapshot.empty(snap_num)

    positions = np.vstack([r[0] for r in results])
    masses = np.concatenate([r[1] for r in results])
    vmax = np.concatenate([r[2] for r in results])
    rvir = np.concatenate([r[3] for r in results])
    vvir = np.concatenate([r[4] for r in results])

    if max_halos is not None and len(positions) > max_halos:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(positions), max_halos, replace=False)
        positions, masses, vmax, rvir, vvir = (
            positions[idx],
            masses[idx],
            vmax[idx],
            rvir[idx],
            vvir[idx],
        )

    if VERBOSE:
        # Say so when the trees don't carry the mass in Mvir, since it changes
        # what "halo mass" means for colouring, filtering and Rvir/Vvir.
        used = sorted({r[5] for r in results} - {"", MASS_FIELDS[0]})
        note = f" (halo mass from {', '.join(used)})" if used else ""
        print(f"  Haloes: {len(positions):,} loaded{note}")
    return HaloSnapshot(
        positions=positions,
        masses=masses,
        vmax=vmax,
        rvir=rvir,
        vvir=vvir,
        snap_num=snap_num,
    )
