"""The halo index: every FOF-central halo of a run's merger trees, sorted by
snapshot, on disk.

Merger-tree files are ordered by tree, not by snapshot, so one snapshot's
haloes are spread through every file: reading them means scanning all of
the trees.  For a big box (miniUchuu: 128 files of 1 GB) that is far too
slow to do per snapshot and far too big to hold.  So the trees are read
once, in fixed-size blocks (memory stays bounded however big the files),
and each snapshot's haloes are written contiguously to

    <run output>/visage_index/haloes.hdf5

after which a snapshot is one slice read.  Every central is kept (the
halo mass cut is applied on reading), so changing the particle cut never
needs a new index.  The index records the tree files it was built from
(name, size, modification time) and is rebuilt when they change.

Each halo costs 24 bytes on disk: position (Mpc/h), mass (10^10 Msun/h,
from the first populated of MASS_FIELDS in that snapshot, as before) and
Vmax.  Rvir and Vvir are computed from the mass when read.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from threading import Lock

import h5py
import numpy as np

from visage.io import halo_reader
from visage.io.halo_reader import (
    HALO_DTYPE,
    MASS_FIELDS,
    HaloSnapshot,
    _compute_rvir,
    _compute_vvir,
)

VERSION = 1
NAME = "haloes.hdf5"
# Halo records read at a time from an lhalo_binary file (~64 MB).
_BLOCK_HALOS = (64 * 1024**2) // HALO_DTYPE.itemsize

_build_lock = Lock()
_open: dict[str, h5py.File] = {}


def index_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / "visage_index" / NAME


def _sources(tree_files: list[Path]) -> list:
    out = []
    for p in tree_files:
        st = Path(p).stat()
        out.append([Path(p).name, int(st.st_size), int(st.st_mtime_ns)])
    return out


def is_current(path: Path, tree_files: list[Path], tree_type: str) -> bool:
    """Whether the index at `path` was built from exactly these files."""
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as f:
            return (
                int(f.attrs.get("version", 0)) == VERSION
                and json.loads(f.attrs["sources"]) == _sources(tree_files)
                and str(f.attrs.get("tree_type", "")) == tree_type
            )
    except (OSError, KeyError, ValueError):
        return False


# ── Reading each tree file's centrals ────────────────────────────────


def _lhalo_binary_centrals(path: Path) -> dict:
    """{snap: (pos, mass, vmax, field index)} for one lhalo_binary file,
    read in blocks.  Only haloes with some mass are kept (satellites carry
    none); each snapshot's mass comes from its first populated field."""
    snaps, pos, vmax, masses = [], [], [], []
    with open(path, "rb") as f:
        nforests = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        left = int(np.fromfile(f, dtype=np.int32, count=1)[0])
        np.fromfile(f, dtype=np.int32, count=nforests)
        while left > 0:
            block = np.fromfile(
                f, dtype=HALO_DTYPE, count=min(_BLOCK_HALOS, left)
            )
            if len(block) == 0:
                break
            left -= len(block)
            m = np.column_stack([block[n] for n in MASS_FIELDS]).astype(
                np.float32
            )
            keep = np.any(np.isfinite(m) & (m > 0.0), axis=1)
            snaps.append(block["SnapNum"][keep].astype(np.int32))
            pos.append(np.ascontiguousarray(block["Pos"][keep], np.float32))
            vmax.append(block["Vmax"][keep].astype(np.float32))
            masses.append(m[keep])
    if not snaps:
        return {}
    snaps = np.concatenate(snaps)
    pos, vmax, masses = (
        np.concatenate(pos),
        np.concatenate(vmax),
        np.concatenate(masses),
    )
    order = np.argsort(snaps, kind="stable")
    bounds = np.flatnonzero(np.diff(snaps[order])) + 1
    out = {}
    for rows in np.split(order, bounds):
        if len(rows) == 0:
            continue
        m = masses[rows]
        populated = np.any(np.isfinite(m) & (m > 0.0), axis=0)
        k = int(np.argmax(populated)) if populated.any() else 0
        sel = rows[m[:, k] > 0.0]
        out[int(snaps[rows[0]])] = (pos[sel], masses[sel, k], vmax[sel], k)
    return out


def _hdf5_centrals(path: Path, box_size: float) -> dict:
    """The same for an HDF5 tree file (lhalo_hdf5 or Gadget4), from the
    per-file index hdf5_tree_reader builds."""
    from visage.io import hdf5_tree_reader as htr

    idx = htr._build_index(path, box_size)
    if len(idx.snapnum) == 0:
        return {}
    k = (
        MASS_FIELDS.index(idx.mass_field)
        if idx.mass_field in MASS_FIELDS
        else -1
    )
    order = np.argsort(idx.snapnum, kind="stable")
    bounds = np.flatnonzero(np.diff(idx.snapnum[order])) + 1
    out = {}
    for rows in np.split(order, bounds):
        if len(rows) == 0:
            continue
        sel = rows[idx.mass_raw[rows] > 0.0]
        out[int(idx.snapnum[rows[0]])] = (
            idx.positions[sel],
            idx.mass_raw[sel],
            idx.vmax[sel],
            k,
        )
    return out


# ── Building ─────────────────────────────────────────────────────────


def build(
    path: Path,
    tree_files: list[Path],
    tree_type: str = "",
    box_size: float = 0.0,
    progress=None,
) -> Path:
    """Write the index for `tree_files` to `path` (atomically).  Each tree
    file is read once; memory is bounded by one file's centrals.
    `progress(done, total)` is called after each file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Per-process names, then one atomic rename: two jobs building the
    # same run's index at once can't clash, and a reader never sees half
    # an index.
    tmp = path.with_suffix(f".building.{os.getpid()}.hdf5")
    final_tmp = path.with_suffix(f".ready.{os.getpid()}.hdf5")
    t0 = time.perf_counter()
    runs = []  # per file: {snap: (start, count)} in the run datasets
    total = 0
    with h5py.File(tmp, "w") as f:
        cols = {
            "pos": f.create_dataset(
                "run_pos", (0, 3), np.float32, maxshape=(None, 3), chunks=True
            ),
            "mass": f.create_dataset(
                "run_mass", (0,), np.float32, maxshape=(None,), chunks=True
            ),
            "vmax": f.create_dataset(
                "run_vmax", (0,), np.float32, maxshape=(None,), chunks=True
            ),
        }
        fields: dict[int, int] = {}
        for i, tf in enumerate(tree_files):
            per = (
                _hdf5_centrals(tf, box_size)
                if h5py.is_hdf5(tf)
                else _lhalo_binary_centrals(tf)
            )
            spans = {}
            for snap in sorted(per):
                pos, mass, vmax, k = per[snap]
                n = len(mass)
                for name, arr in (
                    ("pos", pos),
                    ("mass", mass),
                    ("vmax", vmax),
                ):
                    ds = cols[name]
                    ds.resize(total + n, axis=0)
                    ds[total : total + n] = arr
                spans[snap] = (total, n)
                fields.setdefault(snap, k)
                total += n
            runs.append(spans)
            del per
            if progress is not None:
                progress(i + 1, len(tree_files))

        # Gather each snapshot's haloes, file by file, into place.
        last = max((s for spans in runs for s in spans), default=-1)
        counts = np.zeros(last + 2, np.int64)
        for spans in runs:
            for s, (_, n) in spans.items():
                counts[s + 1] += n
        offsets = np.cumsum(counts)
        out = {
            "pos": f.create_dataset("pos", (total, 3), np.float32),
            "mass": f.create_dataset("mass", (total,), np.float32),
            "vmax": f.create_dataset("vmax", (total,), np.float32),
        }
        cursor = offsets[:-1].copy()
        for spans in runs:
            for s, (start, n) in sorted(spans.items()):
                at = int(cursor[s])
                for name in out:
                    out[name][at : at + n] = cols[name][start : start + n]
                cursor[s] += n
        f.create_dataset("offsets", data=offsets)
        field = np.full(last + 1, -1, np.int8)
        for s, k in fields.items():
            field[s] = k
        f.create_dataset("mass_field", data=field)
        for name in ("run_pos", "run_mass", "run_vmax"):
            del f[name]
        f.attrs["version"] = VERSION
        f.attrs["sources"] = json.dumps(_sources(tree_files))
        f.attrs["tree_type"] = tree_type
        f.attrs["mass_fields"] = json.dumps(list(MASS_FIELDS))
        f.attrs["build_seconds"] = time.perf_counter() - t0
    # The temporary file still holds the space of the deleted run
    # datasets: copy the final ones into a fresh file.
    with h5py.File(tmp, "r") as src, h5py.File(final_tmp, "w") as dst:
        for name in ("pos", "mass", "vmax", "offsets", "mass_field"):
            src.copy(name, dst)
        for k, v in src.attrs.items():
            dst.attrs[k] = v
    os.remove(tmp)
    os.replace(final_tmp, path)
    return path


def ensure(
    output_dir: str | Path,
    tree_files: list[Path],
    tree_type: str = "",
    box_size: float = 0.0,
    progress=None,
) -> Path:
    """The run's index, built first if missing or out of date."""
    path = index_path(output_dir)
    with _build_lock:
        if not is_current(path, tree_files, tree_type):
            stale = _open.pop(str(path), None)
            if stale is not None:
                stale.close()
            if halo_reader.VERBOSE:
                print(
                    f"  Haloes: indexing {len(tree_files)} tree file(s) "
                    f"into {path} (once)..."
                )
            t = time.perf_counter()
            build(path, tree_files, tree_type, box_size, progress)
            if halo_reader.VERBOSE:
                print(f"  Haloes: indexed in {time.perf_counter() - t:.1f} s")
    return path


# ── Reading ──────────────────────────────────────────────────────────


def _file(path: Path) -> h5py.File:
    with _build_lock:
        f = _open.get(str(path))
        if f is None or not f.id.valid:
            f = _open[str(path)] = h5py.File(path, "r", rdcc_nbytes=0)
        return f


def read_snapshot(
    path: Path,
    snap_num: int,
    mass_cut_msun: float,
    hubble_h: float,
    max_halos: int | None = None,
    min_mass_raw: float | None = None,
) -> HaloSnapshot:
    """One snapshot's haloes above the mass cut, from the index."""
    f = _file(path)
    offsets = f["offsets"]
    if snap_num < 0 or snap_num + 1 >= len(offsets):
        return HaloSnapshot.empty(snap_num)
    a, b = int(offsets[snap_num]), int(offsets[snap_num + 1])
    if b <= a:
        return HaloSnapshot.empty(snap_num)
    mass_raw = f["mass"][a:b]
    # The same arithmetic as reading the trees directly, so the cut keeps
    # exactly the same haloes (a halo right at the cut is decided by
    # float32 rounding).
    masses = mass_raw * 1.0e10 / hubble_h
    keep = np.flatnonzero(
        halo_reader.halo_keep(mass_raw, masses, mass_cut_msun, min_mass_raw)
    )
    if max_halos is not None and len(keep) > max_halos:
        rng = np.random.default_rng(42)
        keep = np.sort(rng.choice(keep, max_halos, replace=False))
    positions = f["pos"][a:b][keep]
    vmax = f["vmax"][a:b][keep]
    rvir = _compute_rvir(mass_raw[keep])
    if halo_reader.VERBOSE:
        k = int(f["mass_field"][snap_num])
        note = (
            f" (halo mass from {MASS_FIELDS[k]})"
            if 0 < k < len(MASS_FIELDS)
            else ""
        )
        print(f"  Haloes: {len(keep):,} loaded{note}")
    return HaloSnapshot(
        positions=positions,
        masses=masses[keep],
        vmax=vmax,
        rvir=rvir,
        vvir=_compute_vvir(rvir),
        snap_num=snap_num,
    )


def close_all() -> None:
    with _build_lock:
        for f in _open.values():
            try:
                f.close()
            except Exception:
                pass
        _open.clear()
