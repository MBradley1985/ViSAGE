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


# ── Reading the trees, in parallel ───────────────────────────────────

# Memory one reading process may use: the interpreter and its imports, one
# ~64 MB block being read, and one file's centrals (measured ~0.4 GB on
# miniUchuu's 54 MB files; kept generous).
WORKER_BYTES = int(0.6 * 1024**3)


def _centrals(path: str, box_size: float) -> dict:
    """One tree file's centrals (run in a worker process)."""
    tf = Path(path)
    return (
        _hdf5_centrals(tf, box_size)
        if h5py.is_hdf5(tf)
        else _lhalo_binary_centrals(tf)
    )


def build_workers(n_files: int) -> int:
    """Processes to read the tree files with: one per core (the job's
    allocation on HPC), no more than the files, and as many as fit in what
    the memory cap leaves free (the snapshots ViSAGE holds now count)."""
    from visage import system
    from visage.utils import budget

    try:
        from visage.parallel.loader import held_bytes

        held = held_bytes()
    except Exception:
        held = 0
    free = budget.cap_bytes() - budget.OVERHEAD_BYTES - held
    fit = max(1, int(free // WORKER_BYTES))
    return max(1, min(system.workers(), n_files, fit))


def _read_all(tree_files: list[Path], box_size: float, workers):
    """Each tree file's centrals, in file order (so the index doesn't depend
    on how many read it).  At most 2 per worker are read ahead, which keeps
    memory bounded when writing is the slower side."""
    n = len(tree_files)
    workers = build_workers(n) if workers is None else max(1, int(workers))
    if workers <= 1 or n <= 1:
        for tf in tree_files:
            yield _centrals(str(tf), box_size)
        return

    import multiprocessing as mp
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor

    from visage import procs

    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=procs.watch_parent,
        initargs=(os.getpid(),),
    )
    stop = lambda: procs.stop_pool(pool)  # noqa: E731
    procs.add_cleanup(stop)
    try:
        pending = deque()
        files = iter(tree_files)
        for tf in files:
            pending.append(pool.submit(_centrals, str(tf), box_size))
            if len(pending) >= 2 * workers:
                break
        while pending:
            per = pending.popleft().result()
            nxt = next(files, None)
            if nxt is not None:
                pending.append(pool.submit(_centrals, str(nxt), box_size))
            yield per
    finally:
        procs.stop_pool(pool)
        procs.remove_cleanup(stop)


# ── Building ─────────────────────────────────────────────────────────


def build(
    path: Path,
    tree_files: list[Path],
    tree_type: str = "",
    box_size: float = 0.0,
    progress=None,
    workers: int | None = None,
) -> Path:
    """Write the index for `tree_files` to `path` (atomically).  Each tree
    file is read once, by `workers` processes at a time (default: as many
    as the cores and the memory cap allow, see build_workers); memory is
    bounded by a few files' centrals.  `progress(done, total)` is called
    after each file.  The index is the same however many workers read it.

    Each file's centrals go to a scratch file in the order read; then each
    snapshot's haloes are copied from there into place in the index, which
    is renamed to `path` when complete (the scratch file on node-local
    disk when the job has it, $JOBFS).  Disk needed: about twice the
    index, briefly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Per-process names, then one atomic rename: a reader never sees half
    # an index, and two builders couldn't clash (build_once stops a
    # second one starting at all).
    scratch = path.with_suffix(f".runs.{os.getpid()}.hdf5")
    # In an HPC job with node-local disk ($JOBFS), the scratch file goes
    # there: the shared filesystem then sees only the index itself.
    # Only with room for it: 20 bytes a halo (position, mass, vmax), where
    # the trees store at least ~80 (LHalo: 104), so under a quarter of them.
    jobfs = os.environ.get("JOBFS")
    if jobfs and os.path.isdir(jobfs):
        import shutil

        need = sum(Path(f).stat().st_size for f in tree_files) // 4
        if shutil.disk_usage(jobfs).free > need:
            scratch = Path(jobfs) / scratch.name
    building = path.with_suffix(f".building.{os.getpid()}.hdf5")
    t0 = time.perf_counter()
    runs = []  # per file: {snap: (start, count)} in the scratch datasets
    total = 0
    fields: dict[int, int] = {}
    try:
        with h5py.File(scratch, "w") as f:
            cols = {
                "pos": f.create_dataset(
                    "pos", (0, 3), np.float32, maxshape=(None, 3), chunks=True
                ),
                "mass": f.create_dataset(
                    "mass", (0,), np.float32, maxshape=(None,), chunks=True
                ),
                "vmax": f.create_dataset(
                    "vmax", (0,), np.float32, maxshape=(None,), chunks=True
                ),
            }
            for i, per in enumerate(_read_all(tree_files, box_size, workers)):
                # One write per column per file: the snapshots in order,
                # back to back (on a parallel filesystem each small write
                # costs far more than its bytes).
                spans = {}
                at = total
                for snap in sorted(per):
                    n = len(per[snap][1])
                    spans[snap] = (at, n)
                    fields.setdefault(snap, per[snap][3])
                    at += n
                if at > total:
                    order = sorted(per)
                    for name, j in (("pos", 0), ("mass", 1), ("vmax", 2)):
                        ds = cols[name]
                        ds.resize(at, axis=0)
                        ds[total:at] = np.concatenate(
                            [per[q][j] for q in order]
                        )
                    total = at
                runs.append(spans)
                del per
                if progress is not None:
                    progress(i + 1, len(tree_files))

        # Each snapshot's haloes, gathered from every file in file order,
        # then written once per column (on a parallel filesystem each small
        # write costs far more than its bytes).
        last = max((s for spans in runs for s in spans), default=-1)
        counts = np.zeros(last + 2, np.int64)
        for spans in runs:
            for s, (_, n) in spans.items():
                counts[s + 1] += n
        offsets = np.cumsum(counts)
        with h5py.File(scratch, "r") as src, h5py.File(building, "w") as dst:
            out = {
                "pos": dst.create_dataset("pos", (total, 3), np.float32),
                "mass": dst.create_dataset("mass", (total,), np.float32),
                "vmax": dst.create_dataset("vmax", (total,), np.float32),
            }
            srcs = {name: src[name] for name in out}
            for s in range(last + 1):
                pieces = [sp[s] for sp in runs if s in sp and sp[s][1]]
                if not pieces:
                    continue
                at = int(offsets[s])
                for name in out:
                    out[name][at : at + int(counts[s + 1])] = np.concatenate(
                        [srcs[name][a : a + n] for a, n in pieces]
                    )
            dst.create_dataset("offsets", data=offsets)
            field = np.full(last + 1, -1, np.int8)
            for s, k in fields.items():
                field[s] = k
            dst.create_dataset("mass_field", data=field)
            dst.attrs["version"] = VERSION
            dst.attrs["sources"] = json.dumps(_sources(tree_files))
            dst.attrs["tree_type"] = tree_type
            dst.attrs["mass_fields"] = json.dumps(list(MASS_FIELDS))
            dst.attrs["build_seconds"] = time.perf_counter() - t0
        os.replace(building, path)
    finally:
        for leftover in (scratch, building):
            try:
                os.remove(leftover)
            except OSError:
                pass
    return path


# A build in progress, seen by every process and node (the run folder is on
# a shared filesystem on HPC): a second job waits for it instead of reading
# the trees again.  The lock is touched as each tree file is read, so one
# whose builder died goes stale.
LOCK_STALE_S = 1800.0
LOCK_POLL_S = 10.0


def _lock_path(path: Path) -> Path:
    return path.with_suffix(".lock")


def _owner_gone(lock: Path) -> bool:
    """True if the lock was taken on this machine by a process that has
    since ended (killed, crashed): no need to wait out LOCK_STALE_S."""
    import socket

    try:
        host, pid = lock.read_text().strip().rsplit(":", 1)
        pid = int(pid)
    except (OSError, ValueError):
        return False
    if host != socket.gethostname():
        return False  # another node's: only its age tells
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        return False  # alive, someone else's
    return False


def build_once(
    path: Path,
    tree_files: list[Path],
    tree_type: str = "",
    box_size: float = 0.0,
    progress=None,
    on_wait=None,
) -> bool:
    """Build the index unless another process is already building it, in
    which case wait for that one (``on_wait(message)`` says so once).
    True if this process built it."""
    import socket

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _lock_path(path)
    told = False
    while True:
        if is_current(path, tree_files, tree_type):
            return False
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - lock.stat().st_mtime
            except OSError:
                continue  # just released: look again
            if age > LOCK_STALE_S or _owner_gone(lock):
                try:
                    os.remove(lock)  # its builder is gone
                except OSError:
                    pass
                continue
            if not told and on_wait is not None:
                try:
                    who = lock.read_text().strip()
                except OSError:
                    who = "another process"
                on_wait(f"waiting for the halo index being built by {who}")
                told = True
            time.sleep(LOCK_POLL_S)
            continue
        with os.fdopen(fd, "w") as fh:
            fh.write(f"{socket.gethostname()}:{os.getpid()}\n")
        try:
            if is_current(path, tree_files, tree_type):
                return False  # finished just before we took the lock

            def touched(done, total):
                try:
                    os.utime(lock)
                except OSError:
                    pass
                if progress is not None:
                    progress(done, total)

            build(path, tree_files, tree_type, box_size, touched)
            return True
        finally:
            try:
                os.remove(lock)
            except OSError:
                pass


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
            built = build_once(
                path,
                tree_files,
                tree_type,
                box_size,
                progress,
                on_wait=(
                    (lambda m: print(f"  Haloes: {m}"))
                    if halo_reader.VERBOSE
                    else None
                ),
            )
            if halo_reader.VERBOSE and built:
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
