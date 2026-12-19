"""A per-snapshot cache of the galaxy columns ViSAGE reads to load a box.

SAGE26 writes its HDF5 output in chunks of 8,192 rows (32 KB a column
before compression), so reading a snapshot's columns from a run's rank
files is tens of thousands of small reads: on a parallel filesystem
(Lustre) that waits on the storage, not the CPU (miniUchuu on OzSTAR: a
core or less, 15-30 MB/s).  Like the halo index, this keeps one file per
snapshot beside the run (``visage_index/galaxies/``) holding just the
columns ViSAGE reads to load it, each stored whole and uncompressed (the
filesystem compresses), so loading is a few large sequential reads.  The
values are those in SAGE26's files, so every cut and everything after is
unchanged.  It is built by ``visage --index``; a snapshot without a
current cache file is read from the run's files as before, and a run whose
files change is read from them until the cache is rebuilt.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

VERSION = 2
CROWDING_VERSION = 1
# What loading a snapshot reads (galaxy_reader.load_galaxy_snapshot), and
# what drawing it reads next (its gas, bulge, star formation, motion and
# the activity markers); the columns read later on demand (colour by
# another property) still come from the run's own files.
COLUMNS = (
    "Mvir",
    "Type",
    "StellarMass",
    "Posx",
    "Posy",
    "Posz",
    "Rvir",
    "GalaxyIndex",
    "CentralGalaxyIndex",
    # Drawn
    "ColdGas",
    "HotGas",
    "CGMgas",
    "BulgeMass",
    "SfrDisk",
    "SfrBulge",
    "StarFormationRate",
    "Velx",
    "Vely",
    "Velz",
    "CentralMvir",
    "BlackHoleMass",
    "IntraClusterStars",
    "mergeType",
    "QuasarModeBHaccretionMass",
    "FFBRegime",
    "Heating",
    "OutflowRate",
)


def cache_dir(first: str | Path) -> Path:
    return Path(first).parent / "visage_index" / "galaxies"


def snap_path(first: str | Path, snap: int) -> Path:
    return cache_dir(first) / f"snap_{int(snap):03d}.h5"


_SOURCES: dict = {}  # first -> (time looked, sources)


def sources(first: str | Path) -> list:
    """The run's rank files as [name, size, mtime]: a cache file is current
    while they match (looked up at most every few seconds)."""
    from visage.io.sage_files import galaxy_files

    key = str(first)
    now = time.monotonic()
    got = _SOURCES.get(key)
    if got is not None and now - got[0] < 10.0:
        return got[1]
    out = []
    for p in galaxy_files(first):
        st = Path(p).stat()
        out.append([Path(p).name, int(st.st_size), int(st.st_mtime_ns)])
    _SOURCES[key] = (now, out)
    return out


def is_current(path: Path, srcs: list) -> bool:
    if not path.is_file():
        return False
    try:
        with h5py.File(path, "r") as f:
            return (
                int(f.attrs.get("version", 0)) == VERSION
                and json.loads(f.attrs["sources"]) == srcs
            )
    except (OSError, KeyError, ValueError):
        return False


_OPEN: dict = {}  # path -> (sources, open file), for the reads drawing makes
_OPEN_MAX = 4
_open_lock = threading.Lock()


def cached_file(first: str | Path, snap: int):
    """The snapshot's cache file, kept open for the column reads that
    follow loading, if it is current; else None."""
    path = str(snap_path(first, snap))
    srcs = sources(first)
    with _open_lock:
        hit = _OPEN.get(path)
        if hit is not None:
            if hit[0] == srcs and hit[1].id.valid:
                return hit[1]
            _OPEN.pop(path)[1].close()
        if not is_current(Path(path), srcs):
            return None
        try:
            f = h5py.File(path, "r")
        except OSError:
            return None
        while len(_OPEN) >= _OPEN_MAX:
            _OPEN.pop(next(iter(_OPEN)))[1].close()
        _OPEN[path] = (srcs, f)
        return f


@contextmanager
def open_cached(first: str | Path, snap: int):
    """The snapshot's cache group if it is current, else None."""
    path = snap_path(first, snap)
    if not path.is_file():
        yield None
        return
    try:
        f = h5py.File(path, "r")
    except OSError:
        yield None
        return
    try:
        current = int(f.attrs.get("version", 0)) == VERSION and json.loads(
            f.attrs["sources"]
        ) == sources(first)
        yield f if current else None
    except (KeyError, ValueError, OSError):
        yield None
    finally:
        f.close()


def build_snapshot(first: str | Path, snap: int) -> Path | None:
    """Write one snapshot's cache file (atomically); None for a snapshot
    the run didn't write."""
    from visage.io.galaxy_reader import _read_columns
    from visage.io.sage_files import open_snapshot

    path = snap_path(first, snap)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_snapshot(first, snap) as grp:
        if grp is None:
            return None
        names = [n for n in COLUMNS if n in grp]
        cols = _read_columns(grp, names)
    tmp = path.with_suffix(f".building.{os.getpid()}.h5")
    try:
        with h5py.File(tmp, "w") as f:
            for n in names:
                f.create_dataset(n, data=np.ascontiguousarray(cols[n]))
            f.attrs["version"] = VERSION
            f.attrs["snap"] = int(snap)
            f.attrs["sources"] = json.dumps(sources(first))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


# A worker holds a snapshot's columns while it writes them: measured 1.47x
# the columns' bytes (5 M rows over 4 rank files, SAGE26's 8,192-row gzip
# chunks; 1.14x from one file), with a margin; and its own cost.
WORKER_COPIES = 1.6
WORKER_BASE_BYTES = 256 * 1024**2


def _worker_bytes(first, snaps) -> int:
    """Memory one worker needs for the biggest of `snaps` (rows from the
    last, middle and three-quarter snapshots, as a big box peaks between)."""
    from visage.io.sage_files import open_snapshot

    k, rows, per_row = len(snaps), 0, 0
    for s in {snaps[-1], snaps[k // 2], snaps[(3 * k) // 4 if k > 1 else 0]}:
        with open_snapshot(first, s) as grp:
            if grp is None or "Mvir" not in grp:
                continue
            rows = max(rows, int(grp["Mvir"].shape[0]))
            per_row = per_row or sum(
                np.dtype(grp[n].dtype).itemsize for n in COLUMNS if n in grp
            )
    return int(WORKER_BASE_BYTES + WORKER_COPIES * rows * per_row)


def _init_worker(parent: int) -> None:
    """A cache worker: one core, reading its rank files itself (no pool
    of its own: pools within pools multiply the memory)."""
    from visage import procs

    os.environ["VISAGE_CPUS"] = "1"
    os.environ["VISAGE_RANK_READERS"] = "0"
    procs.watch_parent(parent)


def build_workers(first, snaps) -> int:
    """Snapshots built at once: one per core (the job's allocation on HPC),
    no more than the snapshots, as many as the memory cap holds."""
    from visage import system
    from visage.utils import budget

    if len(snaps) <= 1:
        return 1
    fit = budget.cap_bytes() // max(_worker_bytes(first, snaps), 1)
    return max(1, min(system.workers(), len(snaps), int(fit)))


def build(first: str | Path, snaps, progress=None, workers=None) -> int:
    """Build every snapshot's cache file that isn't current; the number
    built.  `progress(done, total, snap, built)` after each.  Snapshots are
    built side by side by `workers` processes (default build_workers), one
    snapshot each, latest (biggest) first; the files are the same however
    many build them."""
    srcs = sources(first)
    snaps = sorted(snaps)
    todo = [s for s in snaps if not is_current(snap_path(first, s), srcs)]
    done = len(snaps) - len(todo)
    if progress is not None:
        for s in snaps:
            if s not in todo:
                progress(snaps.index(s) + 1, len(snaps), s, False)
    if not todo:
        return 0
    n = build_workers(first, todo) if workers is None else max(1, workers)
    built = 0
    if n <= 1:
        for s in todo:
            made = build_snapshot(first, s) is not None
            built += made
            done += 1
            if progress is not None:
                progress(done, len(snaps), s, made)
        return built

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from visage import procs

    pool = ProcessPoolExecutor(
        max_workers=n,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(os.getpid(),),
        max_tasks_per_child=1,  # each worker's memory returned after
    )
    stop = lambda: procs.stop_pool(pool)  # noqa: E731
    procs.add_cleanup(stop)
    try:
        futures = {
            pool.submit(build_snapshot, str(first), s): s
            for s in sorted(todo, reverse=True)
        }
        for fut in as_completed(futures):
            made = fut.result() is not None
            built += made
            done += 1
            if progress is not None:
                progress(done, len(snaps), futures[fut], made)
    except BaseException:
        procs.stop_pool(pool)
        raise
    finally:
        procs.remove_cleanup(stop)
    pool.shutdown(wait=True)
    return built


# ── Each snapshot's glow crowding, worked out once (visage --prepare) ────
#
# The one CPU-heavy step of loading a snapshot.  Stored per snapshot and per
# set of cuts (which galaxies are kept decides it), with the kept galaxies'
# indices, and used only when the cuts, the galaxies kept and the run's
# files all match: else it is worked out as before.


def cut_key(**cuts) -> str:
    return json.dumps({k: cuts[k] for k in sorted(cuts)}, default=float)


def crowding_path(first: str | Path, snap: int, key: str) -> Path:
    import hashlib

    tag = hashlib.sha1(key.encode()).hexdigest()[:12]
    return cache_dir(first) / f"snap_{int(snap):03d}.crowding.{tag}.h5"


def write_crowding(first, snap, key, indices, crowding) -> Path:
    path = crowding_path(first, snap, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".building.{os.getpid()}.h5")
    try:
        with h5py.File(tmp, "w") as f:
            f.create_dataset("indices", data=np.asarray(indices))
            f.create_dataset("crowding", data=np.asarray(crowding))
            f.attrs["version"] = CROWDING_VERSION
            f.attrs["cuts"] = key
            f.attrs["sources"] = json.dumps(sources(first))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def read_crowding(first, snap, key, indices) -> np.ndarray | None:
    """The stored crowding of these galaxies, or None (none stored, or it
    doesn't match the cuts, the galaxies kept or the run's files)."""
    path = crowding_path(first, snap, key)
    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as f:
            if (
                int(f.attrs.get("version", 0)) != CROWDING_VERSION
                or f.attrs.get("cuts") != key
                or json.loads(f.attrs["sources"]) != sources(first)
            ):
                return None
            stored = f["indices"]
            if stored.shape != np.shape(indices):
                return None
            if not np.array_equal(stored[()], np.asarray(indices)):
                return None
            return f["crowding"][()]
    except (OSError, KeyError, ValueError):
        return None
