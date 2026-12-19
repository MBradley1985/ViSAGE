"""A lean copy of a run's galaxy files: the columns ViSAGE reads to load a
box, in the run's own layout.

SAGE26 writes one HDF5 file per MPI rank, every snapshot's galaxies
interleaved through it in 8,192-row compressed chunks.  Reading a
snapshot from those is tens of thousands of small reads scattered over
every file: on Lustre that waits on the storage (miniUchuu on OzSTAR:
~110 MB/s however many processes read).  So, as SAGE26 does, one worker
per rank file: it reads its file once, front to back, in large reads (the
needed chunks in file order, merged where the gaps are small), and writes
``visage_index/galaxies/<same name>``: those columns of every snapshot,
whole and uncompressed.  ViSAGE then reads a snapshot from those files as
it reads the run's (MergedGroup), in a few large reads.  The values are
SAGE26's.  Built by ``visage --index`` / ``--prepare``; while the run's
files change, it isn't used.
"""

from __future__ import annotations

import json
import os
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np

VERSION = 3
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


# Reads merged across gaps up to this, at most this big (Lustre: reads of
# 4 MB or more; OzSTAR user guide).
MERGE_GAP = 1 << 20
MAX_READ = 64 << 20
# On a cluster's parallel filesystem (Lustre) a worker mostly waits on its
# reads: miniUchuu kept 3.3 of 8 cores busy with 8 workers, 2.5 of 4 with 4,
# and the build went as fast as the workers (594 s with 8, 799 s with 4).
# Two to a core keep the job's cores busy.  (On a desktop's disk the build
# is decoding, one worker to a core.)
HPC_READERS_PER_CORE = 2


def cache_dir(first: str | Path) -> Path:
    return Path(first).parent / "visage_index" / "galaxies"


def _entry(path) -> list:
    st = Path(path).stat()
    return [Path(path).name, int(st.st_size), int(st.st_mtime_ns)]


_SOURCES: dict = {}  # first -> (time looked, sources)


def sources(first: str | Path) -> list:
    """The run's rank files as [name, size, mtime] (looked up at most
    every few seconds)."""
    from visage.io.sage_files import galaxy_files

    key = str(first)
    now = time.monotonic()
    got = _SOURCES.get(key)
    if got is not None and now - got[0] < 10.0:
        return got[1]
    out = [_entry(p) for p in galaxy_files(first)]
    _SOURCES[key] = (now, out)
    return out


def _rank_current(path: Path, entry: list) -> bool:
    try:
        with h5py.File(path, "r") as f:
            return (
                int(f.attrs.get("version", 0)) == VERSION
                and json.loads(f.attrs["source"]) == entry
            )
    except (OSError, KeyError, ValueError):
        return False


_CURRENT: dict = {}  # first -> (sources, current?)


def current(first: str | Path) -> bool:
    """Every rank file has its cache copy, made from it as it is now."""
    srcs = sources(first)
    hit = _CURRENT.get(str(first))
    if hit is not None and hit[0] == srcs:
        return hit[1]
    d = cache_dir(first)
    ok = bool(srcs) and all(_rank_current(d / e[0], e) for e in srcs)
    _CURRENT[str(first)] = (srcs, ok)
    return ok


def _cache_first(first) -> Path:
    return cache_dir(first) / Path(first).name


_OPEN: dict = {}  # (first, snap) -> (sources, files, group), for later reads
_OPEN_MAX = 4
_open_lock = threading.Lock()


def cached_file(first: str | Path, snap: int):
    """The snapshot's columns from the cache, kept open for the column
    reads that follow loading, if it is current; else None."""
    from visage.io.sage_files import MergedGroup, galaxy_files

    key = (str(first), int(snap))
    srcs = sources(first)
    with _open_lock:
        hit = _OPEN.get(key)
        if hit is not None:
            if hit[0] == srcs and all(f.id.valid for f in hit[1]):
                return hit[2]
            for f in _OPEN.pop(key)[1]:
                f.close()
        if not current(first):
            return None
        name = f"Snap_{int(snap)}"
        try:
            files = [
                h5py.File(p, "r") for p in galaxy_files(_cache_first(first))
            ]
        except OSError:
            return None
        groups = [f[name] for f in files if name in f]
        if not groups:
            for f in files:
                f.close()
            return None
        grp = groups[0] if len(groups) == 1 else MergedGroup(groups)
        while len(_OPEN) >= _OPEN_MAX:
            for f in _OPEN.pop(next(iter(_OPEN)))[1]:
                f.close()
        _OPEN[key] = (srcs, files, grp)
        return grp


@contextmanager
def open_cached(first: str | Path, snap: int):
    """The snapshot's group in the cache if it is current, else None."""
    from visage.io.sage_files import open_snapshot

    if not current(first):
        yield None
        return
    with open_snapshot(_cache_first(first), snap) as grp:
        yield grp


# ── Building: one worker per rank file, as SAGE26 writes them ──────────


def _decode(raw: bytes, ds_filters, mask: int, dtype, n: int) -> np.ndarray:
    """A chunk's bytes through its filters, last first (deflate, shuffle)."""
    for i, fid in reversed(list(enumerate(ds_filters))):
        if mask & (1 << i):
            continue  # this chunk skipped that filter
        if fid == h5py.h5z.FILTER_DEFLATE:
            raw = zlib.decompress(raw)
        elif fid == h5py.h5z.FILTER_SHUFFLE:
            size = np.dtype(dtype).itemsize
            b = np.frombuffer(raw, np.uint8)
            raw = b.reshape(size, -1).T.tobytes()
    return np.frombuffer(raw, dtype=dtype)[:n]


def _filters(ds) -> list | None:
    """The dataset's filter ids if this module can undo them, else None."""
    plist = ds.id.get_create_plist()
    ids = [plist.get_filter(i)[0] for i in range(plist.get_nfilters())]
    ok = {h5py.h5z.FILTER_DEFLATE, h5py.h5z.FILTER_SHUFFLE}
    return ids if set(ids) <= ok else None


def build_rank(src: str, out: str) -> int:
    """Write the cache copy of one rank file (atomically): the bytes it
    holds."""
    cols: dict = {}  # (snap, name) -> array
    plan = []  # (file offset, size, mask, array, row offset, filters)
    with h5py.File(src, "r") as f:
        for snap in (k for k in f if k.startswith("Snap_")):
            g = f[snap]
            for name in COLUMNS:
                ds = g.get(name)
                if not isinstance(ds, h5py.Dataset) or ds.ndim != 1:
                    continue
                arr = np.empty(ds.shape, ds.dtype)
                cols[(snap, name)] = arr
                flt = _filters(ds) if ds.chunks else None
                if flt is None or not len(arr):
                    if len(arr):
                        ds.read_direct(arr)
                    continue
                for i in range(ds.id.get_num_chunks()):
                    c = ds.id.get_chunk_info(i)
                    plan.append(
                        (
                            c.byte_offset,
                            c.size,
                            c.filter_mask,
                            arr,
                            c.chunk_offset[0],
                            flt,
                        )
                    )
    plan.sort(key=lambda p: p[0])
    spans = []  # (first, last plan index, start, end): one merged read each
    i = 0
    while i < len(plan):
        j, a, b = i, plan[i][0], plan[i][0] + plan[i][1]
        while (
            j + 1 < len(plan)
            and plan[j + 1][0] - b <= MERGE_GAP
            and plan[j + 1][0] + plan[j + 1][1] - a <= MAX_READ
        ):
            j += 1
            b = max(b, plan[j][0] + plan[j][1])
        spans.append((i, j, a, b))
        i = j + 1
    # The next span is read while this one decodes, so the worker's core
    # isn't left waiting on the disk.
    fd = os.open(src, os.O_RDONLY)
    try:
        with ThreadPoolExecutor(1) as io:

            def fetch(k):
                return io.submit(
                    os.pread, fd, spans[k][3] - spans[k][2], spans[k][2]
                )

            nxt = fetch(0) if spans else None
            for k, (i, j, a, _) in enumerate(spans):
                buf = nxt.result()
                if k + 1 < len(spans):
                    nxt = fetch(k + 1)
                for off, size, mask, arr, row, flt in plan[i : j + 1]:
                    n = min(arr.shape[0] - row, len(arr))
                    vals = _decode(
                        buf[off - a : off - a + size], flt, mask, arr.dtype, n
                    )
                    arr[row : row + len(vals)] = vals
    finally:
        os.close(fd)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".building.{os.getpid()}.h5")
    try:
        with h5py.File(src, "r") as s, h5py.File(tmp, "w") as d:
            if "Header" in s:
                s.copy("Header", d)
            for (snap, name), arr in cols.items():
                d.require_group(snap).create_dataset(name, data=arr)
            d.attrs["version"] = VERSION
            d.attrs["source"] = json.dumps(_entry(src))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return sum(a.nbytes for a in cols.values())


def _rank_bytes(src) -> int:
    """The bytes one rank file's columns take (from its metadata)."""
    with h5py.File(src, "r") as f:
        return sum(
            f[s][n].size * f[s][n].dtype.itemsize
            for s in f
            if s.startswith("Snap_")
            for n in COLUMNS
            if n in f[s] and isinstance(f[s][n], h5py.Dataset)
        )


def _init_worker(parent: int) -> None:
    from visage import procs

    procs.watch_parent(parent)


def build(first: str | Path, snaps=None, progress=None, workers=None) -> int:
    """Make every rank file's cache copy that isn't current, one worker per
    rank file at a time, as many at once as the cores (system.workers: a
    laptop keeps cores free) and the memory cap allow; the number made.
    `progress(done, total, name, made)` after each.  (`snaps` is ignored:
    a rank file holds them all.)"""
    from visage import system
    from visage.io.sage_files import galaxy_files
    from visage.utils import budget

    srcs = [str(p) for p in galaxy_files(first)]
    d = cache_dir(first)
    todo = [p for p in srcs if not _rank_current(d / Path(p).name, _entry(p))]
    _CURRENT.pop(str(first), None)
    if not todo:
        return 0
    need = int(1.2 * _rank_bytes(todo[0])) + 256 * 1024**2
    n = workers or max(
        1,
        min(
            system.workers()
            * (HPC_READERS_PER_CORE if budget.hpc_mode() else 1),
            len(todo),
            budget.cap_bytes() // need,
        ),
    )
    done = len(srcs) - len(todo)
    if n <= 1:
        for p in todo:
            build_rank(p, str(d / Path(p).name))
            done += 1
            if progress is not None:
                progress(done, len(srcs), Path(p).name, True)
        return len(todo)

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
            pool.submit(build_rank, p, str(d / Path(p).name)): p for p in todo
        }
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if progress is not None:
                progress(done, len(srcs), Path(futures[fut]).name, True)
    except BaseException:
        procs.stop_pool(pool)
        raise
    finally:
        procs.remove_cleanup(stop)
    pool.shutdown(wait=True)
    _CURRENT.pop(str(first), None)
    return len(todo)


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
