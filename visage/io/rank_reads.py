"""Reading a column's rank files in parallel (and a pool of worker
processes other parallel work shares: glow crowding).

A big MPI run writes each snapshot over many rank files (miniUchuu: 64),
and reading them one after another leaves every core but one idle: waiting
on a parallel filesystem and decompressing gzip on one core.  Here each
rank file's part is read by a pool of worker processes, each opening its own
files, and the parts are joined in rank order, so the result is exactly what
reading them in turn gives.

Used for whole columns and chosen rows, of runs written to many rank files
or to one (read in blocks of rows then).  Off inside the workers (no pools
within pools), for reads too small to be worth sharing out (MIN_VALUES),
and with VISAGE_RANK_READERS=0; that variable can also set the number of
readers.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading

import numpy as np

_POOL: dict = {"pool": None, "n": 0}
_LOCK = threading.Lock()
_OPEN: dict = {}  # in a worker: path -> open h5py.File
_IN_READER = False


def _init_reader(parent_pid: int) -> None:
    global _IN_READER
    _IN_READER = True
    from visage import procs

    procs.watch_parent(parent_pid)


def readers() -> int:
    """How many reader processes: every core on HPC (the job's), else all
    but one; 0 when off."""
    env = os.environ.get("VISAGE_RANK_READERS")
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    if _IN_READER:  # a rank reader itself: no pools within pools
        return 0
    from visage import system
    from visage.utils import budget

    cores = system.cpu_count()
    return cores if budget.hpc_mode() else max(0, cores - 1)


def _pool():
    n = readers()
    if n < 2:
        return None
    with _LOCK:
        if _POOL["pool"] is not None and getattr(
            _POOL["pool"], "_broken", False
        ):
            _POOL["pool"] = None
        if _POOL["pool"] is None:
            from concurrent.futures import ProcessPoolExecutor

            from visage import procs

            _POOL["pool"] = ProcessPoolExecutor(
                max_workers=n,
                mp_context=mp.get_context("spawn"),
                initializer=_init_reader,
                initargs=(os.getpid(),),
            )
            _POOL["n"] = n
            procs.add_cleanup(stop)
        return _POOL["pool"]


def pool():
    """The reader processes (started if need be), for other work shared
    out the same way (glow crowding's slabs); None when off."""
    return _pool()


def pool_size() -> int:
    return int(_POOL["n"]) if _POOL["pool"] is not None else 0


def stop() -> None:
    from visage import procs

    with _LOCK:
        pool, _POOL["pool"] = _POOL["pool"], None
    if pool is None:
        return
    # Gently first: idle workers exit on their own (ended abruptly, they
    # leave their queue's locks behind); one still reading after the
    # grace period is stopped.
    import time

    workers = list(getattr(pool, "_processes", {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    t_end = time.monotonic() + procs.GRACE_S
    for w in workers:
        w.join(max(0.0, t_end - time.monotonic()))
    late = [w for w in workers if w.is_alive()]
    for w in late:  # still reading: stopped
        w.terminate()
    for w in late:
        w.join(1)
        if w.is_alive():
            w.kill()
            w.join(1)
    if not late:
        pool.shutdown(wait=True)  # its own thread finishes too


def _dataset(path: str, name: str):
    import h5py

    f = _OPEN.get(path)
    if f is None or not f.id.valid:
        f = _OPEN[path] = h5py.File(path, "r")
    return f[name]


def _read_slice(path: str, name: str, start: int, stop: int) -> np.ndarray:
    """Worker: rows start:stop of one file's column."""
    return np.asarray(_dataset(path, name)[start:stop])


def _read_rows(path: str, name: str, rows: np.ndarray) -> np.ndarray:
    """Worker: chosen rows (sorted, local) of one file's column."""
    from visage.io.galaxy_reader import read_rows

    return read_rows(_dataset(path, name), rows)


# Reads smaller than this many values aren't worth sharing out.
MIN_VALUES = 1_000_000
# Rows a job reads at least (a block of a column).
MIN_BLOCK = 262_144


def _block(total: int, workers: int) -> int:
    """Rows per job: enough jobs (three per worker) to keep every worker
    busy to the end, none too small to be worth its overhead."""
    return max(MIN_BLOCK, -(-total // max(1, 3 * workers)))


def read(columns: dict, srt: np.ndarray | None = None) -> dict | None:
    """Columns read in parallel, as SAGE's MPI ranks share a box: each
    column is [(file, dataset, rows)] for its pieces (rank files, in rank
    order; one for a run written to one file), and each job reads one
    piece, or a block of one, in a worker that keeps its files open.  So a
    run of many rank files is read a file and column per job, and one
    written to a single file a block of rows per job: every core either
    way.  Whole columns, or the sorted global rows `srt`.  The same values
    as reading them one by one; None when that's what to do (parallel
    reading off, or too little to read)."""
    if not columns:
        return None
    pieces = next(iter(columns.values()))
    if len(pieces) == 1 and not on_shared_filesystem(pieces[0][0]):
        # One file on a local disk reads faster here than handed between
        # processes (measured: 1.1 s here, 2.4 s shared out, 20 M rows).
        return None
    total_rows = sum(n for _, _, n in pieces) if srt is None else len(srt)
    if total_rows * len(columns) < MIN_VALUES:
        return None
    pool = _pool()
    if pool is None:
        return None
    block = _block(total_rows * len(columns), _POOL["n"])
    jobs = []  # (name, out start, out stop, future)
    for name, parts in columns.items():
        offset = 0
        for path, dsname, n in parts:
            if srt is None:
                for a in range(0, n, block):
                    b = min(n, a + block)
                    jobs.append(
                        (
                            name,
                            offset + a,
                            offset + b,
                            pool.submit(_read_slice, path, dsname, a, b),
                        )
                    )
            else:
                lo = int(np.searchsorted(srt, offset))
                hi = int(np.searchsorted(srt, offset + n))
                for a in range(lo, hi, block):
                    b = min(hi, a + block)
                    jobs.append(
                        (
                            name,
                            a,
                            b,
                            pool.submit(
                                _read_rows, path, dsname, srt[a:b] - offset
                            ),
                        )
                    )
            offset += n
    out: dict = {}
    for name, a, b, fut in jobs:
        v = fut.result()
        if name not in out:
            length = offset_of(columns[name]) if srt is None else len(srt)
            out[name] = np.empty((length, *v.shape[1:]), dtype=v.dtype)
        out[name][a:b] = v
    return out


def offset_of(parts) -> int:
    return sum(n for _, _, n in parts)


def pieces(parts: list) -> list:
    """[(file, dataset, rows)] for h5py datasets (a column's rank files,
    in rank order, or the one dataset of a single file)."""
    return [(p.file.filename, p.name, int(p.shape[0])) for p in parts]


def whole(parts: list) -> np.ndarray | None:
    """A column whole (its rank files' parts joined), read in parallel;
    None when the caller should read it itself."""
    got = read({"c": pieces(parts)})
    return None if got is None else got["c"]


def rows(parts: list, srt: np.ndarray) -> np.ndarray | None:
    """A column's values at the sorted global rows `srt`, read in
    parallel; None when the caller should read them itself."""
    got = read({"c": pieces(parts)}, srt)
    return None if got is None else got["c"]


# Filesystems where waiting on the storage, not the CPU, sets the pace:
# reading in parallel pays there even for a single file.
_SHARED_FS = {
    "lustre",
    "nfs",
    "nfs4",
    "gpfs",
    "beegfs",
    "cifs",
    "smbfs",
    "smb3",
    "ceph",
    "fuse.sshfs",
    "panfs",
    "wekafs",
    "pvfs2",
    "orangefs",
}
_FS_CACHE: dict = {}


def on_shared_filesystem(path: str) -> bool:
    """Whether `path` is on a network or parallel filesystem (from
    /proc/mounts on Linux; elsewhere taken as a local disk)."""
    path = os.path.realpath(path)
    folder = os.path.dirname(path)
    if folder in _FS_CACHE:
        return _FS_CACHE[folder]
    try:
        with open("/proc/mounts") as f:
            kind = mount_kind(folder, f)
    except OSError:
        kind = ""
    shared = kind in _SHARED_FS
    _FS_CACHE[folder] = shared
    return shared


def mount_kind(folder: str, mounts) -> str:
    """The filesystem type `folder` is on, from /proc/mounts lines (the
    longest mount point holding it)."""
    best, kind = "", ""
    for line in mounts:
        bits = line.split()
        if len(bits) < 3:
            continue
        mount = bits[1].replace("\\040", " ")
        inside = folder == mount or folder.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) > len(best):
            best, kind = mount, bits[2]
    return kind
