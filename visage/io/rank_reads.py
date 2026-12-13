"""Reading a column's rank files in parallel (and a pool of worker
processes other parallel work shares: glow crowding).

A big MPI run writes each snapshot over many rank files (miniUchuu: 64),
and reading them one after another leaves every core but one idle: waiting
on a parallel filesystem and decompressing gzip on one core.  Here each
rank file's part is read by a pool of worker processes, each opening its own
files, and the parts are joined in rank order, so the result is exactly what
reading them in turn gives.

Used by MergedDataset (sage_files) for whole columns and by read_rows
(galaxy_reader) for chosen rows.  Off inside worker processes (no pools
within pools), for runs of fewer than MIN_PARTS rank files, and with
VISAGE_RANK_READERS=0; that variable can also set the number of readers.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import threading

import numpy as np

MIN_PARTS = 4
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


def _read_whole(path: str, name: str) -> np.ndarray:
    """Worker: one rank file's whole column."""
    return np.asarray(_dataset(path, name))


def _read_rows(path: str, name: str, rows: np.ndarray) -> np.ndarray:
    """Worker: chosen rows (sorted, local) of one rank file's column."""
    from visage.io.galaxy_reader import read_rows

    return read_rows(_dataset(path, name), rows)


def whole(parts: list) -> np.ndarray | None:
    """The parts (h5py datasets, in rank order) joined, read in parallel;
    None when parallel reading is off (the caller reads them itself)."""
    if len(parts) < MIN_PARTS:
        return None
    pool = _pool()
    if pool is None:
        return None
    futures = [
        pool.submit(_read_whole, p.file.filename, p.name) for p in parts
    ]
    return np.concatenate([f.result() for f in futures])


def rows(parts: list, offsets, srt: np.ndarray) -> list | None:
    """For sorted global rows `srt`: each part's values for its rows, read
    in parallel, as [(lo, hi, values)] slices of srt; None when off."""
    if len(parts) < MIN_PARTS:
        return None
    pool = _pool()
    if pool is None:
        return None
    jobs = []
    for start, p in zip(offsets[:-1], parts, strict=True):
        n = p.shape[0]
        lo = int(np.searchsorted(srt, start))
        hi = int(np.searchsorted(srt, start + n))
        if hi > lo:
            local = srt[lo:hi] - int(start)
            jobs.append(
                (
                    lo,
                    hi,
                    pool.submit(_read_rows, p.file.filename, p.name, local),
                )
            )
    return [(lo, hi, f.result()) for lo, hi, f in jobs]


def _read_file(path: str, group: str, names: tuple, rows) -> dict:
    """Worker: several columns of one rank file's group, whole or at
    `rows` (sorted, local), in one visit to the file."""
    from visage.io.galaxy_reader import read_rows

    out = {}
    for name in names:
        ds = _dataset(path, f"{group}/{name}")
        out[name] = np.asarray(ds) if rows is None else read_rows(ds, rows)
    return out


def _file_jobs(merged, names, srt):
    """Submit one job per rank file: every column it needs from that file
    (as SAGE's MPI ranks each work through their own files)."""
    pool = _pool()
    groups = merged._groups
    if pool is None or groups is None or len(groups) < MIN_PARTS:
        return None
    offsets = merged.offsets
    jobs = []
    for k, g in enumerate(groups):
        if srt is None:
            rows, lo, hi = None, 0, 0
        else:
            lo = int(np.searchsorted(srt, offsets[k]))
            hi = int(np.searchsorted(srt, offsets[k + 1]))
            if hi == lo:
                continue
            rows = srt[lo:hi] - int(offsets[k])
        jobs.append(
            (
                k,
                lo,
                hi,
                pool.submit(
                    _read_file, g.file.filename, g.name, tuple(names), rows
                ),
            )
        )
    return jobs


def whole_columns(merged, names) -> dict | None:
    """Whole columns of a MergedGroup, read file by file in parallel and
    joined in rank order; None when off (read column by column)."""
    jobs = _file_jobs(merged, names, None)
    if jobs is None:
        return None
    got = [f.result() for _, _, _, f in jobs]
    return {n: np.concatenate([g[n] for g in got]) for n in names}


def column_rows(merged, names, srt) -> dict | None:
    """For sorted global rows `srt`: each column's values there, read file
    by file in parallel; None when off."""
    jobs = _file_jobs(merged, names, np.asarray(srt, dtype=np.int64))
    if jobs is None:
        return None
    out = {}
    for _k, lo, hi, f in jobs:
        got = f.result()
        for n in names:
            v = got[n]
            if n not in out:
                out[n] = np.empty((len(srt), *v.shape[1:]), dtype=v.dtype)
            out[n][lo:hi] = v
    return out
