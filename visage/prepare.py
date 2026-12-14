"""visage --prepare: a run's heavy work done once, in a batch job.

Loading a box's snapshot does one CPU-heavy thing, its galaxies' glow
crowding.  Here it is worked out for every written snapshot once and kept
in the galaxy cache (galaxy_cache), so viewing later only reads: the job
that prepares keeps its cores busy, and the one that views can be small.

Snapshots are shared out to worker processes, one snapshot to a worker
and one core each (no pools within pools), biggest first so the cores
stay evenly loaded to the end, as many at once as the cores and the memory
allow.  Each worker exits after its snapshot, so its memory is returned.
The crowding is the same as working it out while loading (same slabs and
order, one thread).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# A worker's memory per row of its snapshot's cache file (all the galaxies,
# kept or not) and its own cost.  Measured on OzSTAR (miniUchuu): 2.31 GB
# at most for ~38 M rows, ~61 bytes a row; sizing it per kept galaxy at 150
# bytes over the whole row count allowed 9 workers where 16 fitted.
WORKER_BYTES_PER_ROW = 64
WORKER_BASE_BYTES = 256 * 1024**2


def _cuts() -> dict:
    """The viewer's default cuts for a box (as it loads them)."""
    from visage.bench import _cuts as cuts

    return cuts()


def _init_worker(parent: int) -> None:
    from visage import procs

    # One core each: the workers side by side are the parallelism.
    os.environ["VISAGE_CPUS"] = "1"
    os.environ["VISAGE_RANK_READERS"] = "0"
    procs.watch_parent(parent)


def _prepare_one(par: str, snap: int, cuts: dict) -> tuple:
    """Worker: one snapshot's crowding, worked out and stored."""
    import resource
    import sys

    import numpy as np

    from visage.io import galaxy_cache, galaxy_reader, halo_reader
    from visage.io.par_reader import parse_par
    from visage.io.snapshot_table import SnapshotTable
    from visage.parallel.loader import SnapshotLoader
    from visage.utils.sizing import galaxy_world_radii_rvir, glow_crowding

    galaxy_reader.VERBOSE = halo_reader.VERBOSE = False
    t0 = time.perf_counter()
    cfg = parse_par(par)
    loader = SnapshotLoader(
        cfg, SnapshotTable(cfg.snap_list_path), n_jobs=1, processes=0, **cuts
    )
    gals = loader.load_galaxies(snap)
    n = int(gals.count)
    # Stored even when empty, so a snapshot without galaxies isn't redone.
    crowding = (
        glow_crowding(
            gals.positions, galaxy_world_radii_rvir(gals.rvir, gals.mvir)
        )
        if n
        else np.ones(0)
    )
    galaxy_cache.write_crowding(
        cfg.hdf5_path, snap, loader.cut_key(), gals.sage_indices, crowding
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = peak if sys.platform == "darwin" else peak * 1024
    loader.shutdown()
    return snap, n, time.perf_counter() - t0, int(peak)


def _rows(first, snap) -> int:
    """A snapshot's galaxy rows (from its cache file), to order by size."""
    import h5py

    from visage.io import galaxy_cache

    try:
        with h5py.File(galaxy_cache.snap_path(first, snap), "r") as f:
            return int(f["Mvir"].shape[0])
    except (OSError, KeyError):
        return 0


def workers_for(rows: int, cores: int, cap: int) -> int:
    """Workers at once: every core, as many as the memory holds for the
    biggest snapshot."""
    need = WORKER_BASE_BYTES + WORKER_BYTES_PER_ROW * max(rows, 1)
    return max(1, min(cores, cap // need))


def prepare(par: str, progress=print) -> dict:
    """Work out and store the crowding of every written snapshot of `par`
    not stored yet for the viewer's cuts; a summary."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from visage import procs, system
    from visage.io import galaxy_cache
    from visage.io.par_reader import parse_par
    from visage.io.sage_files import written_snapshots
    from visage.utils import budget

    cfg = parse_par(par)
    first = cfg.hdf5_path
    cuts = _cuts()
    snaps = written_snapshots(first)
    from visage.io.snapshot_table import SnapshotTable
    from visage.parallel.loader import SnapshotLoader

    probe = SnapshotLoader(
        cfg, SnapshotTable(cfg.snap_list_path), n_jobs=1, processes=0, **cuts
    )
    key = probe.cut_key()
    probe.shutdown()
    todo = [
        s
        for s in snaps
        if not galaxy_cache.crowding_path(first, s, key).is_file()
    ]
    # Longest first, so the cores stay evenly busy to the end: the latest
    # snapshots, where galaxies are most numerous and most clustered.  On
    # OzSTAR (miniUchuu) the time a snapshot took fell almost exactly with
    # its number (snapshot 49: 144 s ... 16: 41 s); ordered by row count
    # the slowest came last and a few workers ran on alone (50% busy;
    # this order: 97% on those times).
    todo.sort(reverse=True)
    if not todo:
        progress("Crowding is up to date for every snapshot.")
        return dict(prepared=0, snapshots=len(snaps))
    cores = system.cpu_count()
    n = workers_for(
        max(_rows(first, s) for s in todo), cores, budget.cap_bytes()
    )
    progress(
        f"Crowding for {len(todo)} snapshots: {n} at once "
        f"(of {cores} cores), one core each"
    )
    t0 = time.perf_counter()
    cpu0 = os.times()
    done, peak_worker = 0, 0
    pool = ProcessPoolExecutor(
        max_workers=n,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(os.getpid(),),
        max_tasks_per_child=1,  # each worker's memory returned after
    )
    try:
        futures = [pool.submit(_prepare_one, str(par), s, cuts) for s in todo]
        for fut in as_completed(futures):
            snap, gal, dt, peak = fut.result()
            done += 1
            peak_worker = max(peak_worker, peak)
            progress(
                f"  snapshot {snap}: {gal:,} galaxies in {dt:.0f} s "
                f"({done}/{len(todo)}, {time.perf_counter() - t0:.0f} s)"
            )
    except BaseException:  # cancelled or failed: its workers end now
        procs.stop_pool(pool)
        raise
    # All done: closed the ordinary way, which tells every worker to stop,
    # including one just started to replace a finished one (each worker
    # does one snapshot).  Ending them by force instead could miss that
    # one, and ViSAGE then waited for it forever at exit.
    pool.shutdown(wait=True)
    wall = time.perf_counter() - t0
    cpu1 = os.times()
    cpu = (cpu1.children_user - cpu0.children_user) + (
        cpu1.children_system - cpu0.children_system
    )
    summary = dict(
        prepared=done,
        snapshots=len(snaps),
        workers=n,
        cores=cores,
        wall_s=round(wall, 1),
        cpu_s=round(cpu, 1),
        efficiency=round(cpu / max(wall * cores, 1e-9), 3),
        worker_peak_gb=round(peak_worker / 1024**3, 2),
    )
    progress(
        f"Prepared {done} snapshots in {wall:.0f} s: {cpu / max(wall, 1e-9):.1f} "
        f"of {cores} cores busy on average ({100 * summary['efficiency']:.0f}%), "
        f"a worker held at most {summary['worker_peak_gb']:.2f} GB"
    )
    return summary


def main(par: str) -> None:
    from visage.cli import _build_index

    _build_index(par)  # halo index and galaxy cache first (once)
    prepare(str(Path(par)))
