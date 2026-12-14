"""Background snapshot loads in reader processes: the same snapshots as
reading in-process, their memory counted against the cap, and nothing left
running once the loader is shut down."""

from __future__ import annotations

import time

import numpy as np
import psutil
import pytest

from visage.io.par_reader import parse_par
from visage.io.snapshot_table import SnapshotTable
from visage.parallel import loader as ld
from visage.utils import budget


def _children():
    return [
        c
        for c in psutil.Process().children(recursive=True)
        if not any(
            w in " ".join(c.cmdline())
            for w in ("visage._reaper", "resource_tracker")
        )
    ]


@pytest.fixture
def run(mini_par_path):
    cfg = parse_par(mini_par_path)
    return cfg, SnapshotTable(cfg.snap_list_path)


def test_readers_give_the_same_snapshots(run):
    cfg, table = run
    plain = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    procs = ld.SnapshotLoader(cfg, table, processes=2, min_stellar_mass=0)
    try:
        here = []
        own = procs._cached_load._load
        procs._cached_load._load = lambda s: here.append(s) or own(s)
        procs.get(table.count - 1)  # in-process, as the view's would be
        for f in procs.preload_all():
            f.result(timeout=120)
        assert here == [table.count - 1]  # every other one read by a reader
        assert procs._pool is not None
        # Nothing in flight: no memory held back from the cache.
        assert budget.reader_reserve() == 0 and procs._in_flight == 0
        assert procs._reader_need > 0  # measured from the readers
        for s in range(table.count):
            h0, g0 = plain._load(s)
            h1, g1 = procs._cached_load(s)
            for a in ("positions", "masses", "vmax", "rvir"):
                np.testing.assert_array_equal(getattr(h0, a), getattr(h1, a))
            for a in ("positions", "stellar_mass", "galaxy_id", "crowding"):
                np.testing.assert_array_equal(getattr(g0, a), getattr(g1, a))
            # A column read later still comes from the file.
            np.testing.assert_array_equal(g0.sfr, g1.sfr)
            assert procs.is_loaded(s)
    finally:
        procs.shutdown()
        plain.shutdown()
    assert budget.reader_reserve() == 0
    assert not _children()


def test_reader_count_fits_the_cap(monkeypatch):
    """At most one reader per core (less the view's), and no more than the
    memory beside drawing and loading the snapshot on screen could run."""
    from visage import system

    monkeypatch.setattr(system, "cpu_count", lambda: 16)
    budget.set_cap_gb(4)
    try:
        assert ld.reader_count(1024**3) == 0  # 1 GB snapshots: none fit
        small = ld.reader_count(50 * 1024**2)
        room = (
            budget.cap_bytes()
            - budget.OVERHEAD_BYTES
            - budget.draw_reserve()
            - budget.load_reserve()
        ) // ld.reader_need(50 * 1024**2)
        assert small == min(15, room) and small > 2  # not a third any more
    finally:
        budget.set_cap_gb(None)
    monkeypatch.setattr(system, "cpu_count", lambda: 2)
    assert ld.reader_count(0) == 1  # every core but the view's


def test_loads_start_only_with_memory_for_them(run, monkeypatch):
    """Background loads run side by side while the memory in use leaves
    room; when it doesn't, one at a time."""
    import threading

    cfg, table = run
    loader = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    loader._reader_need = 1024**3
    most = [0]
    gate = threading.Event()

    def busy():
        with loader._admit():
            most[0] = max(most[0], loader._in_flight)
            gate.wait(2)

    try:
        for used, want in ((0.1, 3), (budget.cap_gb() - 0.5, 1)):
            monkeypatch.setattr(
                budget, "used_bytes", lambda u=used: int(u * 1024**3)
            )
            most[0] = 0
            gate.clear()
            ts = [threading.Thread(target=busy) for _ in range(3)]
            for t in ts:
                t.start()
            time.sleep(0.6)
            gate.set()
            for t in ts:
                t.join()
            assert most[0] == want
        assert loader._in_flight == 0 and budget.reader_reserve() == 0
    finally:
        loader.shutdown()


def test_hd_opening_stops_the_readers(run):
    cfg, table = run
    procs = ld.SnapshotLoader(cfg, table, processes=2, min_stellar_mass=0)
    try:
        procs.get(table.count - 1)
        for f in procs.preload_all():
            f.result(timeout=120)
        assert procs._pool is not None
        budget.set_hd_open(True)
        try:
            ld.trim_caches()
            assert procs._pool is None and budget.reader_reserve() == 0
            assert not _children()
            assert procs._reader_pool() is None  # none while HD is open
        finally:
            budget.set_hd_open(False)
        assert procs._reader_pool() is not None  # back once it closes
    finally:
        procs.shutdown()
    assert budget.reader_reserve() == 0 and not _children()


def test_no_halo_tree_per_snapshot(run):
    """Snapshots carry no halo KD-tree (built only when the nearest halo
    is asked for), and a cached snapshot's size is just its arrays."""
    cfg, table = run
    loader = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    try:
        snap = table.count - 1
        halos, gals = loader.get(snap)
        assert loader._cached_load._sizes[snap] == ld.snapshot_bytes(
            (halos, gals)
        )
        assert not hasattr(loader, "_tree_cache")
    finally:
        loader.shutdown()


def test_preload_stops_at_what_the_cache_holds(run):
    """A box too big for memory preloads only what fits, nearest the
    snapshot on screen; one that fits preloads everything."""
    cfg, table = run
    loader = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    try:
        last = table.count - 1
        loader.get(last)
        size = loader._cached_load._sizes[last]
        snaps = list(range(table.count))
        assert loader._what_fits(snaps) == snaps  # all fit
        loader._cached_load._budget = int(2.5 * size)
        picked = loader._what_fits(snaps)
        assert picked == [last, last - 1]
        loader._last_served = (2, None)
        assert loader._what_fits(snaps) == [2, 3]  # nearest; later on a tie
    finally:
        loader.shutdown()


def test_memory_past_the_cap_evicts(run, monkeypatch):
    """With everything in use (as Slurm counts it) past the cap, the cache
    gives snapshots back, keeping the one just loaded."""
    cfg, table = run
    loader = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    try:
        for s in range(table.count):
            loader.get(s)
        held = len(loader._cached_load._items)
        assert held > 1
        monkeypatch.setattr(
            budget, "used_bytes", lambda: budget.cap_bytes() + 1
        )
        loader._cached_load.trim()
        assert len(loader._cached_load._items) == 1
    finally:
        loader.shutdown()


def test_a_preload_that_no_longer_fits_is_skipped(run):
    """Once the cache has no room left, a preload is skipped rather than
    loaded only to evict another; prefetching around the view still loads."""
    cfg, table = run
    loader = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    try:
        last = table.count - 1
        loader.get(last)
        size = loader._cached_load._sizes[last]
        loader._cached_load._budget = int(1.5 * size)
        assert loader._background_load(last - 1, preload=True) is None
        assert loader._cached_load.peek(last - 1) is None
        assert loader._background_load(last - 1) is not None  # prefetch
    finally:
        loader.shutdown()


def test_readers_start_no_workers_of_their_own(monkeypatch):
    """A reader process reads its rank files itself (no pool within a
    pool), with its share of the cores."""
    monkeypatch.setenv("VISAGE_RANK_READERS", "5")
    monkeypatch.setenv("VISAGE_CPUS", "16")
    import os

    from visage import procs

    # Not the watcher here: in this process it would end the test run.
    monkeypatch.setattr(procs, "watch_parent", lambda pid: None)
    ld._reader_init(os.getpid(), 4)
    assert os.environ["VISAGE_RANK_READERS"] == "0"
    assert os.environ["VISAGE_CPUS"] == "4"


def test_big_snapshots_get_a_fresh_reader_each(run, monkeypatch):
    """A reader that has loaded a big snapshot exits afterwards (its memory
    returned); small snapshots keep their readers.  The same snapshots
    either way."""
    cfg, table = run
    plain = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    monkeypatch.setattr(ld, "RECYCLE_SNAPSHOT_BYTES", 1)  # all "big"
    procs = ld.SnapshotLoader(cfg, table, processes=2, min_stellar_mass=0)
    try:
        procs.get(table.count - 1)
        for f in procs.preload_all():
            f.result(timeout=120)
        assert procs._pool._max_tasks_per_child == 1
        for s in range(table.count):
            h0, g0 = plain._load(s)
            h1, g1 = procs._cached_load(s)
            np.testing.assert_array_equal(g0.positions, g1.positions)
            np.testing.assert_array_equal(g0.crowding, g1.crowding)
    finally:
        procs.shutdown()
        plain.shutdown()
    assert not _children()
