"""Background snapshot loads in reader processes: the same snapshots as
reading in-process, their memory counted against the cap, and nothing left
running once the loader is shut down."""

from __future__ import annotations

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
        assert budget.reader_reserve() > 0
        for s in range(table.count):
            h0, g0 = plain._load(s)
            h1, g1 = procs._cached_load(s)
            for a in ("positions", "masses", "vmax", "rvir"):
                np.testing.assert_array_equal(getattr(h0, a), getattr(h1, a))
            for a in ("positions", "stellar_mass", "galaxy_id", "crowding"):
                np.testing.assert_array_equal(getattr(g0, a), getattr(g1, a))
            # A column read later still comes from the file.
            np.testing.assert_array_equal(g0.sfr, g1.sfr)
            assert (procs.get_tree(s) is None) == (len(h1.positions) == 0)
    finally:
        procs.shutdown()
        plain.shutdown()
    assert budget.reader_reserve() == 0
    assert not _children()


def test_reader_count_fits_the_cap(monkeypatch):
    from visage import system

    monkeypatch.setattr(system, "cpu_count", lambda: 16)
    budget.set_cap_gb(4)
    try:
        # 2.5 GB for snapshots; a third of it for readers of ~1 GB
        # snapshots (each peaks at 3.5 snapshots and hands one over) fits
        # none, of 50 MB ones 2.
        assert ld.reader_count(1024**3) == 0
        assert ld.reader_count(50 * 1024**2) == 2
    finally:
        budget.set_cap_gb(None)
    monkeypatch.setattr(system, "cpu_count", lambda: 2)
    assert ld.reader_count(0) == 1  # every core but the view's


def test_hd_opening_stops_the_readers(run):
    cfg, table = run
    procs = ld.SnapshotLoader(cfg, table, processes=2, min_stellar_mass=0)
    try:
        procs.get(table.count - 1)
        for f in procs.preload_all():
            f.result(timeout=120)
        assert procs._pool is not None and budget.reader_reserve() > 0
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


def test_a_cached_snapshot_counts_its_halo_tree(run):
    """The halo KD-tree a cached snapshot keeps (32 bytes a halo) is part
    of its size: uncounted, a big box's cache ran past the memory cap."""
    cfg, table = run
    loader = ld.SnapshotLoader(cfg, table, processes=0, min_stellar_mass=0)
    try:
        snap = table.count - 1
        halos, gals = loader.get(snap)
        held = loader._cached_load._sizes[snap]
        want = ld.snapshot_bytes((halos, gals)) + ld.tree_bytes(
            loader.get_tree(snap)
        )
        assert held == want
        if halos.count:
            assert ld.tree_bytes(loader.get_tree(snap)) == 32 * halos.count
    finally:
        loader.shutdown()
