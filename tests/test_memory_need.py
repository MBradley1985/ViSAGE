"""A model too big for the memory cap is refused with what it needs; the
budget sets aside drawing and loading the biggest snapshot."""

from __future__ import annotations

import pytest

from visage.io.par_reader import parse_par
from visage.io.snapshot_table import SnapshotTable
from visage.parallel import loader as ld
from visage.utils import budget


def test_estimate_counts_what_loading_keeps(mini_par_path):
    cfg = parse_par(mini_par_path)
    table = SnapshotTable(cfg.snap_list_path)
    L = ld.SnapshotLoader(cfg, table, min_particles=20, min_stellar_mass=0.0)
    try:
        n = table.count
        loaded = []
        for snap in {n - 1, (3 * n) // 4, n // 2}:
            h, g = L._load(snap)
            loaded.append(h.count + g.count)
        assert ld.biggest_snapshot_points(L) == max(loaded)
    finally:
        L.shutdown()


def test_reserves_follow_the_biggest_snapshot():
    budget.set_cap_gb(16)
    try:
        before = budget.cache_bytes()
        points = 10_000_000
        held = budget.BYTES_PER_OBJECT * points
        budget.note_snapshot(held, points)
        # What is drawn of it (a Mac draws a sample: its graphics memory
        # counts).
        drawn = min(points, budget.drawable_points())
        draw = budget.draw_bytes_per_point() * drawn
        load = int((budget.LOAD_PEAK_FACTOR - 1) * held)
        extra = draw - budget.DRAW_RESERVE_BYTES
        assert before - budget.cache_bytes() == extra + load
        budget.note_snapshot(10, 10)  # smaller ones don't lower it
        assert budget.draw_reserve() == draw
    finally:
        budget.set_cap_gb(None)


def test_need_for_a_big_box(monkeypatch):
    # miniUchuu's biggest snapshot: ~4.7e7 galaxies and haloes (with the
    # halo KD-trees counted, ~15-16 GB) on a Linux node with room to draw
    # it all.
    monkeypatch.setattr(budget, "draw_bytes_per_point", lambda: 64)
    gb = budget.need_bytes(46_879_749, 64 * budget.GB) / budget.GB
    assert 14.0 < gb < 17.0
    assert budget.need_bytes(0) == (
        budget.OVERHEAD_BYTES + budget.DRAW_RESERVE_BYTES
    )


def test_a_model_over_the_cap_is_refused(mini_par_path):
    import pyvista as pv

    from visage.scene.model import Model

    budget.set_cap_gb(0.5)  # less than the program itself needs
    pl = pv.Plotter(off_screen=True)
    try:
        with pytest.raises(budget.TooBig) as err:
            Model(mini_par_path, pl, dict(min_particles=20))
        assert err.value.need_gb > 0.5
        assert "--memory-gb" in str(err.value)
    finally:
        budget.set_cap_gb(None)
        pl.close()


def test_estimate_is_the_same_from_the_galaxy_cache(mini_par_path, tmp_path):
    import shutil

    from visage.io import galaxy_cache
    from visage.io.sage_files import written_snapshots

    cfg = parse_par(mini_par_path)
    out = tmp_path / "out"
    shutil.copytree(
        cfg.hdf5_path.parent,
        out,
        ignore=shutil.ignore_patterns("visage_index"),
    )
    cfg.output_dir = out
    table = SnapshotTable(cfg.snap_list_path)
    L = ld.SnapshotLoader(cfg, table, min_particles=20, min_stellar_mass=0.0)
    try:
        before = ld.biggest_snapshot_points(L)
        assert galaxy_cache.build(
            cfg.hdf5_path, written_snapshots(cfg.hdf5_path)
        )
        snap = written_snapshots(cfg.hdf5_path)[-1]
        with galaxy_cache.open_cached(cfg.hdf5_path, snap) as cached:
            assert cached is not None and "Mvir" in cached
        assert ld.biggest_snapshot_points(L) == before
    finally:
        L.shutdown()
