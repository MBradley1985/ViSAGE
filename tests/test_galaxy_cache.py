"""The galaxy snapshot cache gives the same snapshots as the run's files,
and is used only while it matches them."""

from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

from visage.io import galaxy_cache, galaxy_reader
from visage.io.par_reader import parse_par
from visage.io.sage_files import written_snapshots
from visage.io.snapshot_table import SnapshotTable


@pytest.fixture
def run(mini_par_path, tmp_path):
    """A copy of the mini run (so its cache folder is the test's own)."""
    cfg = parse_par(mini_par_path)
    out = tmp_path / "out"
    shutil.copytree(
        cfg.hdf5_path.parent,
        out,
        ignore=shutil.ignore_patterns("visage_index"),
    )
    first = out / cfg.hdf5_path.name
    return cfg, SnapshotTable(cfg.snap_list_path), first


def _load(cfg, table, first, snap):
    return galaxy_reader.load_galaxy_snapshot(
        first,
        snap,
        0.0,
        hubble_h=cfg.hubble_h,
        scale_factors=table.scale_factors,
        omega_m=cfg.omega,
        omega_l=cfg.omega_lambda,
        min_particles=20,
        particle_mass=cfg.part_mass,
    )


FIELDS = (
    "positions",
    "stellar_mass",
    "mvir",
    "rvir",
    "gal_type",
    "galaxy_id",
    "central_id",
    "sage_indices",
)


def test_cache_gives_the_same_snapshots(run):
    cfg, table, first = run
    snaps = written_snapshots(first)
    before = {s: _load(cfg, table, first, s) for s in snaps}
    assert galaxy_cache.build(first, snaps) > 0
    assert galaxy_cache.build(first, snaps) == 0  # all current now
    for s in snaps:
        with galaxy_cache.open_cached(first, s) as c:
            assert c is not None
        after = _load(cfg, table, first, s)
        assert after.count == before[s].count
        for f in FIELDS:
            np.testing.assert_array_equal(
                np.asarray(getattr(after, f)),
                np.asarray(getattr(before[s], f)),
            )


def test_a_changed_run_is_read_from_its_files(run):
    cfg, table, first = run
    snaps = written_snapshots(first)
    galaxy_cache.build(first, snaps)
    # Spoil a cache file's values: still used while the run is unchanged...
    import h5py

    path = galaxy_cache.cache_dir(first) / first.name
    with h5py.File(path, "r+") as f:
        f[f"Snap_{snaps[-1]}/Posx"][...] = -1.0
    galaxy_cache._SOURCES.clear()
    assert (
        np.asarray(_load(cfg, table, first, snaps[-1]).positions)[:, 0] == -1
    ).all()
    # ...but not once the run's files change.
    st = os.stat(first)
    os.utime(first, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    galaxy_cache._SOURCES.clear()
    with galaxy_cache.open_cached(first, snaps[-1]) as c:
        assert c is None
    assert (
        np.asarray(_load(cfg, table, first, snaps[-1]).positions)[:, 0] != -1
    ).any()


def test_drawn_columns_come_from_the_cache(run):
    """What drawing reads after loading (the gas) is read from the cache
    file too, while it matches the run; from the run's files once not."""
    import h5py

    cfg, table, first = run
    snap = written_snapshots(first)[-1]
    raw = np.asarray(_load(cfg, table, first, snap).cold_gas)
    galaxy_cache.build(first, [snap])
    path = galaxy_cache.cache_dir(first) / first.name
    with h5py.File(path, "r+") as f:
        f[f"Snap_{snap}/ColdGas"][
            ...
        ] = 7.0  # spoiled: shows where it was read
    galaxy_cache._SOURCES.clear()
    cached = np.asarray(_load(cfg, table, first, snap).cold_gas)
    np.testing.assert_allclose(cached, 7.0e10 / cfg.hubble_h, rtol=1e-6)
    st = os.stat(first)
    os.utime(first, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    galaxy_cache._SOURCES.clear()
    np.testing.assert_array_equal(
        np.asarray(_load(cfg, table, first, snap).cold_gas), raw
    )


def test_parallel_build_writes_the_same_files(run, tmp_path):
    cfg, table, first = run
    snaps = written_snapshots(first)
    assert galaxy_cache.build(first, snaps, workers=1) > 0
    one = {s: _load(cfg, table, first, s) for s in snaps}
    shutil.rmtree(galaxy_cache.cache_dir(first))
    assert galaxy_cache.build(first, snaps, workers=2) > 0
    for s in snaps:
        two = _load(cfg, table, first, s)
        for f in FIELDS:
            assert np.array_equal(getattr(one[s], f), getattr(two, f))
