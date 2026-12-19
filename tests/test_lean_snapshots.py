"""Lean galaxy snapshots (the memory cap): a snapshot holds only the view's
columns, reads the rest when first used, and gives back what it read."""

from __future__ import annotations

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from visage.io import galaxy_reader as gr

N_RANK = (700, 500)  # galaxies per rank file
H = 0.7


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Two gzip-compressed rank files of one snapshot, with an extra field
    and SFH arrays, as SAGE26 writes them with CompressOutputOn."""
    d = tmp_path_factory.mktemp("lean")
    rng = np.random.default_rng(7)
    for rank, n in enumerate(N_RANK):
        with h5py.File(d / f"model_{rank}.hdf5", "w") as f:
            f.create_group("Header/Misc").attrs["num_cores"] = len(N_RANK)
            g = f.create_group("Snap_10")
            kw = dict(compression="gzip", shuffle=True, chunks=(64,))

            def put(name, data, g=g, kw=kw, **extra):
                g.create_dataset(name, data=data, **{**kw, **extra})

            for axis in "xyz":
                put(f"Pos{axis}", rng.uniform(0, 50, n).astype(np.float32))
            put("StellarMass", rng.uniform(0.001, 1.0, n).astype(np.float32))
            put("Mvir", rng.uniform(0.1, 10.0, n).astype(np.float32))
            put("Type", rng.integers(0, 2, n).astype(np.int32))
            put("ColdGas", rng.uniform(0.0, 0.5, n).astype(np.float32))
            put("SfrDisk", rng.uniform(0.0, 1.0, n).astype(np.float32))
            put("SfrBulge", rng.uniform(0.0, 0.1, n).astype(np.float32))
            put("GalaxyIndex", np.arange(n, dtype=np.int64) + 10_000 * rank)
            put("NewField", rng.normal(size=n).astype(np.float32))
            for part in ("Disk", "Bulge"):
                put(
                    f"SFHMass{part}",
                    rng.uniform(0, 1, (n, 11)).astype(np.float32),
                    chunks=(64, 11),
                )
    return d / "model_0.hdf5"


def _load(path):
    return gr.load_galaxy_snapshot(
        path,
        10,
        min_stellar_mass=0.0,
        hubble_h=H,
        scale_factors=np.linspace(0.1, 1.0, 11),
        omega_m=0.3,
        omega_l=0.7,
    )


def _raw(path, name):
    parts = []
    for rank in range(len(N_RANK)):
        with h5py.File(path.with_name(f"model_{rank}.hdf5")) as f:
            parts.append(f["Snap_10"][name][:])
    return np.concatenate(parts)


def test_holds_only_the_view_columns(run):
    g = _load(run)
    assert g.is_lean and g.count == sum(N_RANK)
    assert g.loaded_columns() == []
    for name in gr.LAZY_COLUMNS:
        assert name not in vars(g)


def test_columns_read_on_use_match_the_file(run):
    g = _load(run)
    rows = g.sage_indices
    np.testing.assert_array_equal(
        g.cold_gas, _raw(run, "ColdGas")[rows] * np.float32(1e10 / H)
    )
    sfr = (_raw(run, "SfrDisk") + _raw(run, "SfrBulge"))[rows]
    np.testing.assert_array_equal(g.sfr, sfr.astype(np.float32))
    np.testing.assert_array_equal(g.ssfr, g.sfr / g.stellar_mass)
    np.testing.assert_array_equal(
        g.extra["NewField"], _raw(run, "NewField")[rows]
    )
    assert g.mean_age.shape == (g.count,) and np.all(g.mean_age > 0)
    assert np.all(g.bh_mass == 0)  # not in the file: zeros, as before
    assert set(g.loaded_columns()) >= {"cold_gas", "sfr", "extra[NewField]"}


def test_read_rows_in_small_blocks_any_order(run, monkeypatch):
    monkeypatch.setattr(gr, "_BLOCK_BYTES", 256)
    monkeypatch.setattr(gr, "_SPARSE_ROWS", 0)
    full = _raw(run, "ColdGas")
    rows = np.random.default_rng(3).permutation(len(full))[:900]
    from visage.io.sage_files import open_snapshot

    with open_snapshot(run, 10) as grp:
        np.testing.assert_array_equal(
            gr.read_rows(grp["ColdGas"], rows), full[rows]
        )
        sfh = gr.read_rows(grp["SFHMassDisk"], rows)
    np.testing.assert_array_equal(sfh, _raw(run, "SFHMassDisk")[rows])


def test_drop_columns_gives_back_and_reads_again(run):
    g = _load(run)
    first = g.cold_gas.copy()
    _ = g.extra["NewField"]
    assert g.drop_columns() == first.nbytes + g.count * 4
    assert g.loaded_columns() == []
    np.testing.assert_array_equal(g.cold_gas, first)


def test_transient_reads_are_not_kept(run):
    g = _load(run)
    counted = []
    g.set_on_load(counted.append)
    held = g.cold_gas
    with g.transient():
        _ = g.sfr
        _ = g.extra["NewField"]
        _ = g.cold_gas
    assert g.loaded_columns() == ["cold_gas"]
    assert g.cold_gas is held
    assert sum(counted) == held.nbytes  # what was read, less what went back


def test_one_galaxy_without_holding_columns(run):
    g = _load(run)
    full = _load(run)
    for i in (0, 650, g.count - 1):
        one = g.row(i)
        assert one.count == 1
        assert one.cold_gas[0] == full.cold_gas[i]
        assert g.value("ssfr", i) == full.ssfr[i]
        assert g.value("NewField", i) == full.extra["NewField"][i]
        assert g.value("mean_age", i) == full.mean_age[i]
    assert g.loaded_columns() == []


def test_subset_reads_through_its_parent(run):
    g = _load(run)
    mask = g.stellar_mass > np.median(g.stellar_mass)
    part = g.subset(mask)
    assert part.count == int(mask.sum()) and part.loaded_columns() == []
    np.testing.assert_array_equal(part.cold_gas, g.cold_gas[mask])
    np.testing.assert_array_equal(
        part.extra["NewField"], g.extra["NewField"][mask]
    )
    assert "cold_gas" in g.loaded_columns()  # read once, into the parent


def test_untouched_filters_read_nothing(run):
    from visage.utils.filters import galaxy_mask

    g = _load(run)
    full = (0.0, 14.0)
    state = SimpleNamespace(
        filter_gal_smass=full,
        filter_gal_sfr=(-6.0, 5.0),
        filter_gal_ssfr=(-14.0, 0.0),
        filter_gal_coldgas=full,
        filter_gal_bulge=full,
        filter_gal_bt=(0.0, 1.0),
        filter_gal_type="all",
        filter_gal_age=(0.0, 14.0),
        extra_halo_filters=[],
        extra_gal_filters=[],
    )
    fields = {"mean_age": True}
    assert galaxy_mask(g, fields, state).all()
    assert g.loaded_columns() == []


def test_cache_drops_old_snapshots_to_stay_in_budget(monkeypatch):
    from visage.parallel import loader as ld

    class Snap:
        def __init__(self, n):
            self.a = np.zeros(n, np.uint8)

    monkeypatch.setattr(ld, "snapshot_bytes", lambda e: e[0].a.nbytes)
    cache = ld._SnapshotCache(1000, lambda s: (Snap(400),))
    for s in range(3):
        cache.get(s)
    assert cache.peek(0) is None and cache.peek(2) is not None
    cache.grow(2, 900)  # a column read into snapshot 2
    assert cache.peek(1) is None and cache.peek(2) is not None
    cache.grow(2, -900)  # given back
    assert cache.nbytes == 400


def test_memory_cap_setting(monkeypatch):
    from visage.utils import budget

    monkeypatch.delenv("VISAGE_MEMORY_GB", raising=False)
    budget.set_cap_gb(None)
    assert budget.cap_gb() == budget.DEFAULT_GB == 4.0
    monkeypatch.setenv("VISAGE_MEMORY_GB", "8")
    assert budget.cap_gb() == 8.0
    budget.set_cap_gb(2)
    try:
        assert budget.cap_gb() == 2.0
        assert budget.cache_bytes() == max(
            budget.MIN_CACHE_BYTES,
            2 * budget.GB - budget.OVERHEAD_BYTES - budget.DRAW_RESERVE_BYTES,
        )
    finally:
        budget.set_cap_gb(None)
    assert budget.used_bytes() > 0


def test_hd_gets_what_the_cap_leaves(monkeypatch):
    from visage.hd import settings
    from visage.parallel import loader as ld
    from visage.utils import budget

    s = dict(settings.PRESETS["crazy"])
    monkeypatch.setattr(ld, "held_bytes", lambda: 0)
    budget.set_cap_gb(8)
    try:
        assert settings.effective_mb(s) == s["memory_mb"]  # room: as set
        budget.set_cap_gb(4)
        room = (
            budget.cap_bytes()
            - budget.OVERHEAD_BYTES
            - budget.DRAW_RESERVE_BYTES
        ) // 1024**2
        assert settings.effective_mb(s) == min(s["memory_mb"], room)
        monkeypatch.setattr(ld, "held_bytes", lambda: 1024**3)
        assert settings.effective_mb(s) == min(s["memory_mb"], room - 1024)
        models, cache = settings.split(s)
        assert models + cache == settings.effective_mb(s) - settings.SETUP_MB
    finally:
        budget.set_cap_gb(None)


def test_hd_open_shrinks_the_snapshot_caches(monkeypatch):
    from visage.parallel import loader as ld
    from visage.utils import budget

    class Snap:
        def __init__(self, n):
            self.a = np.zeros(n, np.uint8)

    monkeypatch.setattr(ld, "snapshot_bytes", lambda e: e[0].a.nbytes)
    cache = ld._SnapshotCache(10**10, lambda s: (Snap(200 * 1024**2),))
    for s in range(3):
        cache.get(s)
    assert len(cache._items) == 3
    budget.set_hd_open(True)
    try:
        ld.trim_caches()
        assert list(cache._items) == [2]  # only the snapshot in use
    finally:
        budget.set_hd_open(False)


def test_hpc_mode_budget(monkeypatch):
    from visage import system
    from visage.utils import budget

    budget.set_cap_gb(None)
    for k in ("VISAGE_MEMORY_GB", "VISAGE_HPC", "SLURM_JOB_ID"):
        monkeypatch.delenv(k, raising=False)
    for k in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(system, "total_memory_bytes", lambda: 512 * 1024**3)
    assert not budget.hpc_mode() and budget.cap_gb() == 4.0
    monkeypatch.setenv("SLURM_JOB_ID", "123")  # inside a Slurm job
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(64 * 1024))  # --mem=64G
    # What the job asked for is used (less a margin), past the old 20 GB.
    assert budget.hpc_mode() and budget.cap_gb() == round(0.85 * 64, 1)
    monkeypatch.setenv("SLURM_MEM_PER_NODE", str(8 * 1024))  # --mem=8G
    assert budget.cap_gb() == round(0.85 * 8, 1)
    monkeypatch.setenv("VISAGE_MEMORY_GB", "12")  # asked for: wins
    assert budget.cap_gb() == 12.0
    monkeypatch.delenv("SLURM_JOB_ID")
    monkeypatch.delenv("SLURM_MEM_PER_NODE")
    monkeypatch.delenv("VISAGE_MEMORY_GB")
    monkeypatch.setenv("VISAGE_HPC", "1")  # --hpc outside Slurm: 20 GB
    assert budget.hpc_mode() and budget.cap_gb() == 20.0
    monkeypatch.setattr(system, "total_memory_bytes", lambda: 16 * 1024**3)
    assert budget.cap_gb() == round(0.85 * 16, 1)  # within the RAM
