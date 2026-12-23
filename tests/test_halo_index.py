"""The on-disk halo index gives exactly the haloes reading the trees did,
is rebuilt when the trees change, and is skipped when it can't be written."""

from __future__ import annotations

import os

import numpy as np

from visage.io import halo_index, hdf5_tree_reader
from visage.io import halo_reader as hr


def _kw(tree_dir, **over):
    kw = dict(
        tree_dir=tree_dir,
        tree_name="trees_063",
        first_file=0,
        last_file=0,
        mass_cut=1.0e10,
        hubble_h=0.73,
        n_jobs=1,
        box_size=62.5,
    )
    kw.update(over)
    return kw


def _same(a, b):
    for f in ("positions", "masses", "vmax", "rvir", "vvir"):
        np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_index_matches_reading_the_trees(mini_tree_path, tmp_path):
    kw = _kw(mini_tree_path.parent)
    for snap in range(64):
        hr.clear_cache()
        direct = hr.load_halo_snapshot(snap_num=snap, **kw)
        indexed = hr.load_halo_snapshot(
            snap_num=snap, index_dir=tmp_path, **kw
        )
        _same(direct, indexed)
    assert halo_index.index_path(tmp_path).is_file()


def test_gadget4_index_matches(tmp_path):
    from test_hdf5_tree_reader import _gadget4_trees

    trees = tmp_path / "trees"
    trees.mkdir()
    _gadget4_trees(trees / "trees.hdf5")
    kw = _kw(trees, tree_name="trees", mass_cut=0.0, hubble_h=0.678)
    for snap in (9, 10, 11):
        hdf5_tree_reader.clear_cache()
        direct = hr.load_halo_snapshot(snap_num=snap, **kw)
        indexed = hr.load_halo_snapshot(
            snap_num=snap, index_dir=tmp_path / "out", **kw
        )
        _same(direct, indexed)


def test_rebuilt_when_the_trees_change(mini_tree_path, tmp_path):
    import shutil

    trees = tmp_path / "trees"
    shutil.copytree(mini_tree_path.parent, trees)
    kw = _kw(trees)
    hr.load_halo_snapshot(snap_num=63, index_dir=tmp_path, **kw)
    path = halo_index.index_path(tmp_path)
    files = hr._resolve_tree_files(trees, "trees_063", 0, 0)
    assert halo_index.is_current(path, files, "")
    st = files[0].stat()
    os.utime(files[0], ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert not halo_index.is_current(path, files, "")
    hr.load_halo_snapshot(snap_num=63, index_dir=tmp_path, **kw)
    assert halo_index.is_current(path, files, "")


def test_unwritable_folder_reads_the_trees(mini_tree_path, tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the folder would go")
    kw = _kw(mini_tree_path.parent)
    hr.clear_cache()
    direct = hr.load_halo_snapshot(snap_num=63, **kw)
    got = hr.load_halo_snapshot(snap_num=63, index_dir=blocked, **kw)
    _same(direct, got)


def test_blocks_give_the_same_index(mini_tree_path, tmp_path, monkeypatch):
    files = hr._resolve_tree_files(mini_tree_path.parent, "trees_063", 0, 0)
    whole = halo_index._lhalo_binary_centrals(files[0])
    monkeypatch.setattr(halo_index, "_BLOCK_HALOS", 7)
    blocks = halo_index._lhalo_binary_centrals(files[0])
    assert whole.keys() == blocks.keys()
    for s in whole:
        for a, b in zip(whole[s][:3], blocks[s][:3], strict=True):
            np.testing.assert_array_equal(a, b)


def test_a_halo_of_exactly_n_particles_is_kept():
    pm = 0.0327  # micro-Uchuu's particle mass, 10^10 Msun/h
    mass = np.array([20 * pm, 19.9 * pm, 21 * pm], np.float32)
    msun = mass * 1.0e10 / 0.6774
    keep = hr.halo_keep(mass, msun, 20 * pm * 1.0e10 / 0.6774, 20 * pm)
    assert keep.tolist() == [True, False, True]
    # A fixed mass cut keeps its meaning: strictly above it.
    assert hr.halo_keep(mass, msun, float(msun[0])).tolist() == [
        False,
        False,
        True,
    ]


def test_index_command(mini_par_path, tmp_path):
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "visage",
            "--index",
            "--par",
            str(mini_par_path),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Halo index" in proc.stdout


def _files(mini_tree_path):
    return hr._resolve_tree_files(mini_tree_path.parent, "trees_063", 0, 0)


def test_a_second_job_waits_for_the_first(
    mini_tree_path, tmp_path, monkeypatch
):
    import threading
    import time

    monkeypatch.setattr(halo_index, "LOCK_POLL_S", 0.05)
    files = _files(mini_tree_path)
    path = tmp_path / "visage_index" / "haloes.hdf5"
    path.parent.mkdir()
    lock = halo_index._lock_path(path)
    lock.write_text("othernode:123\n")  # another job is building it

    def other_job_finishes():
        time.sleep(0.3)
        halo_index.build(path, files)
        lock.unlink()

    t = threading.Thread(target=other_job_finishes)
    t.start()
    said = []
    built = halo_index.build_once(path, files, on_wait=said.append)
    t.join()
    assert built is False  # it used the other job's index
    assert said == ["waiting for the halo index being built by othernode:123"]
    assert halo_index.is_current(path, files, "")


def test_a_stale_lock_is_taken_over(mini_tree_path, tmp_path):
    import os

    files = _files(mini_tree_path)
    path = tmp_path / "haloes.hdf5"
    lock = halo_index._lock_path(path)
    lock.write_text("deadnode:1\n")
    old = lock.stat().st_mtime - halo_index.LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    assert halo_index.build_once(path, files) is True
    assert not lock.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["haloes.hdf5"]


def test_a_lock_whose_process_ended_is_taken_over_at_once(
    mini_tree_path, tmp_path
):
    """A builder on this machine that was killed leaves its lock behind:
    the next one takes it over now, not after LOCK_STALE_S."""
    import socket
    import subprocess
    import sys

    gone = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    files = _files(mini_tree_path)
    path = tmp_path / "haloes.hdf5"
    lock = halo_index._lock_path(path)
    lock.write_text(f"{socket.gethostname()}:{int(gone.stdout)}\n")
    assert halo_index.build_once(path, files) is True
    assert not lock.exists()


def test_a_live_owners_lock_is_kept(tmp_path):
    import socket

    lock = tmp_path / "haloes.lock"
    lock.write_text(f"{socket.gethostname()}:{os.getpid()}\n")
    assert not halo_index._owner_gone(lock)
    lock.write_text("othernode:1\n")  # another node's: age decides
    assert not halo_index._owner_gone(lock)


def test_parallel_build_gives_the_same_index(mini_tree_path, tmp_path):
    """Tree files read by several processes give the index one process
    does, byte for byte, and leave no processes behind."""
    import h5py
    import psutil

    files = _files(mini_tree_path) * 4  # the same file four times
    one = halo_index.build(tmp_path / "one.hdf5", files, workers=1)
    many = halo_index.build(tmp_path / "many.hdf5", files, workers=3)
    with h5py.File(one) as a, h5py.File(many) as b:
        for k in ("pos", "mass", "vmax", "offsets", "mass_field"):
            np.testing.assert_array_equal(a[k][:], b[k][:])
        assert a.attrs["sources"] == b.attrs["sources"]
    left = [
        c.cmdline()
        for c in psutil.Process().children(recursive=True)
        # The session's own watchers (they end with it): ViSAGE's reaper
        # and multiprocessing's resource tracker.
        if not any(
            w in " ".join(c.cmdline())
            for w in ("visage._reaper", "resource_tracker")
        )
    ]
    assert not left


def test_workers_fit_the_memory_cap(monkeypatch):
    from visage import system
    from visage.utils import budget

    from visage.parallel import loader

    monkeypatch.setattr(system, "workers", lambda: 64)  # many cores
    monkeypatch.setattr(loader, "held_bytes", lambda: 0)  # nothing held
    budget.set_cap_gb(4)
    try:
        # 4 GB less the fixed 1 GB leaves room for five 0.6 GB readers.
        assert halo_index.build_workers(512) == 5
        assert halo_index.build_workers(2) == 2
    finally:
        budget.set_cap_gb(None)


def test_desktop_uses_at_most_four_cores(monkeypatch):
    """Everyone's computer stays cool: parallel work on a desktop takes at
    most four cores (one less on small machines); on HPC, the job's."""
    from visage import system
    from visage.utils import budget

    monkeypatch.delenv("VISAGE_CPUS", raising=False)
    monkeypatch.setattr(system, "cpu_count", lambda: 16)
    monkeypatch.setattr(budget, "hpc_mode", lambda: False)
    assert system.workers() == 4
    monkeypatch.setattr(system, "cpu_count", lambda: 3)
    assert system.workers() == 2
    monkeypatch.setattr(system, "cpu_count", lambda: 16)
    monkeypatch.setattr(budget, "hpc_mode", lambda: True)
    assert system.workers() == 16
