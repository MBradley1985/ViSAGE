"""A column's rank files read in parallel give exactly what reading them in
turn gives, and the reader processes end when asked."""

from __future__ import annotations

import h5py
import numpy as np
import psutil

from visage.io import rank_reads
from visage.io.galaxy_reader import read_rows
from visage.io.sage_files import open_snapshot


def _run(tmp_path, ranks=5):
    rng = np.random.default_rng(4)
    for r in range(ranks):
        n = int(rng.integers(50, 400))
        with h5py.File(tmp_path / f"model_{r}.hdf5", "w") as f:
            g = f.create_group("Snap_63")
            g["Mvir"] = rng.uniform(0, 10, n).astype(np.float32)
            g["Posx"] = rng.uniform(0, 62.5, n).astype(np.float32)
            g["SFHMassDisk"] = rng.uniform(0, 1, (n, 64)).astype(np.float32)
            f.create_group("Header")
    return tmp_path / "model_0.hdf5"


def _share_everything(monkeypatch):
    """Small test runs are shared out too, in small blocks."""
    monkeypatch.setattr(rank_reads, "MIN_VALUES", 0)
    monkeypatch.setattr(rank_reads, "MIN_BLOCK", 37)


def test_parallel_reads_match(tmp_path, monkeypatch):
    _share_everything(monkeypatch)
    first = _run(tmp_path)
    rows = np.random.default_rng(5).choice(1000, 300, replace=False)
    got = {}
    for n in ("0", "3"):
        monkeypatch.setenv("VISAGE_RANK_READERS", n)
        with open_snapshot(first, 63) as grp:
            k = min(len(grp["Mvir"]), 1000)
            sel = rows[rows < k]
            got[n] = (
                np.asarray(grp["Mvir"]),
                read_rows(grp["Posx"], sel),
                read_rows(grp["SFHMassDisk"], sel[::-1]),  # any order
            )
    for a, b in zip(got["0"], got["3"], strict=True):
        np.testing.assert_array_equal(a, b)
    rank_reads.stop()
    left = [
        c
        for c in psutil.Process().children(recursive=True)
        if not any(
            w in " ".join(c.cmdline())
            for w in ("visage._reaper", "resource_tracker")
        )
    ]
    assert not left


def test_small_reads_stay_here(tmp_path, monkeypatch):
    """Too little to read to be worth sharing out: read here."""
    monkeypatch.setenv("VISAGE_RANK_READERS", "3")
    first = _run(tmp_path, ranks=2)
    with open_snapshot(first, 63) as grp:
        assert rank_reads.whole(grp["Mvir"]._parts) is None


def test_several_columns_file_by_file(tmp_path, monkeypatch):
    """Columns read together, a rank file per worker, equal those read
    one at a time: whole, and at rows in any order."""
    _share_everything(monkeypatch)
    first = _run(tmp_path, ranks=6)
    rows = np.random.default_rng(6).permutation(900)[:400]
    names = ["Mvir", "Posx", "SFHMassDisk"]
    got = {}
    for n in ("0", "3"):
        monkeypatch.setenv("VISAGE_RANK_READERS", n)
        with open_snapshot(first, 63) as grp:
            sel = rows[rows < len(grp["Mvir"])]
            got[n] = (grp.read(names), grp.read(names, sel), sel)
    rank_reads.stop()
    w0, r0, sel = got["0"]
    w3, r3, _ = got["3"]
    for name in names:
        np.testing.assert_array_equal(w0[name], w3[name])
        np.testing.assert_array_equal(r0[name], r3[name])
        np.testing.assert_array_equal(r3[name], w0[name][sel])


def test_a_single_file_is_read_in_blocks(tmp_path, monkeypatch):
    """A run written to one file is shared out a block of rows per job:
    the same values as reading it here."""
    from visage.io.galaxy_reader import _read_columns, read_rows

    _share_everything(monkeypatch)
    monkeypatch.setattr(rank_reads, "on_shared_filesystem", lambda p: True)
    first = _run(tmp_path, ranks=1)
    names = ["Mvir", "Posx", "SFHMassDisk"]
    monkeypatch.setenv("VISAGE_RANK_READERS", "3")
    seen = []
    real = rank_reads.read
    monkeypatch.setattr(
        rank_reads, "read", lambda *a, **k: seen.append(1) or real(*a, **k)
    )
    try:
        with open_snapshot(first, 63) as grp:
            n = len(grp["Mvir"])
            sel = np.random.default_rng(2).permutation(n)[: n // 2]
            whole = _read_columns(grp, names)
            picked = _read_columns(grp, names, sel)
            one = read_rows(grp["Posx"], sel)
            for name in names:
                np.testing.assert_array_equal(
                    whole[name], np.asarray(grp[name])
                )
                np.testing.assert_array_equal(
                    picked[name], np.asarray(grp[name])[sel]
                )
            np.testing.assert_array_equal(one, np.asarray(grp["Posx"])[sel])
    finally:
        rank_reads.stop()
    assert seen  # shared out, not read here


def test_a_local_single_file_is_read_here(tmp_path, monkeypatch):
    """One file on a local disk reads faster in-process than shared out."""
    _share_everything(monkeypatch)
    monkeypatch.setenv("VISAGE_RANK_READERS", "3")
    monkeypatch.setattr(rank_reads, "on_shared_filesystem", lambda p: False)
    first = _run(tmp_path, ranks=1)
    with open_snapshot(first, 63) as grp:
        assert rank_reads.whole([grp["Mvir"]]) is None
    assert rank_reads.pool_size() == 0  # no workers started for it


def test_which_filesystem():
    mounts = [
        "/dev/sda1 / ext4 rw 0 0",
        "10.0.0.1@o2ib:/fred /fred lustre rw 0 0",
        "tmpfs /tmp tmpfs rw 0 0",
    ]
    kind = rank_reads.mount_kind
    assert kind("/fred/oz004/run", mounts) == "lustre"
    assert kind("/home/me", mounts) == "ext4"
    assert kind("/tmp/x", mounts) == "tmpfs"
    assert kind("/fredx/a", mounts) == "ext4"  # not inside /fred


def test_no_pool_when_workers_cannot_load_the_main_script(monkeypatch):
    """Python fed on stdin (`python - <<EOF` in a job script): spawned
    workers can't load '<stdin>', so the files are read serially."""
    import sys
    import types

    from visage.io import rank_reads as rr

    fake = types.ModuleType("__main__")
    fake.__file__ = "<stdin>"
    monkeypatch.setitem(sys.modules, "__main__", fake)
    assert not rr._spawn_ok()
    assert rr._pool() is None
