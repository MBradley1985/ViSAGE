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


def test_parallel_reads_match(tmp_path, monkeypatch):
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


def test_few_rank_files_read_in_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("VISAGE_RANK_READERS", "3")
    first = _run(tmp_path, ranks=2)  # fewer than MIN_PARTS
    with open_snapshot(first, 63) as grp:
        assert rank_reads.whole(grp["Mvir"]._parts) is None


def test_several_columns_file_by_file(tmp_path, monkeypatch):
    """Columns read together, a rank file per worker, equal those read
    one at a time: whole, and at rows in any order."""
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
