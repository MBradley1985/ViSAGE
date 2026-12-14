"""visage --prepare: every snapshot's crowding worked out once and used by
loading, the same as working it out while loading."""

from __future__ import annotations

import re
import shutil

import numpy as np

from visage.io import galaxy_cache
from visage.io.par_reader import parse_par
from visage.io.sage_files import written_snapshots
from visage.io.snapshot_table import SnapshotTable
from visage.parallel import loader as ld


def _own_run(mini_par_path, tmp_path):
    """The mini run copied, with a .par pointing at the copy."""
    cfg = parse_par(mini_par_path)
    out = tmp_path / "out"
    shutil.copytree(cfg.hdf5_path.parent, out)
    par = tmp_path / "run.par"
    par.write_text(
        re.sub(
            r"^OutputDir\s+.*$",
            f"OutputDir           {out}",
            mini_par_path.read_text(),
            flags=re.M,
        )
    )
    return par


def test_prepared_crowding_is_used_and_the_same(
    mini_par_path, tmp_path, monkeypatch
):
    from visage import prepare as prep
    from visage.bench import _cuts

    par = _own_run(mini_par_path, tmp_path)
    cfg = parse_par(par)
    table = SnapshotTable(cfg.snap_list_path)
    snaps = written_snapshots(cfg.hdf5_path)
    galaxy_cache.build(cfg.hdf5_path, snaps)

    plain = ld.SnapshotLoader(cfg, table, processes=0, **_cuts())
    want = {s: plain._load(s)[1].crowding for s in snaps}
    plain.shutdown()

    summary = prep.prepare(str(par), progress=lambda m: None)
    assert summary["prepared"] >= 1 and summary["workers"] >= 1
    assert prep.prepare(str(par), progress=lambda m: None)["prepared"] == 0

    # Loading now reads it instead of working it out.
    called = []
    real = ld.glow_crowding
    monkeypatch.setattr(
        ld, "glow_crowding", lambda *a, **k: called.append(1) or real(*a, **k)
    )
    after = ld.SnapshotLoader(cfg, table, processes=0, **_cuts())
    for s in snaps:
        got = after._load(s)[1].crowding
        if want[s] is not None and len(want[s]):
            np.testing.assert_array_equal(got, want[s])
    after.shutdown()
    assert not called

    # Other cuts: not used, worked out as before.
    other = ld.SnapshotLoader(cfg, table, processes=0, min_particles=50)
    other._load(snaps[-1])
    other.shutdown()
    assert called


def test_workers_fit_the_memory():
    from visage.prepare import workers_for

    gb = 1024**3
    # OzSTAR, miniUchuu: ~38 M rows a snapshot, 2.31 GB a worker measured;
    # all 16 fit in 54 GB.
    assert workers_for(38_000_000, 16, 54 * gb) == 16
    assert workers_for(300_000, 16, 54 * gb) == 16
    assert workers_for(38_000_000, 16, 20 * gb) == 7
    assert workers_for(38_000_000, 16, 2 * gb) == 1


def test_prepare_exits_when_done(mini_par_path, tmp_path):
    """visage --prepare on a run with nothing built yet finishes and exits
    by itself (it once waited forever at exit for a worker its pool had
    just started)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    par = _own_run(mini_par_path, tmp_path)
    repo = Path(__file__).resolve().parents[1]
    p = subprocess.run(
        [sys.executable, "-m", "visage", "--prepare", "--par", str(par)],
        env={**os.environ, "PYTHONPATH": str(repo), "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    assert "Prepared" in p.stdout
