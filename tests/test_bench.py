"""visage --bench: the stage-by-stage load timings, and the loader steps
it times being the ones the viewer runs."""

from __future__ import annotations


def test_reads_times_every_snapshot(mini_par_path):
    from visage.bench import _reads

    out = _reads(str(mini_par_path), n_jobs=1)
    snaps = out["snapshots"]
    assert len(snaps) >= 1
    assert snaps[0]["snap"] == max(s["snap"] for s in snaps)  # z = 0 first
    for s in snaps:
        for key in ("galaxies_s", "halos_s", "derive_s"):
            assert s[key] >= 0.0
    assert out["galaxies_z0"] == snaps[0]["galaxies"]
    assert out["galaxies_all"] == sum(s["galaxies"] for s in snaps)
    assert out["compression"] == "none"
    assert out["galaxy_bytes"] > 0 and out["peak_rss_gb"] > 0


def test_loader_steps_make_what_get_returns(mini_par_path):
    from visage.bench import _loader

    _, table, loader = _loader(str(mini_par_path), n_jobs=1)
    snap = table.count - 1
    halos, gals = loader.get(snap)
    assert gals.crowding is not None
    if halos.count:
        assert loader.get_tree(snap) is not None
    loader.shutdown()


def test_cli_bench_flags():
    from visage.cli import build_parser

    args = build_parser().parse_args(
        ["--bench", "--par", "x.par", "--bench-parts", "reads,app"]
    )
    assert args.bench and args.bench_parts == "reads,app"


def test_cli_bench_needs_a_par():
    # In a child process: visage.cli.main ends its process a few seconds
    # after returning (procs.exit_after), which would take a test worker
    # down with it.
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, "-m", "visage", "--bench"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 2
    assert "--bench needs --par" in proc.stderr
