"""visage --bench: the stage-by-stage load timings, and the loader steps
it times being the ones the viewer runs."""

from __future__ import annotations


def test_reads_times_sampled_snapshots(mini_par_path):
    """A few snapshots spread through the run are timed (a big box takes
    minutes, not hours); the totals are interpolated between them."""
    import numpy as np

    from visage.bench import SAMPLED_SNAPSHOTS, _reads, _sampled

    from visage.io.par_reader import parse_par
    from visage.io.sage_files import written_snapshots

    out = _reads(str(mini_par_path), n_jobs=1)
    snaps = out["snapshots"]
    count = out["snapshot_count"]
    written = written_snapshots(parse_par(mini_par_path).hdf5_path)
    assert out["written_snapshots"] == len(written)
    assert len(snaps) == min(SAMPLED_SNAPSHOTS, len(written))
    assert [s["snap"] for s in snaps] == _sampled(count, written)
    assert snaps[0]["snap"] == written[-1]  # the last first, as the preload
    assert snaps[-1]["snap"] == written[0]
    for s in snaps:
        for key in ("galaxies_s", "halos_s", "derive_s"):
            assert s[key] >= 0.0
    assert out["galaxies_z0"] == snaps[0]["galaxies"]
    order = sorted(snaps, key=lambda s: s["snap"])
    want = np.interp(
        np.array(written),
        [s["snap"] for s in order],
        [s["galaxies"] for s in order],
    ).sum()
    assert out["galaxies_all"] == int(round(want))
    assert out["compression"] == "none"
    assert out["galaxy_bytes"] > 0 and out["peak_rss_gb"] > 0


def test_sampled_snapshots_cover_the_run():
    from visage.bench import _sampled

    assert _sampled(5) == [4, 3, 2, 1, 0]
    picks = _sampled(100)
    assert len(picks) == 8 and picks[0] == 99 and picks[-1] == 0
    assert picks == sorted(set(picks), reverse=True)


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


def test_samples_only_the_snapshots_the_run_wrote():
    from visage.bench import _sampled

    written = [16, 18, 20, 23, 27, 32, 37, 63]  # NumOutputs 8 of 64
    assert _sampled(64, written) == written[::-1]
    many = list(range(0, 64, 2))
    picks = _sampled(64, many)
    assert len(picks) == 8 and set(picks) <= set(many) and picks[0] == 62
