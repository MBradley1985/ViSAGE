"""The validation report: every check a run can make, in one PDF (the run's
provenance on its first page) and one JSON of the numbers."""

from __future__ import annotations

import os

import json
import time
from pathlib import Path

import numpy as np

from visage.validate.checks import CHECKS, Run, box_note


def cone_run(path: str | Path) -> Run:
    """A Run over a lightcone file."""
    from visage.plots.catalogue import cone_area, cone_reader

    read = cone_reader(path)
    ra, dec = np.asarray(read("ra")), np.asarray(read("dec"))
    area = cone_area(ra, dec) * (180.0 / np.pi) ** 2 if len(ra) else 0.0
    run = Run(cone=read, cone_area_deg2=float(area))
    try:  # the cosmology SAGE26 ran with, from the cone's own header
        from visage.utils import provenance as pv

        sim = pv.read(path).get("sage", {}).get("Simulation", {})
        run.box_size = float(sim.get("box_size", 0.0) or 0.0)
        run.h = float(sim.get("hubble_h", run.h))
        run.omega_m = float(sim.get("omega_matter", run.omega_m))
        run.omega_l = float(sim.get("omega_lambda", run.omega_l))
    except Exception:
        pass
    return run


# Snapshots from which the box is cut in processes: measured (2026-12-23)
# 4 Millennium snapshots 0.6 s in one process, 1.2 s in four; 5 micro-Uchuu
# 2.2 s and 1.5 s.
PARALLEL_FROM = 8


def _resolved_rows(par: str, snap: int, cut: int = 20):
    """Worker: the rows of snapshot `snap` the viewer shows (the
    particle-resolution cut), or None with no galaxies."""
    from visage.io import galaxy_reader
    from visage.io.galaxy_reader import load_galaxy_snapshot
    from visage.io.par_reader import parse_par
    from visage.io.snapshot_table import SnapshotTable

    galaxy_reader.VERBOSE = False
    cfg = parse_par(par)
    table = SnapshotTable(cfg.snap_list_path)
    gal = load_galaxy_snapshot(
        hdf5_path=cfg.hdf5_path,
        snap_num=snap,
        min_stellar_mass=0.0,
        hubble_h=cfg.hubble_h,
        scale_factors=table.scale_factors,
        omega_m=cfg.omega,
        omega_l=cfg.omega_lambda,
        min_particles=cut,
        particle_mass=cfg.part_mass,
    )
    return np.asarray(gal.sage_indices) if gal.count else None


def box_run(par: str | Path, run: Run | None = None, workers=None) -> Run:
    """A Run over a SAGE26 box: every snapshot with galaxies, as plot
    Samples of the galaxies the viewer shows (the particle-resolution cut,
    20 particles), read one column at a time when a check needs it.  The
    snapshots are cut side by side (one process each, as many as the cores
    and the memory cap allow)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from visage import procs, system
    from visage.io.par_reader import parse_par
    from visage.io.sage_files import open_snapshot, written_snapshots
    from visage.io.snapshot_table import SnapshotTable
    from visage.plots import catalogue as cat
    from visage.prepare import _init_worker, workers_for
    from visage.utils import budget

    cfg = parse_par(par)
    table = SnapshotTable(cfg.snap_list_path)
    run = run or Run()
    run.h, run.omega_m, run.omega_l = cfg.hubble_h, cfg.omega, cfg.omega_lambda
    run.box_size = float(cfg.box_size or run.box_size)
    volume = cat.box_volume(cfg.hdf5_path, cfg.box_size, cfg.hubble_h)
    snaps = [s for s in written_snapshots(cfg.hdf5_path) if s < table.count]

    def rows(s):
        with open_snapshot(cfg.hdf5_path, s) as g:
            return int(g["StellarMass"].shape[0]) if g is not None else 0

    if workers:
        n = workers
    elif len(snaps) < PARALLEL_FROM:
        n = 1  # starting workers (~1 s) costs more than a few snapshots
    else:
        n = workers_for(
            max((rows(s) for s in snaps), default=0),
            system.workers(),
            budget.cap_bytes(),
        )
    n = max(1, min(n, len(snaps)))
    if n == 1:
        found = [_resolved_rows(str(par), s) for s in snaps]
    else:
        pool = ProcessPoolExecutor(
            max_workers=n,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(os.getpid(),),
        )
        try:
            found = list(
                pool.map(_resolved_rows, [str(par)] * len(snaps), snaps)
            )
        except BaseException:
            procs.stop_pool(pool)
            raise
        pool.shutdown(wait=True)
    for snap, idx in zip(snaps, found, strict=True):
        if idx is None:
            continue
        z = float(table.snap_to_z(snap))
        s = cat.Sample(
            cat.box_reader(cfg.hdf5_path, snap), idx, cfg.hubble_h, z, volume
        )
        s.e_z = float(np.sqrt(cfg.omega * (1 + z) ** 3 + cfg.omega_lambda))
        run.snapshots[z] = s
    return run


def _provenance_lines(par, cone) -> list[str]:
    from visage.utils import provenance as pv

    lines = []
    for label, path in (("Cone", cone), ("Run", par)):
        if not path:
            continue
        lines.append(f"{label}: {path}")
        try:
            lines += ["   " + x for x in pv.summary(pv.read(path))]
        except Exception as exc:  # a report still says what it could
            lines.append(f"   (provenance not readable: {exc})")
    return lines


def _title_page(
    pdf, lines: list[str], numbers: dict, skipped: dict, box: list[str]
) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8.27, 11.69))
    text = ["ViSAGE validation report", time.strftime("%Y-%m-%d %H:%M"), ""]
    text += lines + ([""] + box if box else []) + ["", "Checks:"]

    def line(n: dict) -> str:
        bits = []
        if n.get("median_ratio") is not None:
            bits.append(f"model/data {n['median_ratio']:.2f}")
        if n.get("chi2_dof") is not None:
            bits.append(f"chi2/dof {n['chi2_dof']:.1f}")
        bits.append(f"{n.get('points', 0)} points")
        return ", ".join(bits)

    for key, got in numbers.items():
        n = got.get("numbers", {})
        text.append("   " + CHECKS[key]["title"])
        if "points" in n:  # one comparison
            text.append("      " + line(n))
            continue
        for name, sub in n.items():  # one per data set or band
            if isinstance(sub, dict) and "points" in sub:
                label = name.replace("$", "").replace("\\", "")
                text.append(f"      {label}: {line(sub)}")
    for key, why in skipped.items():
        text.append(f"   {CHECKS[key]['title']}: not made ({why})")
    fig.text(
        0.06,
        0.96,
        "\n".join(text),
        va="top",
        ha="left",
        family="monospace",
        fontsize=7.5,
        wrap=True,
    )
    pdf.savefig(fig)


def write(
    par: str | None = None,
    cone: str | None = None,
    out: str | Path | None = None,
    keys=None,
) -> tuple[Path, Path]:
    """Make every check `par`/`cone` allow (or just `keys`); write the PDF
    and the JSON beside it; return both paths."""
    from matplotlib.backends.backend_pdf import PdfPages

    run = cone_run(cone) if cone else Run()
    if par:
        box_run(par, run)
    out = Path(out or "visage_validation.pdf")
    results = {}
    for key, spec in CHECKS.items():
        if keys and key not in keys:
            continue
        if spec["needs"] == "cone" and run.cone is None:
            run.skipped[key] = "no cone given (--cone)"
            continue
        if spec["needs"] == "box" and not run.snapshots:
            run.skipped[key] = "no box snapshots"
            continue
        got = spec["fn"](run)
        if got is not None:
            results[key] = got
    summary = {
        key: dict(
            title=CHECKS[key]["title"],
            group=CHECKS[key]["group"],
            numbers=r.numbers,
            notes=r.notes,
        )
        for key, r in results.items()
    }
    lines = _provenance_lines(par, cone)
    with PdfPages(out) as pdf:
        _title_page(pdf, lines, summary, run.skipped, box_note(run))
        for r in results.values():
            pdf.savefig(r.fig)
    js = out.with_suffix(".json")
    js.write_text(
        json.dumps(
            dict(
                made=time.strftime("%Y-%m-%d %H:%M:%S"),
                par=str(par) if par else None,
                cone=str(cone) if cone else None,
                provenance=lines,
                box_size_mpch=run.box_size or None,
                box_note=box_note(run),
                checks=summary,
                skipped=run.skipped,
            ),
            indent=1,
        )
    )
    return out, js
