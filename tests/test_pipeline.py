"""The whole pipeline, end to end: merger trees -> SAGE26 (2 MPI ranks) ->
a LightSAGE lightcone -> synthetic photometry (SDSS ugriz) -> ViSAGE reads
the box and the cone -> the provenance checks pass -> the numbers match
the stored reference exactly; and the run prepared (visage --prepare)
reads exactly the same, and its validation report is written.

Slow and needs the tools built, so it is opt-in (run before releases):

    VISAGE_PIPELINE=1 pytest tests/test_pipeline.py

SAGE26 and LightSAGE are found beside the ViSAGE checkout (../SAGE26,
../LightSAGE) or from SAGE26_DIR / LIGHTSAGE_DIR.  It runs on the small
Gadget4 trees in SAGE26/input/gadget4_smoke, writing only to a temporary
folder.  After an intended model change, accept the new numbers with
VISAGE_PIPELINE_UPDATE=1.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).with_name("data") / "pipeline_reference.json"
SDSS = "sdss_u,sdss_g,sdss_r,sdss_i,sdss_z"
CONE = dict(ramin=0, ramax=2, decmin=0, decmax=2, zmin=0, zmax=0.1)

pytestmark = pytest.mark.skipif(
    not os.environ.get("VISAGE_PIPELINE"),
    reason="opt-in: set VISAGE_PIPELINE=1 (slow; needs SAGE26 and LightSAGE)",
)


def _tool(env: str, name: str) -> Path | None:
    p = Path(os.environ.get(env, REPO.parent / name))
    return p if p.is_dir() else None


@pytest.fixture(scope="module")
def tools():
    sage26 = _tool("SAGE26_DIR", "SAGE26")
    light = _tool("LIGHTSAGE_DIR", "LightSAGE")
    sage = (
        next(
            (
                b
                for b in (sage26 / "bin" / "sage", sage26 / "sage")
                if b.is_file()
            ),
            None,
        )
        if sage26
        else None
    )
    if sage is None or shutil.which("mpirun") is None:
        pytest.skip("SAGE26 isn't built here (or mpirun is missing)")
    if light is None or not (light / "bin" / "cli_lightcone").is_file():
        pytest.skip("LightSAGE isn't built here")
    trees = sage26 / "input" / "gadget4_smoke"
    if not (trees / "trees.hdf5").is_file():
        pytest.skip("the Gadget4 smoke trees aren't in SAGE26/input")
    return SimpleTools(sage26, sage, light, trees)


class SimpleTools:
    def __init__(self, sage26, sage, light, trees):
        self.sage26, self.sage, self.light, self.trees = (
            sage26,
            sage,
            light,
            trees,
        )


def _run(cmd, timeout=1200, **kw):
    # A stage that hangs fails the test instead of stalling it.
    p = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        **kw,
    )
    assert (
        p.returncode == 0
    ), f"{cmd[0]} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    return p


@pytest.fixture(scope="module")
def pipeline(tools, tmp_path_factory):
    work = tmp_path_factory.mktemp("pipeline")
    out = work / "box"
    out.mkdir()
    # The run's settings: the smoke box as Launch Mode would run it, with
    # the histories photometry needs, compressed, written here.
    par = (tools.sage26 / "input" / "gadget_smoke.par").read_text()

    def setp(text, key, val):
        if re.search(rf"^{key}\s", text, re.M):
            return re.sub(
                rf"^({key}\s+)\S+",
                lambda m: m.group(1) + val,
                text,
                flags=re.M,
            )
        return text + f"\n{key} {val}\n"

    for key, val in (
        ("OutputDir", str(out) + "/"),
        ("SimulationDir", str(tools.trees)),
        ("FileWithSnapList", str(tools.trees / "a_list")),
        ("SaveFullSFH", "1"),
        ("SaveFullMH", "1"),
        ("CompressOutputOn", "1"),
    ):
        par = setp(par, key, val)
    par_path = work / "pipeline.par"
    par_path.write_text(par)

    _run(
        ["mpirun", "-np", "2", str(tools.sage), str(par_path)],
        cwd=tools.sage26,
    )

    # The cone, as ViSAGE's run_lightcone.sh builds it.
    kd = work / "pipeline-kdtree.h5"
    _run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-m",
            "visage.io.sage_files",
            str(out),
        ],
        cwd=REPO,
    )
    _run(
        [
            str(tools.light / "scripts" / "sage2kdtree.sh"),
            "-s",
            str(out),
            "-p",
            str(par_path),
            "-a",
            str(tools.trees / "a_list"),
            "-o",
            str(kd),
        ],
        cwd=tools.light,
    )
    cone_args = []
    for k, v in CONE.items():
        cone_args += [f"--{k}", str(v)]
    _run(
        [
            str(tools.light / "scripts" / "lightcone.sh"),
            "-d",
            str(kd),
            *cone_args,
            "--outdir",
            str(work),
            "-o",
            "cone.h5",
        ],
        cwd=tools.light,
    )
    cone = work / "cone.h5"
    _run(
        [
            sys.executable,
            "-m",
            "visage.sed.photometry",
            "--input",
            str(cone),
            "--bands",
            SDSS,
            "--frame",
            "both",
            "--alist",
            str(tools.trees / "a_list"),
            "--dust-model",
            "charlot_fall",
        ],
        cwd=REPO,
    )
    return par_path, out / "model_0.hdf5", cone


def _numbers(par_path: Path, box: Path, cone: Path) -> dict:
    """What the pipeline produced, as ViSAGE reads it."""
    from visage.io import galaxy_reader, halo_reader, lightcone_reader
    from visage.io.par_reader import parse_par
    from visage.parallel.loader import SnapshotLoader
    from visage.io.snapshot_table import SnapshotTable

    galaxy_reader.VERBOSE = halo_reader.VERBOSE = lightcone_reader.VERBOSE = (
        False
    )
    cfg = parse_par(par_path)
    table = SnapshotTable(cfg.snap_list_path)
    loader = SnapshotLoader(
        cfg, table, n_jobs=1, min_particles=20, min_stellar_mass=0.0
    )
    last = table.count - 1
    halos, gals = loader.get(last)
    edges = np.arange(7.0, 12.6, 0.5)
    smf = np.histogram(np.log10(np.maximum(gals.stellar_mass, 1.0)), edges)[0]
    loader.shutdown()

    lc = lightcone_reader.load_lightcone_snapshot(cone, min_particles=20)
    g = lc.galaxies
    z_edges = np.linspace(CONE["zmin"], CONE["zmax"], 7)
    nz = np.histogram(np.asarray(g.redshifts), z_edges)[0]
    mags = {}
    for band in ("sdss_g", "sdss_r"):
        for frame in ("rest", "obs"):
            col = np.asarray(g.sed_mags.get(f"mag_{frame}_{band}", []), float)
            col = col[np.isfinite(col)]
            mags[f"{frame}_{band}_median"] = (
                round(float(np.median(col)), 4) if col.size else None
            )
    return {
        "box_galaxies_z0": int(gals.count),
        "box_halos_z0": int(halos.count),
        "box_smf_z0": smf.tolist(),
        "box_total_stellar_mass_log": round(
            float(np.log10(gals.stellar_mass.sum())), 5
        ),
        "cone_galaxies": int(g.count),
        "cone_nz": nz.tolist(),
        **mags,
    }


def test_the_stages_agree(pipeline):
    from visage.io import halo_reader
    from visage.io.par_reader import parse_par
    from visage.io.snapshot_table import SnapshotTable
    from visage.utils import provenance as pv

    par_path, box, cone = pipeline
    cfg = parse_par(par_path)
    trees = halo_reader._resolve_tree_files(
        Path(cfg.tree_dir),
        cfg.tree_name,
        cfg.first_file,
        cfg.last_file,
        cfg.tree_type,
    )
    box_prov = pv.read(box)
    assert (
        pv.check(
            cfg,
            box_prov,
            a_list=SnapshotTable(cfg.snap_list_path).scale_factors,
            trees=trees,
        )
        == []
    )
    assert pv.check(box=box_prov, cone=pv.read(cone)) == []


def test_numbers_match_the_reference(pipeline):
    got = _numbers(*pipeline)
    assert got["box_galaxies_z0"] > 0 and got["cone_galaxies"] > 0
    assert got["rest_sdss_r_median"] is not None
    if os.environ.get("VISAGE_PIPELINE_UPDATE") or not REFERENCE.is_file():
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        REFERENCE.write_text(json.dumps(got, indent=1) + "\n")
        pytest.skip(
            f"reference written: {REFERENCE} (check it, then commit it)"
        )
    want = json.loads(REFERENCE.read_text())
    assert got == want, (
        "the pipeline's numbers changed; if the model changed on purpose, "
        "rerun with VISAGE_PIPELINE_UPDATE=1"
    )


def test_prepared_run_reads_the_same(pipeline):
    """visage --prepare (halo index, galaxy cache, stored crowding): the
    cache holds exactly SAGE26's values, and the stored crowding is exactly
    what loading would work out."""
    from visage.bench import _cuts
    from visage.io import galaxy_cache, galaxy_reader, halo_reader
    from visage.io.galaxy_reader import _read_columns
    from visage.io.par_reader import parse_par
    from visage.io.sage_files import open_snapshot, written_snapshots
    from visage.io.snapshot_table import SnapshotTable
    from visage.parallel.loader import SnapshotLoader
    from visage.utils.sizing import galaxy_world_radii_rvir, glow_crowding

    par_path, box, cone = pipeline
    _run(
        [sys.executable, "-m", "visage", "--prepare", "--par", str(par_path)],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO), "MPLBACKEND": "Agg"},
    )
    galaxy_reader.VERBOSE = halo_reader.VERBOSE = False
    snaps = written_snapshots(box)
    assert snaps
    for s in snaps:
        with galaxy_cache.open_cached(box, s) as cached:
            assert cached is not None, f"snapshot {s} not cached"
            with open_snapshot(box, s) as grp:
                names = [n for n in galaxy_cache.COLUMNS if n in grp]
                want = _read_columns(grp, names)
            for n in names:
                np.testing.assert_array_equal(cached[n][()], want[n])

    cfg = parse_par(par_path)
    loader = SnapshotLoader(
        cfg, SnapshotTable(cfg.snap_list_path), processes=0, **_cuts()
    )
    try:
        for s in snaps:
            assert galaxy_cache.crowding_path(
                box, s, loader.cut_key()
            ).is_file(), f"snapshot {s}: no stored crowding"
            _, gals = loader.get(s)
            if not gals.count:
                continue
            fresh = glow_crowding(
                gals.positions, galaxy_world_radii_rvir(gals.rvir, gals.mvir)
            )
            np.testing.assert_array_equal(gals.crowding, fresh)
    finally:
        loader.shutdown()


def test_validation_report(pipeline, tmp_path):
    """The validation report of the box and the cone is written."""
    par_path, box, cone = pipeline
    pdf = tmp_path / "report.pdf"
    _run(
        [
            sys.executable,
            "-m",
            "visage",
            "--validate",
            "--par",
            str(par_path),
            "--validate-cone",
            str(cone),
            "--validate-out",
            str(pdf),
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO), "MPLBACKEND": "Agg"},
    )
    assert pdf.is_file() and pdf.stat().st_size > 10_000
    numbers = list(tmp_path.glob("*.json"))
    assert numbers and json.loads(numbers[0].read_text())
