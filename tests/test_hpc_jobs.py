"""ViSAGE on HPC: reading what the cluster offers, and Slurm job chains."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visage.hpc import cluster, jobs

SINFO = """skylake*|7-00:00:00|32|190000|(null)
skylake*|7-00:00:00|36|380000|(null)
gpu|2-00:00:00|16|1030000|gpu:a100:4
"""


def test_partitions_and_accounts(monkeypatch):
    def fake(cmd):
        if cmd[0] == "sinfo":
            return SINFO
        if cmd[0] == "sacctmgr":
            return "oz004\noz004\noz100\n"
        return ""

    monkeypatch.setattr(cluster, "_run", fake)
    parts = cluster._partitions()
    sky = next(p for p in parts if p.name == "skylake")
    # Several node types: the smallest, so a job fits any of them.
    assert sky.default and sky.cpus == 32 and sky.memory_mb == 190000
    gpu = next(p for p in parts if p.name == "gpu")
    assert gpu.gpus == "gpu:a100:4" and not gpu.default
    assert cluster._accounts("me") == ["oz004", "oz100"]


# OzSTAR's own sinfo (part): its default partition lists GPUs on some nodes.
SINFO_OZSTAR = """skylake*|7-00:00:00|36|191000|gpu:p100:2(S:0-1),tmp:230G|235520
skylake*|7-00:00:00|36|384000+|gpu:p100:2(S:0-1),tmp:1860G|1904640
skylake*|7-00:00:00|36|191000|tmp:300G|307200
datamover|1-00:00:00|16|4000|tmp:16G|16384
trevor|7-00:00:00|12|26000|tmp:175G|179200
milan|7-00:00:00|128|770000|tmp:2700G|2764800
"""


def test_jobs_size_for_the_default_partition_only(monkeypatch):
    monkeypatch.setattr(cluster, "_run", lambda cmd: SINFO_OZSTAR)
    c = cluster.Cluster(slurm=True, partitions=cluster._partitions())
    # skylake's smallest node; never the data-mover, trevor or milan
    assert [n[:2] for n in c.cpu_nodes()] == [(36, 186)]


def test_ozstar_is_recognised():
    site = cluster._site("tooarrana2")
    assert site.name == "ozstar" and site.gpu_opengl is False
    assert cluster._site("mylaptop").name == "generic"


def test_describe_says_login_or_compute():
    c = cluster.Cluster(
        slurm=True,
        host="tooarrana2",
        accounts=["oz004"],
        partitions=[cluster.Partition("skylake", "7-00:00:00", 36, 380000)],
        site=cluster._site("tooarrana2"),
    )
    text = "\n".join(cluster.describe(c))
    assert "login node" in text and "oz004" in text and "skylake" in text
    c.compute_node = True
    assert "compute node" in cluster.describe(c)[0]
    assert "no Slurm" in cluster.describe(cluster.Cluster(host="x"))[0]


def test_time_limits():
    assert jobs.Job("a", [], hours=0.5).time_limit() == "00:30:00"
    assert jobs.Job("a", [], hours=30).time_limit() == "1-06:00:00"


def test_chain_writes_scripts_and_submits_in_order(tmp_path):
    chain = jobs.Chain(
        "gama miniuchuu",
        [
            jobs.Job("kdtree", ["echo kd"], cpus=1, memory_gb=24, hours=6),
            jobs.Job(
                "cone",
                ["echo cone"],
                cpus=16,
                memory_gb=48,
                hours=2,
            ),
        ],
    )
    folder = chain.write(tmp_path)
    s1 = (folder / "1_kdtree.sh").read_text()
    s2 = (folder / "2_cone.sh").read_text()
    assert "#SBATCH --cpus-per-task=1" in s1 and "#SBATCH --mem=24G" in s1
    # Slurm's own defaults: no partition or account (the user's request).
    assert "--partition" not in s1 + s2 and "--account" not in s1 + s2
    assert "set -euo pipefail" in s2 and "echo cone" in s2

    calls = []

    def fake_sbatch(args):
        calls.append(args)
        return f"{1000 + len(calls)}\n"

    assert chain.submit(fake_sbatch) == ["1001", "1002"]
    assert not any(a.startswith("--dependency") for a in calls[0])
    assert "--dependency=afterok:1001" in calls[1]
    saved = json.loads((folder / "chain.json").read_text())
    assert saved["ids"] == ["1001", "1002"]
    assert jobs.chains(tmp_path)[0]["name"] == "gama miniuchuu"


def test_a_failed_submission_says_so(tmp_path):
    chain = jobs.Chain("x", [jobs.Job("a", ["true"])])
    chain.write(tmp_path)
    with pytest.raises(RuntimeError, match="no job ID"):
        chain.submit(lambda args: "sbatch: error: invalid account\n")


def _settings(tmp_path):
    from visage.hpc.tasks import Settings

    return Settings(
        venv=str(tmp_path / "env"),
        sage26_dir=str(tmp_path / "SAGE26"),
        lightsage_dir=str(tmp_path / "LightSAGE"),
        python_module="python/3.13.1",
    )


def test_lightcone_chain(tmp_path, monkeypatch):
    from visage.hpc import tasks
    from visage.hpc.tasks import ConePlan, lightcone_chain

    # A cone of ~5 million galaxies on 64-core, 250 GB nodes.
    monkeypatch.setattr(tasks, "cone_galaxies", lambda *a: 5_000_000)

    plan = ConePlan(
        par="/runs/miniuchuu.par",
        output_dir="/runs/out",
        alist="/runs/a_list",
        out_dir=str(tmp_path / "cones"),
        name="gama",
        cores=16,
        nodes=[(64, 250, 1500)],
    )
    chain = lightcone_chain(plan, _settings(tmp_path))
    names = [j.name for j in chain.jobs]
    assert names == [
        "kdtree-read",
        "kdtree-build",
        "cone",
        "split",
        "photometry",
        "report",
    ]
    kd, kdb, cone, split, phot, rep = chain.jobs
    text = "\n".join(kd.commands)
    # The temporary KD-tree and the cone compressed by default.
    assert "--zmax 0.6" in text and "--compress" in text
    assert "--compress" in "\n".join(cone.commands)
    assert "visage.io.sage_files" in text  # stale rank files checked first
    # The cone: one rank (more only wait while rank 0 joins their files);
    # photometry: the 16 asked (each has ~300k galaxies); the split and
    # report: one core, as they use.
    assert kd.cpus == 1 and cone.cpus == 1 and cone.mpi
    # No SSP tables yet: the first photometry job makes them over 23
    # workers; once they're there, the 16 asked.
    assert phot.cpus == 23 and split.cpus == 1 and rep.cpus == 1
    # The cone: 125% of its measured 0.6 GB, written in MB.
    assert cone.memory_gb == 0.75 and phot.memory_gb == 70.5
    assert cone.mem() == "768M" and phot.mem() == "72192M"
    tables = tmp_path / "env" / "photometry_tables" / "ssp"
    s = _settings(tmp_path)
    tables = Path(s.visage_dir or plan.out_dir) / "photometry_tables" / "ssp"
    tables.mkdir(parents=True)
    (tables / "made.npz").write_bytes(b"x")
    again = lightcone_chain(plan, s).jobs[4]
    assert again.cpus == 16 and again.memory_gb == 49.5
    assert all(j.hours < 24 for j in chain.jobs)
    ctext = "\n".join(cone.commands)
    assert "LIGHTCONE_MPIRUN" in ctext and "--ramax 12" in ctext
    # Nothing kept that isn't needed: the KD-tree, its parts and their logs
    # after the last cone; LightSAGE's run logs after each cone; the
    # by-snapshot files once the KD-tree is built; the SSP cache at the end.
    assert "rm -f" in ctext and "kdtree.part" in ctext and "*.h5*" in ctext
    assert "rm -rf" in ctext and "/log" in ctext
    # (the build stage removes each part's by-snapshot file once built)
    assert any("--stage build" in c for c in kdb.commands)
    # Each part starts clean: a half-built one is removed before it's built.
    assert all(
        c.startswith("rm -f ") and ".part" in c.split("\n")[0]
        for c in kdb.commands
        if "--stage build" in c
    )
    assert any(
        c.startswith("test -s") and "-bysnap.h5" in c for c in kd.commands
    )
    # The SSP tables are kept, in the ViSAGE checkout, for every later run.
    assert (
        "VISAGE_CACHE=" in phot.commands[0]
        and "photometry_tables" in phot.commands[0]
    )
    assert not any(
        "photometry_tables" in c and "rm " in c for c in phot.commands
    )
    # Split by observed redshift; photometry file by file; then the index.
    assert "visage.io.cone_split" in split.commands[0]
    assert "--gb 3.5" in split.commands[0]
    ptext = "\n".join(phot.commands)
    assert "_z*-*.h5" in ptext
    assert "--workers $SLURM_CPUS_PER_TASK" in ptext
    last = next(x for x in ptext.splitlines() if "--index " in x)
    assert "--index " + str(tmp_path / "cones" / "gama.h5") in last
    assert "--sage " in last and "--lightsage " in last  # finished for release
    assert "grep -v '_histories.h5$'" in ptext  # never photometry on histories
    assert ptext.count("visage.sed.photometry") == 1  # one process, all pieces
    assert "--sage " in split.commands[0]  # SAGE26's types at the split
    assert "--validate-cone" in rep.commands[0]
    assert any("module load python/3.13.1" in line for line in phot.setup)

    plan.mpi = plan.compress = plan.kd_compress = False
    plan.photometry = plan.report = False
    plan.split_gb = 0
    chain = lightcone_chain(plan, _settings(tmp_path))
    assert [j.name for j in chain.jobs] == [
        "kdtree-read",
        "kdtree-build",
        "cone",
    ]
    assert "unset LIGHTCONE_MPIRUN" in chain.jobs[2].commands[0]
    assert "--compress" not in "\n".join(chain.jobs[0].commands)
    assert chain.jobs[2].cpus == 1


def test_sage26_and_viewer_jobs(tmp_path):
    from visage.hpc.tasks import sage26_chain, tunnel_command, viewer_chain

    s = _settings(tmp_path)
    job = sage26_chain("/runs/miniuchuu.par", s, ranks=32, memory_gb=90).jobs[
        0
    ]
    assert "mpirun -np $SLURM_NTASKS ./sage" in job.commands[-1]
    assert job.memory_gb == 90
    # MPI: one Slurm task per rank (mpirun counts tasks as its slots; with
    # one task of 32 cores it refused: "not enough slots").
    from visage.hpc.jobs import render

    text = render(job, tmp_path, "run")
    assert "#SBATCH --ntasks=32" in text
    assert "#SBATCH --cpus-per-task=1" in text
    v = viewer_chain("/runs/x.par", s, port=8800).jobs[0]
    assert "--port 8800 --no-browser" in v.commands[-1]
    cmd = tunnel_command("me", "tooarrana2.hpc.swin.edu.au", "dave64", 8800)
    assert "-L 8800:localhost:8800" in cmd and "-J me@tooarrana2" in cmd
    assert "me@dave64" in cmd


def test_settings_are_kept(tmp_path, monkeypatch):
    from visage.hpc.tasks import Settings, settings_path

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    s = _settings(tmp_path)
    s.save()
    assert settings_path().is_file()
    assert Settings.load().python_module == "python/3.13.1"


def test_terminal_lightcone_flow(tmp_path, monkeypatch, mini_par_path):
    """Scripted answers through the menu: a lightcone, reviewed and
    submitted as a chain of four jobs."""
    from visage.hpc import tasks
    from visage.hpc import terminal as t

    monkeypatch.setattr(tasks, "cone_galaxies", lambda *a: 5_000_000)

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(
        t.cl,
        "detect",
        lambda: cluster.Cluster(
            slurm=True,
            host="tooarrana2",
            user="me",
            accounts=["oz004"],
            partitions=[
                cluster.Partition(
                    "skylake", "7-00:00:00", 32, 190000, "", True
                )
            ],
            site=cluster._site("tooarrana2"),
        ),
    )
    submitted = []
    monkeypatch.setattr(
        t.jb,
        "_sbatch",
        lambda a: submitted.append(a) or f"{500 + len(submitted)}",
    )
    answers = iter(
        [
            str(tmp_path / "SAGE26"),  # SAGE26 folder
            str(tmp_path / "LightSAGE"),  # LightSAGE folder
            str(tmp_path / "jobs"),  # jobs folder
            "2",  # menu: lightcone
            "1",  # run: type a path (no runs known yet)
            str(tmp_path / "missing.par"),  # not there: asked again
            str(mini_par_path),
            "1",  # GAMA
            "",
            "",
            "",
            "",
            "",
            "",  # RA, Dec, z: keep
            "",  # bands
            "8",  # cores
            "",  # where
            "",  # file size: 3.5 GB
            "",
            "",
            "",
            "",
            "",
            "",  # MPI, compress the cone, KD-tree, no disc, photometry, report
            "s",  # submit
            "q",
        ]
    )
    out = []
    t.main([], t.UI(ask=lambda p: next(answers), say=out.append))
    text = "\n".join(map(str, out))
    assert "Submitted: 501 -> 502 -> 503 -> 504 -> 505 -> 506" in text
    assert "--dependency=afterok:501" in submitted[1]
    chain = jobs.chains(tmp_path / "jobs")[0]
    assert [j["name"] for j in chain["jobs"]] == [
        "kdtree-read",
        "kdtree-build",
        "cone",
        "split",
        "photometry",
        "report",
    ]
    assert chain["jobs"][2]["cpus"] == 1  # the cone: one rank


def test_kdtree_needs_no_node_local_scratch(tmp_path):
    """The KD-tree's read job keeps its by-snapshot files beside the KD-tree
    for the build job, on the shared filesystem: no --tmp, no --tmpdir."""
    from visage.hpc.tasks import ConePlan, lightcone_chain

    out = tmp_path / "out"
    out.mkdir()
    (out / "model_0.hdf5").write_bytes(b"x" * 1000)
    plan = ConePlan(
        par="/r.par", output_dir=str(out), alist="/a", out_dir="/c"
    )
    s = _settings(tmp_path)
    s.jobfs = "JOBFS"
    read, build = lightcone_chain(plan, s).jobs[:2]
    for j in (read, build):
        assert j.tmp_gb == 0 and "--tmpdir" not in "\n".join(j.commands)


def test_index_scratch_on_jobfs(tmp_path, monkeypatch, mini_par_path):
    """The halo index's scratch file goes to $JOBFS when there's room, and
    the index is the same."""
    from visage.io import halo_index
    from visage.io.halo_reader import _resolve_tree_files
    from visage.io.par_reader import parse_par

    cfg = parse_par(mini_par_path)
    files = _resolve_tree_files(
        cfg.tree_dir,
        cfg.tree_name,
        cfg.first_file,
        cfg.last_file,
        cfg.tree_type,
    )
    a = halo_index.build(
        tmp_path / "a.hdf5", files, cfg.tree_type, cfg.box_size
    )
    jobfs = tmp_path / "jobfs"
    jobfs.mkdir()
    monkeypatch.setenv("JOBFS", str(jobfs))
    seen = []
    real = halo_index.h5py.File

    def spy(name, *a_, **k):
        seen.append(str(name))
        return real(name, *a_, **k)

    monkeypatch.setattr(halo_index.h5py, "File", spy)
    b = halo_index.build(
        tmp_path / "b.hdf5", files, cfg.tree_type, cfg.box_size
    )
    monkeypatch.setattr(halo_index.h5py, "File", real)
    assert any(n.startswith(str(jobfs)) for n in seen)
    assert not list(jobfs.iterdir())  # removed after
    import h5py
    import numpy as np

    with h5py.File(a) as fa, h5py.File(b) as fb:
        for k in fa:
            np.testing.assert_array_equal(fa[k][()], fb[k][()])


def test_viewer_job_asks_for_local_disk(tmp_path):
    from visage.hpc.tasks import viewer_chain

    s = _settings(tmp_path)
    assert viewer_chain("/r.par", s).jobs[0].tmp_gb == 0
    s.jobfs = "JOBFS"
    assert viewer_chain("/r.par", s).jobs[0].tmp_gb == 4


def test_scripts_set_openmp_threads(tmp_path):
    text = jobs.render(jobs.Job("a", ["true"], cpus=8), tmp_path, "x")
    assert "OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}" in text


def test_how_to_open_on_a_cluster(monkeypatch):
    from visage.hpc import cluster

    monkeypatch.setattr(cluster.shutil, "which", lambda name: None)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    assert cluster.how_to_open(8080) == []  # not a cluster: nothing extra

    monkeypatch.setenv("USER", "astro")
    monkeypatch.setattr(
        cluster.shutil, "which", lambda name: "/usr/bin/sbatch"
    )
    monkeypatch.setattr(cluster.socket, "getfqdn", lambda: "login1.hpc.edu")
    lines = "\n".join(cluster.how_to_open(8080))
    assert "VS Code" in lines and "Ports panel" in lines
    assert "ssh -N -L 8080:localhost:8080 astro@login1.hpc.edu" in lines

    monkeypatch.setenv("SLURM_JOB_ID", "1001")
    monkeypatch.setenv("SLURM_SUBMIT_HOST", "login1")
    monkeypatch.setattr(
        cluster.socket, "gethostname", lambda: "node42.hpc.edu"
    )
    lines = "\n".join(cluster.how_to_open(8765))
    assert (
        "ssh -N -L 8765:localhost:8765 -J astro@login1 astro@node42" in lines
    )
    assert "compute node node42" in lines
    assert "connect it to node42" in lines


def test_mpi_cone_stage_asks_for_a_task_per_rank(tmp_path, monkeypatch):
    from visage.hpc import tasks
    from visage.hpc.jobs import render
    from visage.hpc.tasks import ConePlan, lightcone_chain

    monkeypatch.setattr(tasks, "cone_galaxies", lambda *a: 5_000_000)

    s = _settings(tmp_path)
    plan = ConePlan(
        par="/runs/x.par",
        output_dir="/runs/out",
        alist="/runs/a_list",
        out_dir=str(tmp_path / "cone"),
        cores=16,
        nodes=[(64, 250, 1500)],
    )
    cone = next(j for j in lightcone_chain(plan, s).jobs if j.name == "cone")
    text = render(cone, tmp_path, "c")
    # One rank: more only wait while rank 0 joins their files.
    assert "#SBATCH --ntasks=1" in text and "#SBATCH --cpus-per-task=1" in text
    assert 'LIGHTCONE_MPIRUN="mpirun -np $SLURM_NTASKS"' in text
    assert "oversubscribe" not in text


def test_each_job_loads_its_tools_modules_alone(tmp_path):
    """On a site with module sets (OzSTAR), every job purges the user's
    modules and loads its own tool's: ViSAGE's Python, SAGE26's or
    LightSAGE's toolchain (one compiler each)."""
    from visage.hpc.jobs import render
    from visage.hpc.tasks import (
        ConePlan,
        Settings,
        index_chain,
        lightcone_chain,
        sage26_chain,
    )

    mods = cluster._site("tooarrana1").modules
    s = Settings(
        venv="/env",
        sage26_dir="/SAGE26",
        lightsage_dir="/LightSAGE",
        modules=mods,
    )
    load = {k: "module load " + " ".join(v) for k, v in mods.items()}
    plan = ConePlan(
        par="/r.par", output_dir="/out", alist="/a", out_dir=str(tmp_path)
    )
    chain = {
        j.name: render(j, tmp_path, "c") for j in lightcone_chain(plan, s).jobs
    }
    sage = render(
        sage26_chain("/r.par", s, ranks=4, memory_gb=8).jobs[0], tmp_path, "s"
    )
    prep = render(index_chain("/r.par", s).jobs[0], tmp_path, "p")

    assert load["sage26"] in sage and "module purge" in sage
    assert load["visage"] in prep and "source /env/bin/activate" in prep
    for name in ("photometry", "report"):
        assert load["visage"] in chain[name]
    assert load["lightsage"] in chain["cone"]
    assert "LIGHTSAGE_KEEP_MODULES=1" in chain["cone"]
    # The KD-tree job: ViSAGE's check in ViSAGE's modules, then LightSAGE's.
    kd = chain["kdtree-read"]
    assert kd.index(load["visage"]) < kd.index("visage.io.sage_files")
    assert kd.index("visage.io.sage_files") < kd.index(load["lightsage"])
    assert kd.index(load["lightsage"]) < kd.index("sage2kdtree.sh")
    for text in (sage, prep, *chain.values()):
        assert "set +u" in text  # Lmod under set -u


def test_a_site_without_module_sets_is_left_alone(tmp_path):
    from visage.hpc.tasks import Settings, module_lines, setup_lines

    s = Settings(venv="/env", python_module="python/3.12")
    assert module_lines(s, "sage26") == []
    assert setup_lines(s) == [
        "module load python/3.12",
        "source /env/bin/activate",
    ]


def test_launchers_are_valid_shell():
    import subprocess

    root = Path(__file__).resolve().parents[1]
    for f in ("visage-hpc.sh", "bin/visage"):
        assert subprocess.run(["bash", "-n", str(root / f)]).returncode == 0


def test_cone_kdtree_leaves_out_disc_columns_when_asked(tmp_path):
    from visage.hpc.tasks import ConePlan, lightcone_chain

    s = _settings(tmp_path)
    plan = ConePlan(par="/r.par", output_dir="/o", alist="/a", out_dir="/c")
    kd = _build_line(lightcone_chain(plan, s).jobs[0])
    assert "--exclude 'Disc*'" in kd  # the default
    plan.no_disc = False
    kd = _build_line(lightcone_chain(plan, s).jobs[0])
    assert "--exclude" not in kd


def test_three_fields_from_one_kdtree(tmp_path):
    from visage.hpc.tasks import ConePlan, lightcone_chain

    plan = ConePlan(
        par="/r.par",
        output_dir="/o",
        alist="/a",
        out_dir=str(tmp_path),
        name="gama",
        fields=[
            ("G09", (129, 141), (-2, 3)),
            ("G12", (174, 186), (-3, 2)),
            ("G15", (211.5, 223.5), (-2, 3)),
        ],
    )
    jobs = lightcone_chain(plan, _settings(tmp_path)).jobs
    names = [j.name for j in jobs]
    assert names[:2] == ["kdtree-read", "kdtree-build"]
    assert names.count("kdtree-read") == 1 and names.count("kdtree-build") == 1
    for f in ("G09", "G12", "G15"):
        for stage in ("cone", "split", "photometry", "report"):
            assert f"{stage}-{f}" in names
    cones = [j for j in jobs if j.name.startswith("cone-")]
    # The KD-tree goes only after the last field's cone.
    assert ["rm -f" in "\n".join(c.commands) for c in cones] == [
        False,
        False,
        True,
    ]
    g12 = "\n".join(next(j for j in jobs if j.name == "cone-G12").commands)
    assert "--ramin 174 --ramax 186" in g12
    assert "--decmin -3 --decmax 2" in g12
    assert "-o gama_G12.h5" in g12


def test_terminal_gama_three_fields(tmp_path, monkeypatch, mini_par_path):
    """The GAMA preset with three fields: one KD-tree, then each field's
    cone, split, photometry and report, at GAMA's own positions."""
    from visage.hpc import terminal as t
    from visage.hpc.tasks import Settings

    s = Settings(
        sage26_dir=str(tmp_path),
        lightsage_dir=str(tmp_path / "L"),
        jobs_dir=str(tmp_path / "jobs"),
        runs=[str(mini_par_path)],
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    answers = iter(
        [
            "1",  # the run
            str(len(t.PRESETS) + 1),  # GAMA's three fields
            "",  # z from
            "",  # z to
            "",  # bands
            "16",  # cores
            "",  # where
            "",  # file size
            *[""]
            * 6,  # MPI, compress cone, KD-tree, no disc, photometry, report
            "b",  # back: nothing submitted
        ]
    )
    shown = []
    ui = t.UI(ask=lambda p: next(answers), say=shown.append)
    assert t.do_lightcone(ui, s, cluster.Cluster()) is None
    text = "\n".join(shown)
    assert "G09: RA 129-141" in text and "G15: RA 211.5-223.5" in text
    assert "cone-G12" in text and "split-G15" in text
    import re

    assert len(re.findall(r"^\s+\d+\s+kdtree-read\s", text, re.M)) == 1


def test_kdtree_scratch_counts_only_what_the_cone_keeps(tmp_path):
    import h5py
    import numpy as np

    from visage.hpc import tasks

    alist = tmp_path / "a_list"
    a = 1.0 / (1.0 + np.array([3.0, 1.0, 0.7, 0.5, 0.2, 0.0]))
    alist.write_text("\n".join(f"{x:.6f}" for x in a))
    assert tasks.cone_snapshots(alist, 0.6) == {2, 3, 4, 5}  # + next above
    out = tmp_path / "out"
    out.mkdir()
    for rank in range(2):
        with h5py.File(out / f"model_{rank}.hdf5", "w") as f:
            for s in range(6):
                g = f.create_group(f"Snap_{s}")
                g["StellarMass"] = np.ones(1000, "f4")  # 4 kB
                g["DiscGas"] = np.ones((1000, 30), "f4")  # 120 kB
    every = tasks.cone_snapshot_bytes(out, alist, 0.6)
    no_disc = tasks.cone_snapshot_bytes(out, alist, 0.6, ("Disc*",))
    assert set(every) == {2, 3, 4, 5}
    assert sum(every.values()) == 2 * 4 * 124_000
    assert sum(no_disc.values()) == 2 * 4 * 4_000


def test_review_can_write_without_submitting(tmp_path):
    from visage.hpc import terminal as t
    from visage.hpc.jobs import Chain, Job
    from visage.hpc.tasks import Settings

    s = Settings(jobs_dir=str(tmp_path / "jobs"))
    chain = Chain("c", [Job("a", ["echo a"]), Job("b", ["echo b"])])
    said = []
    calls = []
    ui = t.UI(ask=lambda p: "w", say=said.append)
    t.review(ui, chain, s, cluster.Cluster(slurm=True), sbatch=calls.append)
    assert not calls  # nothing submitted
    assert (chain.folder / "1_a.sh").is_file() and (
        chain.folder / "2_b.sh"
    ).is_file()
    assert any("sbatch" in x and "1_a.sh" in x for x in said)


def test_bands_take_survey_names_and_refuse_unknown_ones():
    from visage.hpc import terminal as t
    from visage.sed.filters import expand_bands

    bands, unknown = expand_bands("SDSS, kids_r, sdss_r, gama")
    assert bands[:5] == ("sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z")
    assert bands[5:] == ("kids_r",)  # no repeats
    assert unknown == ["gama"]
    answers = iter(["gama", "galex,KiDS"])
    said = []
    ui = t.UI(ask=lambda p: next(answers), say=said.append)
    got = t.ask_bands(ui, "sdss_r")
    assert got == "galex_fuv,galex_nuv,kids_u,kids_g,kids_r,kids_i"
    assert any("gama" in x and "SDSS" in x for x in said)


def test_bands_check_survives_an_fsps_without_list_filters(monkeypatch):
    import sys
    import types

    from visage.sed.filters import expand_bands

    monkeypatch.setitem(sys.modules, "fsps", types.ModuleType("fsps"))
    assert expand_bands("SDSS,kids_r") == (
        ("sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z", "kids_r"),
        [],
    )


def _build_line(job) -> str:
    """The (first) sage2kdtree line of a KD-tree job."""
    return next(c for c in job.commands if "sage2kdtree.sh" in c)


def test_kdtree_read_and_build_jobs_fit_the_node(monkeypatch):
    from visage.hpc import tasks

    gb = 1024**3
    monkeypatch.setattr(
        tasks,
        "cone_snapshot_bytes",
        lambda *a, **k: {s: int(15.6 * gb) for s in range(37, 50)},
    )
    monkeypatch.setattr(tasks, "cone_galaxies", lambda *a: 5_000_000)
    plan = tasks.ConePlan(
        par="/r.par",
        output_dir="/o",
        alist="/a",
        out_dir="/c",
        nodes=[(64, 250, 0)],
    )
    read, build = tasks.lightcone_chain(
        plan, tasks.Settings(lightsage_dir="/L")
    ).jobs[:2]
    # Reading: 13 parts, three a core, little memory.
    assert read.cpus == 5 and read.memory_gb <= 10
    assert sum("--stage read" in c for c in read.commands) == 13
    # Building: as many at once as 250 GB holds (~16.9 GB each, measured
    # on OzSTAR): all 13 in one wave.
    assert build.cpus == 13 and build.memory_gb == 220
    assert sum("--stage build" in c for c in build.commands) == 13
    assert "visage.io.kdtree_join" in build.commands[-1]


def test_kdtree_join_matches_one_process(tmp_path):
    """Parts joined give the same file as one process writes."""
    import h5py

    from visage.io import kdtree_join as kj

    counts = {2: 5, 3: 7, 4: 4}  # snapshots 0-1 empty

    def kd(path, snaps):
        n = sum(counts[s] for s in snaps)
        rows = (
            np.concatenate([np.full(counts[s], s) for s in snaps])
            if n
            else np.zeros(0)
        )
        with h5py.File(path, "w") as f:
            c = np.array(
                [counts.get(s, 0) if s in snaps else 0 for s in range(5)], "u8"
            )
            f["snapshot_counts"] = c
            f["snapshot_displs"] = np.concatenate([[0], np.cumsum(c)]).astype(
                "u8"
            )
            f["snapshot_redshifts"] = np.linspace(4, 0, 5)
            f.create_group("cosmology")["hubble"] = [0.7]
            f["data/SnapNum"] = rows.astype("i4")
            f["data/SFH"] = np.repeat(rows[:, None], 3, 1).astype("f4")
            f["lightcone/data"] = np.zeros(
                n, [("x", "f8"), ("y", "f8"), ("z", "f8")]
            )
            f["lightcone/data"]["x"] = rows
            d = 0
            for s in range(5):
                g = f.create_group(f"lightcone/snapshot{s:03d}")
                k = counts.get(s, 0) if s in snaps else 0
                g["cell_offs"] = np.array([d, d + k // 2] if k else [d], "u8")
                d += k

    import numpy as np

    kd(tmp_path / "one.h5", [2, 3, 4])
    kd(tmp_path / "x-kdtree.part0.h5", [2])
    kd(tmp_path / "x-kdtree.part1.h5", [3, 4])
    out = kj.join(
        tmp_path / "x-kdtree.h5",
        [tmp_path / "x-kdtree.part0.h5", tmp_path / "x-kdtree.part1.h5"],
    )
    with h5py.File(tmp_path / "one.h5", "r") as a, h5py.File(out, "r") as b:
        names = []
        a.visititems(
            lambda k, o: (
                names.append(k) if isinstance(o, h5py.Dataset) else None
            )
        )
        for k in names:
            assert np.array_equal(a[k][()], b[k][()]), k


def test_photometry_on_a_gpu(tmp_path, monkeypatch):
    """With a GPU: one GPU, four workers feeding it, CUDA loaded,
    VISAGE_GPU=1; no partition line (OzSTAR routes GPU jobs itself)."""
    from visage.hpc import cluster as cl
    from visage.hpc import tasks
    from visage.hpc.jobs import render

    monkeypatch.setattr(tasks, "cone_galaxies", lambda *a: 5_000_000)
    s = _settings(tmp_path)
    s.modules = dict(cl.SITES[0][1].modules)
    plan = tasks.ConePlan(
        par="/r.par",
        output_dir="/o",
        alist="/a",
        out_dir=str(tmp_path / "c"),
        nodes=[(64, 250, 0)],
        gpu=True,
    )
    tables = Path(s.visage_dir or plan.out_dir) / "photometry_tables" / "ssp"
    tables.mkdir(parents=True)
    (tables / "made.npz").write_bytes(b"x")
    phot = next(
        j
        for j in tasks.lightcone_chain(plan, s).jobs
        if j.name == "photometry"
    )
    assert phot.gpus == 1 and phot.cpus == 2  # OzSTAR: at most 2 cores a GPU
    text = render(phot, tmp_path, "c")
    assert "#SBATCH --gres=gpu:1" in text and "--partition" not in text
    assert "cuda/12.6.0" in text and "export VISAGE_GPU=1" in text


def test_jobs_are_sized_for_the_default_partition():
    """Jobs without a partition line go to the default partition: size for
    it, not for the smallest node type (OzSTAR's 3 GB data-mover nodes made
    the KD-tree build run its parts one at a time)."""
    from visage.hpc import cluster as cl
    from visage.hpc import tasks

    c = cl.Cluster(
        partitions=[
            cl.Partition("datamover", cpus=16, memory_mb=4000),
            cl.Partition("skylake", cpus=36, memory_mb=191000, default=True),
            cl.Partition("milan", cpus=64, memory_mb=256500),
        ]
    )
    assert c.cpu_nodes()[0] == (36, 186, 0)
    plan = tasks.ConePlan(par="/r", output_dir="/o", alist="/a", out_dir="/c")
    plan.nodes = c.cpu_nodes()
    assert tasks.kdtree_node(plan) == (36, 186.0)


def test_an_interrupted_kdtree_build_resumes(tmp_path, monkeypatch):
    """Parts already built aren't built again: written again after an
    interruption, the build job does only what's left, all at once if it
    fits."""
    from visage.hpc import tasks
    from visage.io.kdtree_join import part_name

    gb = 1024**3
    monkeypatch.setattr(
        tasks,
        "cone_snapshot_bytes",
        lambda *a, **k: {s: int(15.6 * gb) for s in range(37, 50)},
    )
    monkeypatch.setattr(tasks, "cone_galaxies", lambda *a: 5_000_000)
    out = tmp_path / "c"
    out.mkdir()
    plan = tasks.ConePlan(
        par="/r",
        output_dir="/o",
        alist="/a",
        out_dir=str(out),
        name="g",
        nodes=[(36, 186, 0)],
    )
    kd = out / "g-kdtree.h5"
    for k in range(13):
        part = part_name(kd, k)
        if k < 4:  # built: its KD-tree there, its by-snapshot file gone
            part.write_bytes(b"x")
        else:  # still to build (part 4 was interrupted mid-way)
            Path(str(part)[:-3] + "-bysnap.h5").write_bytes(b"x")
            if k == 4:
                part.write_bytes(b"partial")
    build = tasks.lightcone_chain(
        plan, tasks.Settings(lightsage_dir="/L")
    ).jobs[1]
    text = "\n".join(build.commands)
    assert text.count("--stage build") == 9 and "part0.h5 --stage" not in text
    assert build.cpus == 9  # all nine at once
    assert all(f"part{k}.h5" in text for k in range(13))  # the join has all
