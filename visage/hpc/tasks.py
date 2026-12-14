"""ViSAGE's tasks as Slurm job chains: what each stage runs and the
resources it asks for.  The terminal (and later the HPC start page) asks
the questions; this turns the answers into jobs (visage.hpc.jobs).

Resources are first guesses from what was measured (2026-12, miniUchuu and
Millennium on OzSTAR) and are shown for editing before anything is
submitted.
"""

from __future__ import annotations

import json
import os
import shlex
from dataclasses import asdict, dataclass, field
from pathlib import Path

from visage.hpc.jobs import Chain, Job

# ── Settings, asked once and kept ────────────────────────────────────────


def settings_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".config"
    )
    return Path(base) / "visage" / "hpc.json"


@dataclass
class Settings:
    venv: str = ""  # the venv visage-hpc.sh made
    visage_dir: str = ""  # the ViSAGE clone
    sage26_dir: str = ""
    lightsage_dir: str = ""
    jobs_dir: str = ""  # where chains are written
    python_module: str = ""
    modules: dict = field(default_factory=dict)  # the site's, per tool
    jobfs: str = ""  # the site's node-local disk variable (e.g. JOBFS)
    runs: list = field(default_factory=list)  # .par files used before

    @classmethod
    def load(cls) -> Settings:
        try:
            d = json.loads(settings_path().read_text())
        except (OSError, ValueError):
            return cls()
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self) -> None:
        p = settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=1))


def module_lines(s: Settings, tool: str) -> list[str]:
    """Shell lines that give a job `tool`'s environment modules, alone: a
    purge first (the user's own modules can clash, e.g. another Python's
    numpy on PYTHONPATH), then the site's set.  For LightSAGE its wrapper
    scripts are told to keep them.  None where the site sets none."""
    mods = (s.modules or {}).get(tool)
    if not mods:
        if tool == "visage" and s.python_module:
            return [f"module load {shlex.quote(s.python_module)}"]
        return []
    out = [
        # `module` is a shell function: defined from the site's profile if
        # the job's shell lacks it, and run without `set -u` (Lmod reads
        # variables that may be unset).
        "type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1",
        "set +u",
        "module purge >/dev/null 2>&1 || true",
        "module load " + " ".join(shlex.quote(m) for m in mods),
        "set -u",
    ]
    if tool == "lightsage":
        out.append("export LIGHTSAGE_KEEP_MODULES=1")
    return out


def setup_lines(s: Settings) -> list[str]:
    """Shell lines that give a job ViSAGE's Python."""
    out = module_lines(s, "visage")
    if s.venv:
        out.append(
            f"source {shlex.quote(str(Path(s.venv) / 'bin' / 'activate'))}"
        )
    return out


def _q(path) -> str:
    return shlex.quote(str(path))


def _gb(nbytes: float, least: int = 10) -> int:
    return max(least, int(-(-nbytes // 1024**3)))


def run_bytes(output_dir) -> int:
    """The size of a SAGE26 run's rank files."""
    total = 0
    for f in Path(output_dir).glob("*_[0-9]*.hdf5"):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


def tree_bytes(par) -> int:
    """The size of a run's merger tree files (0 if unknown)."""
    try:
        from visage.io.halo_reader import _resolve_tree_files
        from visage.io.par_reader import parse_par

        cfg = parse_par(par)
        files = _resolve_tree_files(
            cfg.tree_dir,
            cfg.tree_name,
            cfg.first_file,
            cfg.last_file,
            cfg.tree_type,
        )
        return sum(Path(f).stat().st_size for f in files)
    except Exception:
        return 0


# ── Lightcone: KD-tree -> cone -> photometry -> report ────────────────────


@dataclass
class ConePlan:
    par: str  # the SAGE26 run's .par
    output_dir: str  # its output folder (rank files)
    alist: str
    out_dir: str  # where the cone goes
    name: str = "cone"
    ra: tuple = (0.0, 12.0)
    dec: tuple = (0.0, 5.0)
    z: tuple = (0.0, 0.6)
    bands: str = (
        "kids_u,kids_g,kids_r,kids_i,sdss_u,sdss_g,sdss_r,sdss_i,sdss_z,galex_fuv,galex_nuv"
    )
    mpi: bool = True
    compress: bool = True
    # Leave out DarkSAGE's per-annulus disc arrays (Disc*): ~70% of a
    # DarkSAGE run's KD-tree and cone, unused by photometry and validation
    # (the histories are kept).  Needs the LightSAGE fork's --exclude.
    no_disc: bool = True
    photometry: bool = True
    report: bool = True
    cores: int = 16


def lightcone_chain(plan: ConePlan, s: Settings) -> Chain:
    ls = Path(s.lightsage_dir)
    out = Path(plan.out_dir)
    cone = out / f"{plan.name}.h5"
    kd = out / f"{plan.name}-kdtree.h5"
    flags = " --compress" if plan.compress else ""
    kd_flags = flags + (" --exclude 'Disc*'" if plan.no_disc else "")
    # sage2kdtree's three intermediate files (each about the run's size)
    # on node-local disk where the site has it; only the KD-tree on the
    # shared filesystem.
    tmpdir = f' --tmpdir "${s.jobfs}"' if s.jobfs else ""
    tmp_gb = _gb(3 * run_bytes(plan.output_dir)) if s.jobfs else 0
    jobs = [
        Job(
            "kdtree",
            [
                f"mkdir -p {_q(out)}",
                # Stale rank files from an earlier run with more ranks
                # would be mixed into the KD-tree: ViSAGE checks first.
                f"python -W ignore -m visage.io.sage_files {_q(plan.output_dir)}",
                # Then LightSAGE's own environment.
                *module_lines(s, "lightsage"),
                f"{_q(ls / 'scripts' / 'sage2kdtree.sh')} -s {_q(plan.output_dir)}"
                f" -p {_q(plan.par)} -a {_q(plan.alist)} -o {_q(kd)}"
                f" --zmax {plan.z[1]:g}{kd_flags}{tmpdir}",
            ],
            cpus=1,
            memory_gb=32,
            hours=12,
            tmp_gb=tmp_gb,
            setup=setup_lines(s),
            note="sage2kdtree (one core): only the snapshots the cone reaches",
        ),
    ]
    mpirun = (
        'export LIGHTCONE_MPIRUN="mpirun -np $SLURM_NTASKS"'
        if plan.mpi
        else "unset LIGHTCONE_MPIRUN"
    )
    base = out / plan.name
    jobs.append(
        Job(
            "cone",
            [
                mpirun,
                f"{_q(ls / 'scripts' / 'lightcone.sh')} -d {_q(kd)}"
                f" --ramin {plan.ra[0]:g} --ramax {plan.ra[1]:g}"
                f" --decmin {plan.dec[0]:g} --decmax {plan.dec[1]:g}"
                f" --zmin {plan.z[0]:g} --zmax {plan.z[1]:g}"
                f" --outdir {_q(out)} -o {_q(cone.name)}{flags}",
                # The KD-tree and its intermediate files, as big as the run.
                f"rm -f {_q(kd)} {_q(str(base) + '-bysnap.h5')}"
                f" {_q(str(base) + '-depthfirstordered.h5')}"
                f" {_q(out / ('out_' + plan.name + '-depthfirstordered.h5'))}",
            ],
            cpus=plan.cores if plan.mpi else 1,
            mpi=plan.mpi,
            setup=module_lines(s, "lightsage"),
            memory_gb=64,
            hours=4,
            note=(
                f"the cone over {plan.cores} MPI ranks"
                if plan.mpi
                else "the cone (one process)"
            ),
        )
    )
    if plan.photometry:
        jobs.append(
            Job(
                "photometry",
                [
                    f"python -m visage.sed.photometry --input {_q(cone)}"
                    f" --bands {plan.bands} --frame both"
                    " --dust-model charlot_fall --dust-emission"
                    f" --alist {_q(plan.alist)} --workers $SLURM_CPUS_PER_TASK",
                ],
                cpus=plan.cores,
                memory_gb=max(16, int(plan.cores * 1.5) + 4),
                hours=6,
                setup=setup_lines(s),
                note=f"photometry on {plan.cores} cores (FSPS grids cached)",
            )
        )
    if plan.report:
        jobs.append(
            Job(
                "report",
                [
                    f"python -m visage --validate --par {_q(plan.par)}"
                    f" --validate-cone {_q(cone)}"
                    f" --validate-out {_q(out / (plan.name + '_validation.pdf'))}",
                ],
                cpus=4,
                memory_gb=32,
                hours=1,
                setup=setup_lines(s),
                note="validation report (PDF + numbers)",
            )
        )
    return Chain(plan.name, jobs)


# ── A SAGE26 box ─────────────────────────────────────────────────────────


def sage26_chain(
    par: str,
    s: Settings,
    ranks: int = 16,
    memory_gb: int = 0,
    hours: float = 24,
) -> Chain:
    """SAGE26 on `ranks` MPI processes (memory from its own estimate when
    not given)."""
    if not memory_gb:
        memory_gb = sage26_memory_gb(par, ranks) or 64
    job = Job(
        "sage26",
        [
            *module_lines(s, "sage26"),
            f"cd {_q(s.sage26_dir)}",
            # One rank to each Slurm task.
            f"mpirun -np $SLURM_NTASKS ./sage {_q(par)}",
        ],
        cpus=ranks,
        mpi=True,
        memory_gb=memory_gb,
        hours=hours,
        note=f"SAGE26 on {ranks} MPI ranks",
    )
    return Chain(Path(par).stem, [job])


def sage26_memory_gb(par: str, ranks: int) -> int:
    """SAGE26's memory for this run (its estimate, with room), or 0."""
    try:
        from visage.io.par_reader import parse_par
        from visage.wizard import sage_memory

        stats = sage_memory.tree_stats(parse_par(par))
        if not stats:
            return 0
        total, _ = sage_memory.estimate(stats, ranks)
        return max(8, int(total * 1.3) + 2)
    except Exception:
        return 0


# ── A validation report on its own; the halo index; a bench ─────────────


def report_chain(par: str, cone: str, out: str, s: Settings) -> Chain:
    cmd = f"python -m visage --validate --validate-out {_q(out)}"
    if par:
        cmd += f" --par {_q(par)}"
    if cone:
        cmd += f" --validate-cone {_q(cone)}"
    job = Job(
        "report",
        [cmd],
        cpus=4,
        memory_gb=32,
        hours=1,
        setup=setup_lines(s),
        note="validation report",
    )
    return Chain(Path(out).stem, [job])


def index_chain(par: str, s: Settings, cores: int = 16) -> Chain:
    """visage --prepare: the halo index, the galaxy cache and every
    snapshot's crowding, one snapshot to a core (3.25 GB a core: a worker
    on a miniUchuu snapshot peaked at 2.31 GB), so viewing later needs
    little."""
    job = Job(
        "prepare",
        [f"python -m visage --prepare --par {_q(par)}"],
        cpus=cores,
        memory_gb=int(3.25 * cores),
        hours=0.5,
        tmp_gb=4 if s.jobfs else 0,
        setup=setup_lines(s),
        note="prepare the run once: halo index, galaxy cache, crowding",
    )
    return Chain(Path(par).stem + "_prepare", [job])


# ── ViSAGE itself, on a compute node ─────────────────────────────────────


def viewer_chain(
    par: str,
    s: Settings,
    cores: int = 16,
    memory_gb: int = 64,
    hours: float = 4,
    port: int = 8765,
) -> Chain:
    """ViSAGE serving its page on a compute node; reach it through an SSH
    tunnel (tunnel_command, once the job is running)."""
    job = Job(
        "viewer",
        [
            f'echo "ViSAGE on $(hostname), port {port}"',
            f"python -m visage --par {_q(par)} --port {port} --no-browser",
        ],
        cpus=cores,
        memory_gb=memory_gb,
        hours=hours,
        # Node-local disk for its scratch copies (glow crowding).
        tmp_gb=4 if s.jobfs else 0,
        setup=setup_lines(s),
        note=f"ViSAGE on a compute node (port {port})",
    )
    return Chain(Path(par).stem + "_viewer", [job])


def tunnel_command(
    user: str, login_host: str, node: str, port: int = 8765
) -> str:
    """The command to run on your own computer to open ViSAGE running on
    `node`: the page listens only on the node itself, so the tunnel jumps
    through the login node to it."""
    return (
        f"ssh -N -L {port}:localhost:{port} -J {user}@{login_host} {user}@{node}"
        f"    then open http://localhost:{port}"
    )
