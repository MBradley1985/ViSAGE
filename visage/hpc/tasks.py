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


# The KD-tree against the snapshots it holds (micro-Uchuu rehearsal: 10.7 GB
# from 9.5 GB of compressed rank files), and sage2kdtree's scratch: one
# by-snapshot file (its "Phase 1 (Direct)"; the older three-file route is
# gone), compressed like the KD-tree and about its size, with room.
KDTREE_PER_BYTE = 1.15
KDTREE_SCRATCH = 1.3


def cone_snapshots(alist, zmax: float) -> set[int]:
    """The snapshots sage2kdtree --zmax keeps: z <= zmax and the next above."""
    import numpy as np

    a = np.atleast_1d(np.loadtxt(alist, usecols=0))
    z = 1.0 / a - 1.0
    keep = {int(i) for i in np.flatnonzero(z <= zmax)}
    above = np.flatnonzero(z > zmax)
    if above.size:
        keep.add(int(above.max()))
    return keep


def cone_snapshot_bytes(output_dir, alist, zmax: float, exclude=()) -> dict:
    """{snapshot: stored bytes in the run's rank files} for the snapshots a
    cone keeps, without the columns it leaves out (fnmatch patterns).
    Sizes only, nothing read."""
    from visage.io.kdtree_join import snapshot_bytes

    try:
        keep = cone_snapshots(alist, zmax)
    except (OSError, ValueError):
        keep = None  # no snapshot list: every snapshot counts
    return snapshot_bytes(output_dir, keep, exclude)


def kdtree_bytes(output_dir, alist, zmax: float, exclude=()) -> int:
    """About how big a cone's KD-tree will be."""
    sizes = cone_snapshot_bytes(output_dir, alist, zmax, exclude)
    return int(sum(sizes.values()) * KDTREE_PER_BYTE)


# A sage2kdtree process holds one snapshot at a time: up to about twice its
# stored size (micro-Uchuu, 2026-12-15: 0.33-0.61 GB a process for 0.27 GB
# snapshots), plus room.  Its speed per process, KD-tree bytes an hour: on
# OzSTAR one compressed process wrote ~24 GB/h in its first step, about
# half its work; uncompressed is ~4.5x faster (micro-Uchuu, 466 s vs 103 s).
KDTREE_MEM_PER_BYTE = 2.0
KDTREE_MEM_BASE_GB = 0.5
KDTREE_GB_PER_HOUR = {True: 12.0, False: 50.0}  # compressed or not
NODE_MEM_SHARE = 0.9  # of a node's memory a job may plan to use


def kdtree_parts(sizes: dict, cpus: int, mem_gb: float) -> list:
    """Snapshot blocks for a KD-tree built in parts, one process each.

    As many processes as the node's cores and memory allow, at most one per
    snapshot; then the fewest that still give the shortest time (blocks of
    unequal size leave cores idle)."""
    from visage.io.kdtree_join import blocks

    if not sizes:
        return []
    per = KDTREE_MEM_PER_BYTE * max(sizes.values()) / 1024**3
    per += KDTREE_MEM_BASE_GB
    most = max(1, min(len(sizes), cpus, int(NODE_MEM_SHARE * mem_gb // per)))

    def longest(bl):
        return max(
            sum(sizes.get(s, 0) for s in range(a, b + 1)) for a, b in bl
        )

    options = [blocks(sizes, n) for n in range(1, most + 1)]
    best = min(longest(bl) for bl in options)
    for bl in options:  # the fewest processes within 2% of the best
        if longest(bl) <= best * 1.02:
            return bl
    return options[-1]


def kdtree_node(plan) -> tuple[int, float]:
    """(cores, GB) of the node a KD-tree job plans for: the smallest CPU node
    type with the local disk it needs; a modest node where unknown."""
    fit = [
        (mem, cpus)
        for cpus, mem, tmp in (plan.nodes or [])
        if cpus and mem and (tmp >= plan.kd_tmp_gb or not plan.kd_tmp_gb)
    ]
    if not fit:
        return 8, 64.0
    mem, cpus = min(fit)
    return cpus, float(mem)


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
    # Several sky fields from one KD-tree: [(name, (ra0, ra1), (dec0, dec1))]
    # (e.g. GAMA's G09, G12, G15); empty = one field, this plan's ra/dec.
    fields: list = field(default_factory=list)
    # The cone in files of about this many GB by observed redshift, with an
    # index opening them as one (visage.io.cone_split); 0 = one file.
    split_gb: float = 3.5
    photometry: bool = True
    report: bool = True
    cores: int = 16
    # The cluster's CPU node types, [(cores, memory GB, local disk GB)], for
    # sizing jobs to fit them (visage.hpc.cluster); empty = unknown.
    nodes: list = field(default_factory=list)
    kd_tmp_gb: int = 0  # set while planning


def lightcone_chain(plan: ConePlan, s: Settings) -> Chain:
    """KD-tree -> per field: cone -> split by redshift -> photometry ->
    index -> validation report.  One KD-tree serves every field; it and
    its intermediate files go once the last field's cone is cut."""
    ls = Path(s.lightsage_dir)
    out = Path(plan.out_dir)
    kd = out / f"{plan.name}-kdtree.h5"
    flags = " --compress" if plan.compress else ""
    kd_flags = flags + (" --exclude 'Disc*'" if plan.no_disc else "")
    # sage2kdtree's by-snapshot scratch file on node-local disk where the
    # site has it; only the KD-tree on the shared filesystem.
    tmpdir = f' --tmpdir "${s.jobfs}"' if s.jobfs else ""
    # Only the snapshots the cone reaches, without the columns left out
    # (the whole run would ask for several TB).
    sizes = cone_snapshot_bytes(
        plan.output_dir,
        plan.alist,
        plan.z[1],
        ("Disc*",) if plan.no_disc else (),
    )
    kd_bytes = sum(sizes.values()) * KDTREE_PER_BYTE
    plan.kd_tmp_gb = _gb(KDTREE_SCRATCH * kd_bytes) if s.jobfs else 0
    # Built in parts, one process per block of snapshots, as SAGE26 shares
    # forests among its ranks (each writes its own file); then joined.
    cpus, mem_gb = kdtree_node(plan)
    parts = kdtree_parts(sizes, cpus, mem_gb) or [(0, 10**6)]
    per_gb = KDTREE_MEM_PER_BYTE * max(sizes.values() or [0]) / 1024**3
    per_gb += KDTREE_MEM_BASE_GB
    longest = max(
        sum(sizes.get(x, 0) for x in range(a, b + 1)) for a, b in parts
    )
    hours = max(
        1.0,
        1.5
        * longest
        * KDTREE_PER_BYTE
        / 1024**3
        / KDTREE_GB_PER_HOUR[bool(plan.compress)],
    )
    from visage.io.kdtree_join import part_name

    part_files = [part_name(kd, k) for k in range(len(parts))]
    build = [
        # LightSAGE's environment in a subshell: ViSAGE's stays for the join.
        "(",
        *module_lines(s, "lightsage"),
        "pids=()",
    ]
    for k, (a, b) in enumerate(parts):
        build += [
            f"{_q(ls / 'scripts' / 'sage2kdtree.sh')} -s {_q(plan.output_dir)}"
            f" -p {_q(plan.par)} -a {_q(plan.alist)} -o {_q(part_files[k])}"
            f" --zmax {plan.z[1]:g} --snaps {a}-{b}{kd_flags}{tmpdir}"
            f" > {_q(str(part_files[k]) + '.log')} 2>&1 &",
            "pids+=($!)",
        ]
    build += [
        'for p in "${pids[@]}"; do wait "$p"; done',
        ")",
        *(f"tail -n 8 {_q(str(f) + '.log')}" for f in part_files),
        f"python -m visage.io.kdtree_join {_q(kd)} "
        + " ".join(_q(f) for f in part_files),
    ]
    jobs = [
        Job(
            "kdtree",
            [
                f"mkdir -p {_q(out)}",
                # Stale rank files from an earlier run with more ranks
                # would be mixed into the KD-tree: ViSAGE checks first.
                f"python -W ignore -m visage.io.sage_files {_q(plan.output_dir)}",
                *build,
            ],
            cpus=len(parts),
            memory_gb=max(4, int(-(-len(parts) * per_gb // 1))),
            hours=round(hours + 0.49),
            tmp_gb=plan.kd_tmp_gb,
            setup=setup_lines(s),
            note=(
                f"sage2kdtree in {len(parts)} parts, one core each"
                f" (snapshots {', '.join(f'{a}-{b}' for a, b in parts)}),"
                " then joined"
            ),
        ),
    ]
    mpirun = (
        'export LIGHTCONE_MPIRUN="mpirun -np $SLURM_NTASKS"'
        if plan.mpi
        else "unset LIGHTCONE_MPIRUN"
    )
    base = out / plan.name
    fields = plan.fields or [(plan.name, plan.ra, plan.dec)]
    many = len(fields) > 1
    for k, (fname, ra, dec) in enumerate(fields):
        name = f"{plan.name}_{fname}" if many else plan.name
        cone = out / f"{name}.h5"
        tag = f"-{fname}" if many else ""
        cmds = [
            mpirun,
            f"{_q(ls / 'scripts' / 'lightcone.sh')} -d {_q(kd)}"
            f" --ramin {ra[0]:g} --ramax {ra[1]:g}"
            f" --decmin {dec[0]:g} --decmax {dec[1]:g}"
            f" --zmin {plan.z[0]:g} --zmax {plan.z[1]:g}"
            f" --outdir {_q(out)} -o {_q(cone.name)}{flags}",
        ]
        if k == len(fields) - 1:
            # The last field: the KD-tree and its intermediate files (as
            # big as the run) go.
            cmds.append(
                f"rm -f {_q(kd)} {_q(kd.with_name(kd.stem + '.part'))}*.h5*"
                f" {_q(str(base) + '-bysnap.h5')}"
                f" {_q(str(base) + '-depthfirstordered.h5')}"
                f" {_q(out / ('out_' + plan.name + '-depthfirstordered.h5'))}"
            )
        jobs.append(
            Job(
                "cone" + tag,
                cmds,
                cpus=plan.cores if plan.mpi else 1,
                mpi=plan.mpi,
                setup=module_lines(s, "lightsage"),
                memory_gb=64,
                hours=4,
                note=(
                    f"{fname}: the cone over {plan.cores} MPI ranks"
                    if plan.mpi
                    else f"{fname}: the cone (one process)"
                ),
            )
        )
        split = plan.split_gb > 0
        # The pieces finished for release (visage.io.cone_release), side by
        # side within the job's cores and memory, and indexed again.
        finish = (
            f"python -m visage.io.cone_split --index {_q(cone)}"
            f" --sage {_q(plan.output_dir)} --lightsage {_q(str(ls))}"
        )
        if split:
            jobs.append(
                Job(
                    "split" + tag,
                    [
                        f"python -m visage.io.cone_split {_q(cone)}"
                        f" --gb {plan.split_gb:g} --sage {_q(plan.output_dir)}",
                        # Without photometry, finished for release now.
                        *([] if plan.photometry else [finish]),
                    ],
                    cpus=1,
                    memory_gb=32,
                    hours=3,
                    setup=setup_lines(s),
                    note=(
                        f"{fname}: files of ~{plan.split_gb:g} GB by observed"
                        " redshift, and an index"
                    ),
                )
            )
        if plan.photometry:
            phot = (
                " --bands " + plan.bands + " --frame both"
                " --dust-model charlot_fall --dust-emission"
                f" --alist {_q(plan.alist)} --workers $SLURM_CPUS_PER_TASK"
            )
            if split:
                pieces = _q(str(out / name)) + "_z*-*.h5"
                cmds = [
                    # Each redshift file in turn, each over every core.
                    f"for f in {pieces}; do",
                    '  case "$f" in *_histories.h5) continue;; esac',
                    f'  python -m visage.sed.photometry --input "$f"{phot}',
                    "done",
                    # Finished for release and indexed again, with the
                    # magnitudes.
                    finish,
                ]
            else:
                cmds = [
                    f"python -m visage.sed.photometry --input {_q(cone)}{phot}"
                ]
            jobs.append(
                Job(
                    "photometry" + tag,
                    cmds,
                    cpus=plan.cores,
                    memory_gb=max(16, int(plan.cores * 1.5) + 4),
                    hours=6,
                    setup=setup_lines(s),
                    note=f"{fname}: photometry on {plan.cores} cores",
                )
            )
        if plan.report:
            jobs.append(
                Job(
                    "report" + tag,
                    [
                        f"python -m visage --validate --par {_q(plan.par)}"
                        f" --validate-cone {_q(cone)}"
                        f" --validate-out {_q(out / (name + '_validation.pdf'))}",
                    ],
                    cpus=4,
                    memory_gb=32,
                    hours=1,
                    setup=setup_lines(s),
                    note=f"{fname}: validation report (PDF + numbers)",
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
