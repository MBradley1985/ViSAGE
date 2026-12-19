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
    """The size of a SAGE26 run's rank files (and its SED files: their
    columns go into the KD-tree too)."""
    total = 0
    for f in Path(output_dir).glob("*_[0-9]*.hdf5"):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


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


def cone_snapshot_bytes(
    output_dir, alist, zmax: float, exclude=(), raw=False
) -> dict:
    """{snapshot: stored bytes in the run's rank files} for the snapshots a
    cone keeps, without the columns it leaves out (fnmatch patterns).
    Sizes only, nothing read."""
    from visage.io.kdtree_join import snapshot_bytes

    try:
        keep = cone_snapshots(alist, zmax)
    except (OSError, ValueError):
        keep = None  # no snapshot list: every snapshot counts
    return snapshot_bytes(output_dir, keep, exclude, raw)


# A sage2kdtree process holds one snapshot at a time: ~1.5x its stored size
# (micro-Uchuu, 2026-12-15: 0.33-0.61 GB a process for 0.27-0.3 GB
# snapshots; 0.44 GB in the local end-to-end run).  Its speed per process, KD-tree bytes an hour: on
# OzSTAR one compressed process wrote ~24 GB/h in its first step, about
# half its work; uncompressed is ~4.5x faster (micro-Uchuu, 466 s vs 103 s).
# OzSTAR, miniUchuu (2026-12-15): 15.3-15.8 GB a build process for
# snapshots of ~15.6 GB stored; 14.7-15.0 GB for ~16.1 GB (8 at once on a
# node, 111 GB peak): ~1x, with a little room.
KDTREE_MEM_PER_BYTE = 1.05
KDTREE_MEM_BASE_GB = 0.5
# The KD-tree's two jobs (sage2kdtree --stage read / build), per process:
# reading ~0.45 GB and ~28 GB of a run's stored snapshot an hour on OzSTAR
# (miniUchuu, 2026-12-15); building is CPU-bound (~57 GB/h on a laptop
# core, compressed): limits with room.
KD_READ_GB = 0.6
# Measured (OzSTAR, miniUchuu, 13 snapshots, two processes a core): 0.45-
# 0.61 GB a process, 75% CPU, 1.0 h; three a core fills the cores.
KD_READ_PER_CORE = 3
KD_READ_GB_PER_HOUR = 21.0
# Building, measured (OzSTAR, miniUchuu, 2026-12-15): 1,050-1,100 s a part
# for ~16.1 GB stored, the same alone or 8 on a node: ~53 GB/h.
KD_BUILD_GB_PER_HOUR = 53.0


def _kd_hours(gb: float, per_hour: float, room: float = 2.0) -> float:
    """A time limit, in quarter hours, for `gb` of stored snapshots at
    `per_hour`, with `room` (x2, or less once measured)."""
    h = room * gb / per_hour
    return max(0.5, -(-h // 0.25) * 0.25)


NODE_MEM_SHARE = 0.9  # of a node's memory a job may plan to use


# ── Sizing the other lightcone jobs (measured, micro-Uchuu, 2026-12-15) ──
#
# Costs below are measured on a laptop; a job's time limit is that times one
# generous margin (HPC cores and shared filesystems are slower), in quarter
# hours.  To refine from seff once real jobs have run.
TIME_MARGIN = 10.0
# Cone (cli_lightcone, compressed): one rank.  Since LightSAGE stopped
# flushing its output every batch, more ranks are slower (micro-Uchuu: 3.6 s
# on one, 4.2 on two, 4.6 on four): rank 0 then copies every rank's file
# into one alone while the others' cores sit idle, and the ranks' files stay
# beside it.  (OzSTAR miniUchuu G09 on four ranks, before: 37% CPU busy.)
# 0.6 GB measured (micro-Uchuu; 0.44 GB a rank on OzSTAR): asks 125% of
# that, as OzSTAR's guide says.
CONE_S_PER_GALAXY = 1.23e-4
CONE_SERIAL = 0.31
CONE_MAX_RANKS = 1
CONE_GALAXIES_PER_RANK = 100_000
CONE_GB_PER_RANK = 1.5
CONE_GB_PER_RANK_COMPRESSED_KD = 0.75
# Split (one process): 16.5 s and 0.91 GB for 826,748 galaxies.
SPLIT_S_PER_GALAXY = 2.0e-5
SPLIT_BYTES_PER_GALAXY = 800
# A finished piece on disk, compressed, with magnitudes (micro-Uchuu,
# disc columns left out): ~700 bytes a galaxy.
PIECE_BYTES_PER_GALAXY = 700
# Photometry (4 workers, 194,824 galaxies): ~12 s to start each file's
# workers, 0.74 ms a galaxy on a core, ~7 s of intracluster light;
# up to 2.8 GB a worker.  A worker is worth its start with ~30k galaxies.
PHOT_START_S = 12.0
PHOT_S_PER_GALAXY = 7.4e-4
PHOT_TAIL_S = 10.0
PHOT_GB_PER_WORKER = 3.0
PHOT_MAIN_GB = 1.5  # the main process: 4.5 GB in all with one worker
PHOT_GALAXIES_PER_WORKER = 30_000
# Report (one process): 5.7 s and 0.46 GB for 826,748 galaxies; but 0.74 GB
# in all (with its shell) on micro-Uchuu G09: asks 125% of that at least.
REPORT_S_PER_GALAXY = 7.0e-6
REPORT_LEAST_GB = 0.93
REPORT_BYTES_PER_GALAXY = 120
BASE_GB = 0.5  # a Python process and its libraries


def _hours(seconds: float) -> float:
    """A time limit for work measured at `seconds` on a laptop core."""
    h = seconds * TIME_MARGIN / 3600.0
    return max(0.25, -(-h // 0.25) * 0.25)


def cone_galaxies(output_dir, alist, z, ra, dec) -> int:
    """About how many galaxies a cone over (ra, dec, z) will hold: each
    snapshot's galaxies per volume of the box times its shell's volume in
    the field (midpoint shells, Kitzbichler & White 2007, as the LightSAGE
    fork cuts them).  Rank-file metadata only.  On micro-Uchuu: 52,153
    against 49,151 and 52,955 in two 0.25 deg^2 fields to z = 0.6."""
    import h5py
    import numpy as np

    from visage.io.sage_files import is_sed_file

    counts: dict[int, int] = {}
    box = om = None
    for f in sorted(Path(output_dir).glob("*_[0-9]*.hdf5")):
        if is_sed_file(f):
            continue  # (the same galaxies, their light)
        try:
            with h5py.File(f, "r") as h:
                if box is None and "Header/Simulation" in h:
                    box = float(h["Header/Simulation"].attrs["box_size"])
                    om = float(h["Header/Simulation"].attrs["omega_matter"])
                for k in h:
                    if k.startswith("Snap_") and k[5:].isdigit():
                        g = h[k]
                        first = next(
                            (
                                d
                                for d in g.values()
                                if isinstance(d, h5py.Dataset)
                            ),
                            None,
                        )
                        if first is not None:
                            s = int(k[5:])
                            counts[s] = counts.get(s, 0) + first.shape[0]
        except OSError:
            continue
    if not counts or not box:
        return 0
    zs = 1.0 / np.atleast_1d(np.loadtxt(alist, usecols=0)) - 1.0
    # Comoving distance (Mpc/h), flat LCDM: c/H0 times the integral of
    # dz/E(z), on a fine grid (no optional packages needed to plan).
    zg = np.linspace(0.0, max(float(zs.max()), z[1]) + 0.01, 20001)
    inv_e = 1.0 / np.sqrt(om * (1 + zg) ** 3 + (1 - om))
    dg = 2997.92458 * np.concatenate(
        [[0.0], np.cumsum((inv_e[1:] + inv_e[:-1]) / 2 * np.diff(zg))]
    )

    def dc(x):
        return np.interp(x, zg, dg)

    area = np.radians(ra[1] - ra[0]) * abs(
        np.sin(np.radians(dec[1])) - np.sin(np.radians(dec[0]))
    )
    total = 0.0
    for s, n in counts.items():
        if s >= len(zs):
            continue
        lo = 0.0 if s + 1 >= len(zs) else (zs[s] + zs[s + 1]) / 2
        hi = zs[s] if s == 0 else (zs[s] + zs[s - 1]) / 2
        lo, hi = max(lo, z[0]), min(hi, z[1])
        if hi <= lo:
            continue
        vol = area / 3 * (dc(hi) ** 3 - dc(lo) ** 3)
        total += n / box**3 * vol
    return int(total)


def cone_ranks(
    galaxies: int,
    cpus: int,
    mem_gb: float,
    asked: int,
    per_rank=CONE_GB_PER_RANK,
) -> int:
    """MPI ranks for a cone: no more than are over half busy, than have
    ~100k galaxies each, than fit the node, or than asked for."""
    fit = int(NODE_MEM_SHARE * mem_gb // per_rank)
    work = max(1, galaxies // CONE_GALAXIES_PER_RANK)
    return max(1, min(CONE_MAX_RANKS, work, cpus, fit, asked))


def phot_workers(galaxies: int, cpus: int, mem_gb: float, asked: int) -> int:
    """Photometry workers: no more than have ~30k galaxies each, than fit
    the node, or than asked for."""
    fit = int((NODE_MEM_SHARE * mem_gb - BASE_GB) // PHOT_GB_PER_WORKER)
    work = max(1, galaxies // PHOT_GALAXIES_PER_WORKER)
    return max(1, min(work, cpus, fit, asked))


def _gb_for(gb: float, least: float = 0.5) -> float:
    """Memory to ask for: `gb` up to the next quarter GB (not a whole GB:
    a small job asking twice what it uses is flagged as underusing it)."""
    return -(-max(gb, least) // 0.25) * 0.25


def kdtree_node(plan) -> tuple[int, float]:
    """(cores, GB) of the node the jobs plan for: the default partition's
    (the first of plan.nodes: where a job without a partition line goes;
    not the smallest type, e.g. a 3 GB data-mover node); a modest node
    where unknown."""
    for cpus, mem, _tmp in plan.nodes or []:
        if cpus and mem:
            return cpus, float(mem)
    return 8, 64.0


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
    compress: bool = True  # the cone files (kept)
    # The temporary KD-tree (gone after the last cone), compressed: ~4x
    # smaller on disk and scratch (miniUchuu: ~0.3 TB, not ~1.2 TB), but
    # ~4.5x slower to build and the cone holds ~3-4 GB a rank of
    # decompressed chunks (sized for).  Uncompressed suits small runs.
    kd_compress: bool = True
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


def lightcone_chain(plan: ConePlan, s: Settings) -> Chain:
    """KD-tree -> per field: cone -> split by redshift -> photometry ->
    index -> validation report.  One KD-tree serves every field; it and
    its intermediate files go once the last field's cone is cut."""
    ls = Path(s.lightsage_dir)
    out = Path(plan.out_dir)
    kd = out / f"{plan.name}-kdtree.h5"
    flags = " --compress" if plan.compress else ""
    kd_flags = (" --compress" if plan.kd_compress else "") + (
        " --exclude 'Disc*'" if plan.no_disc else ""
    )
    # The KD-tree in two jobs, one part per snapshot the cone reaches (as
    # SAGE26 shares forests among its ranks, each writing its own file),
    # then joined (visage.io.kdtree_join):
    #   read:  each part's by-snapshot file (sage2kdtree --stage read), kept
    #          on the shared filesystem for the next job.  Reading waits on
    #          the filesystem (about half a core each on OzSTAR), so two
    #          processes share a core, in little memory.
    #   build: each part's KD-tree from it (--stage build), in the memory a
    #          snapshot needs, as many at once as the node holds, in even
    #          waves.
    sizes = cone_snapshot_bytes(
        plan.output_dir,
        plan.alist,
        plan.z[1],
        ("Disc*",) if plan.no_disc else (),
    )
    snaps = sorted(x for x in sizes if sizes[x] > 0) or [0]
    n = len(snaps)
    biggest = max(sizes.values() or [0]) / 1024**3  # GB, as stored
    cpus, mem_gb = kdtree_node(plan)
    from visage.io.kdtree_join import part_name

    part_files = [part_name(kd, k) for k in range(n)]
    sage2kdtree = (
        f"{_q(ls / 'scripts' / 'sage2kdtree.sh')} -s {_q(plan.output_dir)}"
        f" -p {_q(plan.par)} -a {_q(plan.alist)} --zmax {plan.z[1]:g}{kd_flags}"
    )

    def part(k, stage):
        # Into the job's log, each line tagged with its part; not the line
        # it prints for every column.
        return (
            f"({sage2kdtree} --snaps {snaps[k]} -o {_q(part_files[k])}"
            f" --stage {stage} 2>&1"
            f" | awk '!/Skipping field|Array field|Copied cosmology/"
            f' {{print "[part {k}] " $0; fflush()}}\') &'
        )

    lightsage = ["(", *module_lines(s, "lightsage")]  # in a subshell
    read_cores = max(1, min(cpus, -(-n // KD_READ_PER_CORE)))
    per = KDTREE_MEM_PER_BYTE * biggest + KDTREE_MEM_BASE_GB
    # Parts already built (their KD-tree there, their by-snapshot file gone)
    # aren't built again: an interrupted build is written and sent again.
    todo = [
        k
        for k in range(n)
        if not part_files[k].exists()
        or Path(str(part_files[k])[:-3] + "-bysnap.h5").exists()
    ] or list(range(n))
    most = max(1, min(len(todo), cpus, int(NODE_MEM_SHARE * mem_gb // per)))
    waves = -(-len(todo) // most)
    at_once = -(-len(todo) // waves)
    jobs = [
        Job(
            "kdtree-read",
            [
                f"mkdir -p {_q(out)}",
                # Stale rank files from an earlier run with more ranks
                # would be mixed into the KD-tree: ViSAGE checks first.
                f"python -W ignore -m visage.io.sage_files {_q(plan.output_dir)}",
                *lightsage,
                "pids=()",
                *(f"{part(k, 'read')}\npids+=($!)" for k in range(n)),
                'for p in "${pids[@]}"; do wait "$p"; done',
                ")",
                # Every part's file there, or the build can't start.
                *(
                    f"test -s {_q(str(f)[:-3] + '-bysnap.h5')}"
                    for f in part_files
                ),
            ],
            cpus=read_cores,
            memory_gb=_gb_for(BASE_GB + n * KD_READ_GB),
            hours=_kd_hours(biggest, KD_READ_GB_PER_HOUR),
            setup=setup_lines(s),
            note=(
                f"KD-tree, reading: {n} snapshots, {KD_READ_PER_CORE} processes"
                " a core, each its by-snapshot file"
            ),
        ),
        Job(
            "kdtree-build",
            [
                *lightsage,
                # Wave by wave: a wave's parts side by side, then the next.
                *(
                    line
                    for w in range(0, len(todo), at_once)
                    for line in (
                        "pids=()",
                        *(
                            # A half-built part from an interrupted run is
                            # removed first: each part starts clean.
                            f"rm -f {_q(part_files[k])}\n"
                            f"{part(k, 'build')}\npids+=($!)"
                            for k in todo[w : w + at_once]
                        ),
                        'for p in "${pids[@]}"; do wait "$p"; done',
                    )
                ),
                ")",
                f"python -m visage.io.kdtree_join {_q(kd)} "
                + " ".join(_q(f) for f in part_files),
            ],
            cpus=at_once,
            memory_gb=_gb_for(BASE_GB + at_once * per),
            hours=_kd_hours(waves * biggest, KD_BUILD_GB_PER_HOUR, room=1.5),
            setup=setup_lines(s),
            note=(
                f"KD-tree, building: {len(todo)} of {n} parts, {at_once} at a"
                " time"
                f" ({waves} wave{'s' if waves > 1 else ''}), then joined"
            ),
        ),
    ]
    mpirun = (
        'export LIGHTCONE_MPIRUN="mpirun -np $SLURM_NTASKS"'
        if plan.mpi
        else "unset LIGHTCONE_MPIRUN"
    )
    # The node the other jobs plan for: the smallest CPU node type.
    node_cpus, node_mem = kdtree_node(plan)
    fields = plan.fields or [(plan.name, plan.ra, plan.dec)]
    many = len(fields) > 1
    for k, (fname, ra, dec) in enumerate(fields):
        name = f"{plan.name}_{fname}" if many else plan.name
        cone = out / f"{name}.h5"
        tag = f"-{fname}" if many else ""
        n_gal = (
            cone_galaxies(plan.output_dir, plan.alist, plan.z, ra, dec)
            or CONE_GALAXIES_PER_RANK
        )
        per_rank = (
            CONE_GB_PER_RANK_COMPRESSED_KD
            if plan.kd_compress
            else CONE_GB_PER_RANK
        )
        ranks = (
            cone_ranks(n_gal, node_cpus, node_mem, plan.cores, per_rank)
            if plan.mpi
            else 1
        )
        cone_s = (
            n_gal
            * CONE_S_PER_GALAXY
            * (CONE_SERIAL + (1 - CONE_SERIAL) / ranks)
        )
        cmds = [
            mpirun,
            f"{_q(ls / 'scripts' / 'lightcone.sh')} -d {_q(kd)}"
            f" --ramin {ra[0]:g} --ramax {ra[1]:g}"
            f" --decmin {dec[0]:g} --decmax {dec[1]:g}"
            f" --zmin {plan.z[0]:g} --zmax {plan.z[1]:g}"
            f" --outdir {_q(out)} -o {_q(cone.name)}{flags}",
            # LightSAGE's run logs: kept only when the cone fails (the job
            # stops before this line).
            f"rm -rf {_q(out / 'log')}",
        ]
        if k == len(fields) - 1:
            # The last field: the KD-tree, its parts and their logs go.
            cmds.append(
                f"rm -f {_q(kd)} {_q(kd.with_name(kd.stem + '.part'))}*.h5*"
            )
        jobs.append(
            Job(
                "cone" + tag,
                cmds,
                cpus=ranks,
                mpi=plan.mpi,
                setup=module_lines(s, "lightsage"),
                memory_gb=_gb_for(ranks * per_rank),
                hours=_hours(cone_s),
                note=(
                    f"{fname}: ~{n_gal:,} galaxies, the cone over {ranks}"
                    f" MPI rank{'s' if ranks > 1 else ''}"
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
                    memory_gb=_gb_for(
                        BASE_GB + n_gal * SPLIT_BYTES_PER_GALAXY / 1e9
                    ),
                    hours=_hours(n_gal * SPLIT_S_PER_GALAXY),
                    setup=setup_lines(s),
                    note=(
                        f"{fname}: files of ~{plan.split_gb:g} GB by observed"
                        " redshift, and an index"
                    ),
                )
            )
        if plan.photometry:
            # Observing SAGE26's own light (MentariSEDOn, MentariOutput 2):
            # its spectra, carried into the cone by LightSAGE.
            phot = (
                f" --bands {plan.bands}"
                f" --sage-dir {_q(plan.output_dir)}"
                f" --alist {_q(plan.alist)} --workers $SLURM_CPUS_PER_TASK"
            )
            workers = phot_workers(n_gal, node_cpus, node_mem, plan.cores)
            # Split pieces are done one after another (workers kept).
            files = 1
            if plan.split_gb > 0:
                files = max(
                    1,
                    int(
                        -(
                            -n_gal
                            * PIECE_BYTES_PER_GALAXY
                            // (plan.split_gb * 1e9)
                        )
                    ),
                )
            phot_s = (
                PHOT_START_S
                + files * PHOT_TAIL_S
                + n_gal * PHOT_S_PER_GALAXY / workers
            )
            if split:
                pieces = _q(str(out / name)) + "_z*-*.h5"
                cmds = [
                    # Every redshift file in one process, sharing its workers
                    # (not the _histories files, which have no light).
                    f"files=$(ls {pieces} | grep -v '_histories.h5$')",
                    f"python -m visage.sed.photometry --input $files{phot}",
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
                    cpus=workers,
                    memory_gb=_gb_for(
                        PHOT_MAIN_GB + workers * PHOT_GB_PER_WORKER, 2
                    ),
                    hours=_hours(phot_s),
                    setup=setup_lines(s),
                    note=f"{fname}: photometry, {workers} worker"
                    f"{'s' if workers > 1 else ''}",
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
                    cpus=1,
                    memory_gb=_gb_for(
                        BASE_GB + n_gal * REPORT_BYTES_PER_GALAXY / 1e9,
                        REPORT_LEAST_GB,
                    ),
                    hours=_hours(n_gal * REPORT_S_PER_GALAXY + 60),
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


def _prepare_sizes(par: str) -> tuple[float, int, float]:
    """(GB a galaxy-cache worker needs, GB of node-local disk, GB a crowding
    worker needs) for preparing `par`'s run: a cache worker holds one rank
    file's columns (galaxy_cache); a crowding worker its snapshot's rows
    (prepare.workers_for, measured on OzSTAR); the halo index's scratch
    file is under a quarter of the tree files (halo_index.build).
    (3.25, 4, 2.7) when the run can't be read here."""
    try:
        import h5py

        from visage import prepare
        from visage.io import galaxy_cache, halo_reader
        from visage.io.par_reader import parse_par
        from visage.io.sage_files import galaxy_files

        cfg = parse_par(par)
        worker = max(
            3.25, 1.2 * galaxy_cache._rank_bytes(cfg.hdf5_path) / 1e9 + 0.25
        )
        rows: dict = {}
        for f in galaxy_files(cfg.hdf5_path):
            with h5py.File(f, "r") as h:
                for k in h:
                    if k.startswith("Snap_") and "Mvir" in h[k]:
                        rows[k] = rows.get(k, 0) + h[k]["Mvir"].shape[0]
        crowd = (
            prepare.WORKER_BASE_BYTES
            + prepare.WORKER_BYTES_PER_ROW * max(rows.values(), default=0)
        ) / 1024**3
        trees = halo_reader._resolve_tree_files(
            Path(cfg.tree_dir),
            cfg.tree_name,
            cfg.first_file,
            cfg.last_file,
            getattr(cfg, "tree_type", ""),
        )
        scratch = sum(Path(f).stat().st_size for f in trees) / 4 / 1e9
        return worker, max(4, int(scratch * 1.2) + 1), max(0.5, crowd)
    except Exception:
        return 3.25, 4, 2.7


# Building the galaxy cache reads Lustre: each worker is mostly waiting
# (0.4-0.6 of a core busy), so its job has 4 cores and runs two workers
# to a core (galaxy_cache.HPC_READERS_PER_CORE).
INDEX_CORES = 4


def index_chain(par: str, s: Settings, cores: int = 8) -> Chain:
    """Preparing a run, as two jobs sized to their own work, the second
    after the first: the halo index and the galaxy cache (visage --index,
    INDEX_CORES, node-local disk for the index's scratch file), then every
    snapshot's crowding (visage --prepare, one snapshot to a core: 94% of
    8 busy on miniUchuu).  Memory from the run (_prepare_sizes); ViSAGE
    uses 85% of a job's memory, so the workers' sizes come to ~125% of
    their measured peak.  Viewing later needs little."""
    from visage.io import galaxy_cache

    worker, tmp, crowd = _prepare_sizes(par)
    setup = setup_lines(s)
    index = Job(
        "index",
        [f"python -m visage --index --par {_q(par)}"],
        cpus=INDEX_CORES,
        memory_gb=int(
            -(
                -worker
                * INDEX_CORES
                * galaxy_cache.HPC_READERS_PER_CORE
                // 0.85
            )
        ),
        hours=0.3,
        tmp_gb=tmp if s.jobfs else 0,
        setup=setup,
        note="halo index and galaxy cache (reading the run's files)",
    )
    crowding = Job(
        "prepare",
        [f"python -m visage --prepare --par {_q(par)}"],
        cpus=cores,
        memory_gb=int(-(-crowd * cores // 0.85)),
        hours=0.2,
        tmp_gb=0,
        setup=setup,
        note="every snapshot's crowding, one snapshot to a core",
    )
    return Chain(Path(par).stem + "_prepare", [index, crowding])


# ── ViSAGE itself, on a compute node ─────────────────────────────────────


def viewer_chain(
    par: str,
    s: Settings,
    cores: int = 8,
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
