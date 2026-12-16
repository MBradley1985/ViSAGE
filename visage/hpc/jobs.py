"""Slurm jobs for ViSAGE's tasks: each stage its own job, sized for its
stage, chained with --dependency=afterok so a failed stage stops the rest.

A chain lives in its own folder (visage_jobs/<date>_<name>/) holding each
stage's script, its log, and chain.json recording what was submitted, so
"watch my jobs" (and the HPC start page) can find it again.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Job:
    """One stage: what it runs and what it needs."""

    name: str  # short, e.g. "kdtree"
    commands: list  # shell lines, run in order (set -euo pipefail)
    cpus: int = 1
    memory_gb: float = 4
    hours: float = 1.0
    gpus: int = 0
    tmp_gb: int = 0  # node-local disk (sbatch --tmp), e.g. $JOBFS
    setup: list = field(default_factory=list)  # module loads, venv, env
    note: str = ""  # one line for the review screen
    # MPI: the cores asked for as that many one-core tasks, one MPI rank
    # each (mpirun counts Slurm's tasks as its slots); else one task with
    # every core.
    mpi: bool = False

    def mem(self) -> str:
        """Slurm's --mem: whole GB as G, else MB (Slurm's plain unit)."""
        gb = self.memory_gb
        return f"{int(gb)}G" if gb == int(gb) else f"{int(round(gb * 1024))}M"

    def time_limit(self) -> str:
        minutes = max(1, int(round(self.hours * 60)))
        d, rem = divmod(minutes, 24 * 60)
        h, m = divmod(rem, 60)
        return f"{d}-{h:02d}:{m:02d}:00" if d else f"{h:02d}:{m:02d}:00"


# What a job is using, in its log once an hour and at the end: the
# memory and CPU of its processes, and the node-local scratch in use.
USAGE_LINES = r"""usage() {
  local u
  u=$(ps -u "$USER" -o rss=,pcpu= | awk '{m+=$1; c+=$2} END {printf "%.1f GB memory, %.0f%% CPU", m/1048576, c}')
  if [ -n "${JOBFS:-}" ]; then u="$u, scratch $(du -sh "$JOBFS" 2>/dev/null | cut -f1)"; fi
  echo "== $(date +%H:%M:%S) usage: $u"
}
( while sleep 3600; do usage; done ) &
_usage=$!
trap 'kill "$_usage" 2>/dev/null; usage' EXIT""".splitlines()


def render(job: Job, folder: Path, chain_name: str) -> str:
    """The sbatch script for `job` (logs to folder/<name>_%j.log)."""
    head = [
        "#!/bin/bash",
        f"#SBATCH --job-name={chain_name}-{job.name}",
        "#SBATCH --nodes=1",
        f"#SBATCH --ntasks={job.cpus if job.mpi else 1}",
        f"#SBATCH --cpus-per-task={1 if job.mpi else job.cpus}",
        f"#SBATCH --mem={job.mem()}",
        f"#SBATCH --time={job.time_limit()}",
        f"#SBATCH --output={folder / (job.name + '_%j.log')}",
    ]
    # No --partition or --account: Slurm's defaults (the user's own).
    if job.gpus:
        head.append(f"#SBATCH --gres=gpu:{job.gpus}")
    if job.tmp_gb:
        head.append(f"#SBATCH --tmp={job.tmp_gb}G")
    body = [
        "",
        f"# Made by ViSAGE (visage-hpc.sh): {job.note or job.name}",
        "set -euo pipefail",
        "export PYTHONUNBUFFERED=1 MPLBACKEND=Agg",
        # Sites set OpenMP to one thread unless told (OzSTAR's default is 1).
        "export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}",
        "unset DISPLAY",
        'echo "== $(date) on $(hostname): ' + job.name + '"',
        *USAGE_LINES,
        *job.setup,
        *job.commands,
        'echo "== $(date): done"',
        "",
    ]
    return "\n".join(head + body)


@dataclass
class Chain:
    """Stages run one after another (each waits for the one before)."""

    name: str
    jobs: list
    folder: Path | None = None
    ids: list = field(default_factory=list)

    def write(self, root: Path) -> Path:
        """Write each stage's script into a new folder under `root`."""
        stamp = time.strftime("%Y-%m-%d_%H%M%S")
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.name).strip("_")
        self.folder = Path(root) / f"{stamp}_{safe}"
        self.folder.mkdir(parents=True, exist_ok=False)
        for i, job in enumerate(self.jobs, 1):
            path = self.script_path(i, job)
            path.write_text(render(job, self.folder, safe))
            path.chmod(0o755)
        self._save()
        return self.folder

    def script_path(self, i: int, job: Job) -> Path:
        return self.folder / f"{i}_{job.name}.sh"

    def submit(self, sbatch=None) -> list:
        """Submit the stages in order, each after the one before
        (afterok); returns the job IDs.  `sbatch(args) -> stdout` is for
        tests."""
        run = sbatch or _sbatch
        self.ids = []
        for i, job in enumerate(self.jobs, 1):
            args = ["--parsable"]
            if self.ids:
                args.append(f"--dependency=afterok:{self.ids[-1]}")
            args.append(str(self.script_path(i, job)))
            out = run(args).strip()
            job_id = out.split(";")[0].split()[-1] if out else ""
            if not job_id.isdigit():
                raise RuntimeError(
                    f"sbatch gave no job ID for {job.name}: {out!r}"
                )
            self.ids.append(job_id)
        self._save()
        return self.ids

    def _save(self) -> None:
        (self.folder / "chain.json").write_text(
            json.dumps(
                dict(
                    name=self.name,
                    made=time.strftime("%Y-%m-%d %H:%M:%S"),
                    ids=self.ids,
                    jobs=[asdict(j) for j in self.jobs],
                ),
                indent=1,
            )
        )


def _sbatch(args: list[str]) -> str:
    p = subprocess.run(
        ["sbatch", *args], capture_output=True, text=True, errors="replace"
    )
    if p.returncode != 0:
        raise RuntimeError(
            "sbatch "
            + " ".join(shlex.quote(a) for a in args)
            + ": "
            + (p.stderr.strip() or p.stdout.strip())
        )
    return p.stdout


def chains(root: Path) -> list[dict]:
    """The chains made under `root`, newest first."""
    out = []
    for f in sorted(Path(root).glob("*/chain.json"), reverse=True):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        d["folder"] = str(f.parent)
        out.append(d)
    return out


def states(ids: list[str]) -> dict[str, str]:
    """Each job's Slurm state (squeue while queued/running, else sacct)."""
    if not ids:
        return {}
    found: dict[str, str] = {}
    try:
        q = subprocess.run(
            ["squeue", "-h", "-j", ",".join(ids), "-o", "%i|%T"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        for line in q.stdout.splitlines():
            i, _, st = line.partition("|")
            found[i.strip()] = st.strip()
        missing = [i for i in ids if i not in found]
        if missing:
            a = subprocess.run(
                [
                    "sacct",
                    "-n",
                    "-P",
                    "-X",
                    "-j",
                    ",".join(missing),
                    "-o",
                    "JobID,State",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            for line in a.stdout.splitlines():
                i, _, st = line.partition("|")
                found[i.strip()] = st.strip().split()[0] if st.strip() else ""
    except (OSError, subprocess.SubprocessError):
        pass
    return {i: found.get(i, "unknown") for i in ids}
