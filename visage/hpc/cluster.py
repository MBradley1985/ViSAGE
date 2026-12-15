"""What the cluster offers: is it Slurm, are we on a login or a compute
node, which accounts and partitions can we use, and their limits.

Read from Slurm's own commands (sinfo, sacctmgr), so any Slurm cluster
works; a small site profile adds what the commands can't say (OzSTAR's
module names, that its GPU nodes have no OpenGL).  Every probe is
best-effort: a missing command or a slow answer gives "unknown", never an
error.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
from dataclasses import dataclass, field

TIMEOUT_S = 15.0


@dataclass
class Partition:
    name: str
    max_time: str = ""  # Slurm's own form, e.g. "7-00:00:00" or "infinite"
    cpus: int = 0  # per node
    memory_mb: int = 0  # per node
    gpus: str = ""  # GRES, e.g. "gpu:a100:4"
    default: bool = False
    tmp_mb: int = 0  # node-local disk per node (sbatch --tmp)


@dataclass
class Site:
    """What Slurm can't tell: per-site knowledge."""

    name: str = "generic"
    python_module: str = ""  # module to load for the venv's Python
    # Each tool's environment modules, loaded after `module purge` so a job
    # never depends on what the user's shell had loaded: one compiler per
    # tool (keys: visage, sage26, lightsage).  Empty: leave the shell's.
    modules: dict = field(default_factory=dict)
    gpu_opengl: bool = True  # GPU nodes can draw with OpenGL (EGL)
    # Node-local disk for a job's scratch files: the variable naming it
    # (requested with sbatch --tmp), or "" for none.
    jobfs: str = ""
    notes: list = field(default_factory=list)


@dataclass
class Cluster:
    slurm: bool = False
    host: str = ""
    compute_node: bool = False  # inside a Slurm job
    user: str = ""
    accounts: list = field(default_factory=list)
    partitions: list = field(default_factory=list)
    site: Site = field(default_factory=Site)

    @property
    def default_partition(self) -> Partition | None:
        for p in self.partitions:
            if p.default:
                return p
        return self.partitions[0] if self.partitions else None

    def cpu_nodes(self) -> list:
        """[(cores, memory GB, local disk GB)] of the default partition, the
        one a job without a partition line runs on, for sizing jobs to fit
        its smallest node.  Only that one: not a data-mover or other special
        partition, and kept even when some of its nodes have GPUs (OzSTAR's
        skylake)."""
        p = self.default_partition
        if p is None or not (p.cpus and p.memory_mb):
            return []
        return [(p.cpus, p.memory_mb // 1024, p.tmp_mb // 1024)]

    def gpu_partitions(self) -> list:
        return [p for p in self.partitions if "gpu" in p.gpus.lower()]


def _run(cmd: list[str]) -> str:
    """A command's output, or "" if it isn't there or fails."""
    if shutil.which(cmd[0]) is None:
        return ""
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return p.stdout if p.returncode == 0 else ""


def _partitions() -> list:
    out = _run(["sinfo", "-h", "-o", "%P|%l|%c|%m|%G|%d"])
    seen: dict[str, Partition] = {}
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 5 or not parts[0]:
            continue
        raw, limit, cpus, mem, gres = parts[:5]
        tmp_i = _int(parts[5]) if len(parts) > 5 else 0
        default = raw.endswith("*")
        name = raw.rstrip("*")
        p = seen.get(name)
        cpus_i = _int(cpus)
        mem_i = _int(mem)
        if p is None:
            seen[name] = Partition(
                name,
                limit,
                cpus_i,
                mem_i,
                "" if gres in ("(null)", "") else gres,
                default,
                tmp_i,
            )
        else:  # several node types: the smallest, so a job fits any node
            p.cpus = min(p.cpus, cpus_i) if cpus_i else p.cpus
            p.memory_mb = min(p.memory_mb, mem_i) if mem_i else p.memory_mb
            p.tmp_mb = max(p.tmp_mb, tmp_i)
            if gres not in ("(null)", "") and not p.gpus:
                p.gpus = gres
    return list(seen.values())


def _int(text: str) -> int:
    digits = "".join(ch for ch in str(text) if ch.isdigit())
    return int(digits) if digits else 0


def _accounts(user: str) -> list:
    out = _run(
        [
            "sacctmgr",
            "-n",
            "-P",
            "show",
            "assoc",
            f"user={user}",
            "format=account",
        ]
    )
    found = []
    for line in out.splitlines():
        a = line.strip()
        if a and a not in found:
            found.append(a)
    return found


# Sites: matched on the host name.  OzSTAR (Swinburne): its GPU nodes carry
# the compute-only NVIDIA driver (no OpenGL/EGL), so ViSAGE draws in
# software there (found 2026-12).
SITES = (
    (
        ("tooarrana", "farnarkle", "dave", "gina"),
        Site(
            name="ozstar",
            python_module="python/3.13.1",
            # One compiler each (GSL exists only up to gcc 12.3 there).
            modules={
                "visage": ["gcc/14.2.0", "python/3.13.1"],
                # Photometry on a GPU (CuPy, cupy-cuda12x).
                "visage-gpu": ["gcc/14.2.0", "python/3.13.1", "cuda/12.6.0"],
                "sage26": [
                    "gcc/12.3.0",
                    "openmpi/4.1.5",
                    "hdf5/1.14.0",
                    "gsl/2.7",
                ],
                # LightSAGE's own (its setup.sh, which its build sources):
                # the tools run with what they were built against.
                "lightsage": [
                    "gcc/12.2.0",
                    "boost/1.81.0",
                    "openmpi/4.1.4",
                    "hdf5/1.14.0",
                    "gcccore/12.2.0",
                    "gsl/2.7",
                ],
            },
            gpu_opengl=False,
            jobfs="JOBFS",
            notes=[
                "GPU nodes have no OpenGL: ViSAGE draws on the CPU there.",
            ],
        ),
    ),
)


def _site(host: str) -> Site:
    for prefixes, site in SITES:
        if any(host.startswith(p) for p in prefixes):
            return site
    return Site()


def detect() -> Cluster:
    """What this machine's cluster offers (fields empty where unknown)."""
    host = socket.gethostname().split(".")[0]
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    slurm = shutil.which("sbatch") is not None
    c = Cluster(
        slurm=slurm,
        host=host,
        compute_node=bool(os.environ.get("SLURM_JOB_ID")),
        user=user,
        site=_site(host),
    )
    if slurm:
        c.partitions = _partitions()
        c.accounts = _accounts(user)
    return c


def describe(c: Cluster) -> list[str]:
    """Plain lines saying what was found."""
    if not c.slurm:
        return [f"{c.host}: no Slurm here (sbatch not found)"]
    node = "compute node (inside a job)" if c.compute_node else "login node"
    lines = [f"{c.site.name}, {node} {c.host}"]
    if c.accounts:
        lines.append("account(s): " + ", ".join(c.accounts))
    if c.partitions:
        bits = []
        for p in c.partitions:
            mark = "*" if p.default else ""
            gpu = f", {p.gpus}" if p.gpus else ""
            bits.append(
                f"{p.name}{mark} ({p.cpus} cores, "
                f"{p.memory_mb // 1024} GB, {p.max_time}{gpu})"
            )
        lines.append("partitions: " + "; ".join(bits))
    lines += c.site.notes
    return lines


def how_to_open(port: int) -> list[str]:
    """What to print under "Open http://localhost:PORT": on a cluster, how
    to reach the page from your own computer (it listens only on this
    machine).  Nothing elsewhere.  Cheap: environment and host name only."""
    in_job = bool(os.environ.get("SLURM_JOB_ID"))
    if not (in_job or shutil.which("sbatch")):
        return []
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or "USER"
    here = socket.getfqdn() or socket.gethostname()
    if in_job:
        login = os.environ.get("SLURM_SUBMIT_HOST") or "LOGIN_NODE"
        node = socket.gethostname().split(".")[0]
        ssh = f"ssh -N -L {port}:localhost:{port} -J {user}@{login} {user}@{node}"
        where = f"compute node {node}"
    else:
        ssh = f"ssh -N -L {port}:localhost:{port} {user}@{here}"
        where = f"login node {here}"
    if in_job:  # VS Code forwards from the machine it is connected to
        vscode = [
            f"    VS Code (Remote-SSH): connect it to {node} (through the login",
            "      node) and it forwards the port: Ports panel or Simple Browser.",
        ]
    else:
        vscode = [
            "    VS Code (Remote-SSH): it forwards the port for you; open it from",
            "      the Ports panel, or with Simple Browser.",
        ]
    return [
        f"  On a cluster ({where}): the page is only on this machine.",
        "  From your own computer:",
        *vscode,
        "    Any terminal: open a tunnel, then the address above:",
        f"      {ssh}",
    ]
