"""ViSAGE's memory budget: one cap on everything it holds.

ViSAGE, its workers and the runs it starts must stay within one memory cap
(4 GB unless changed by --memory-gb or VISAGE_MEMORY_GB; 20 GB in HPC
mode, within the job's allocation), whatever the size of the box.  The fixed cost of the program
(Python, VTK, the web server) comes off the top; a reserve is kept for
drawing; the snapshot cache gets the rest.  Galaxy snapshots hold only
the columns the view needs and read the others when used
(visage.io.galaxy_reader), so what the cache holds is what decides how
much of the cap is in use.
"""

from __future__ import annotations

import os

GB = 1024**3
DEFAULT_GB = 4.0
# HPC mode (a Slurm job, or --hpc): a bigger budget, never more than this
# share of the job's memory allocation.
HPC_GB = 20.0
HPC_JOB_SHARE = 0.85
# Python, VTK, trame and the libraries before any data is loaded: measured
# at about 1 GB on every box (the 2026-12 benchmarks).
OVERHEAD_BYTES = int(1.0 * GB)
# Kept free for drawing: VTK's copies of the drawn points, frame buffers,
# HD and plots.
DRAW_RESERVE_BYTES = int(0.5 * GB)
# The snapshot cache never gets less than this, however low the cap.
MIN_CACHE_BYTES = 256 * 1024**2

_cap_gb: list[float | None] = [None]


def set_cap_gb(gb: float | None) -> None:
    """Set the cap (GB) for this session; None goes back to the default."""
    _cap_gb[0] = None if gb is None else max(0.5, float(gb))


def hpc_mode() -> bool:
    """On an HPC node: inside a Slurm job, or asked for (--hpc sets
    VISAGE_HPC)."""
    return bool(os.environ.get("SLURM_JOB_ID") or os.environ.get("VISAGE_HPC"))


def _job_memory_bytes() -> int | None:
    """The memory this job may use: its Slurm request or its cgroup limit
    (the smaller), or None if neither is known."""
    from visage import system

    found = []
    mb = os.environ.get("SLURM_MEM_PER_NODE")
    if mb and mb.isdigit():
        found.append(int(mb) * 1024**2)
    per_cpu = os.environ.get("SLURM_MEM_PER_CPU")
    cpus = os.environ.get("SLURM_CPUS_ON_NODE") or os.environ.get(
        "SLURM_CPUS_PER_TASK"
    )
    if per_cpu and per_cpu.isdigit() and cpus and cpus.isdigit():
        found.append(int(per_cpu) * int(cpus) * 1024**2)
    total = system.total_memory_bytes()  # (a cgroup limit, on Linux)
    if total:
        found.append(int(total))
    return min(found) if found else None


def cap_gb() -> float:
    """The cap in GB: as set (--memory-gb), else VISAGE_MEMORY_GB, else
    HPC_GB in HPC mode (within HPC_JOB_SHARE of the job's memory), else
    DEFAULT_GB."""
    if _cap_gb[0] is not None:
        return _cap_gb[0]
    env = os.environ.get("VISAGE_MEMORY_GB")
    if env:
        try:
            return max(0.5, float(env))
        except ValueError:
            pass
    if hpc_mode():
        job = _job_memory_bytes()
        gb = HPC_GB if job is None else min(HPC_GB, HPC_JOB_SHARE * job / GB)
        return max(DEFAULT_GB if job is None else 0.5, round(gb, 1))
    return DEFAULT_GB


def cap_bytes() -> int:
    return int(cap_gb() * GB)


# While HD is open the view needs only the current snapshot, so the
# snapshot caches shrink to it (they always keep the snapshot in use) and HD
# gets the rest of the cap (hd_mb).
_hd_open = [False]


def set_hd_open(on: bool) -> None:
    _hd_open[0] = bool(on)


def hd_open() -> bool:
    return _hd_open[0]


def cache_bytes() -> int:
    """What every snapshot cache together may hold: the cap less the fixed
    cost and the drawing reserve (only the snapshot in use while HD is
    open)."""
    if _hd_open[0]:
        return MIN_CACHE_BYTES
    return max(
        MIN_CACHE_BYTES, cap_bytes() - OVERHEAD_BYTES - DRAW_RESERVE_BYTES
    )


def hd_mb() -> int:
    """The most memory HD may use (MB): the cap less the fixed cost, the
    drawing reserve and the snapshots held now."""
    from visage.parallel.loader import held_bytes

    free = cap_bytes() - OVERHEAD_BYTES - DRAW_RESERVE_BYTES - held_bytes()
    return max(0, int(free // 1024**2))


def used_bytes() -> int:
    """Memory ViSAGE and every process it started are using now (resident
    set sizes summed), or 0 if it can't be read."""
    try:
        import psutil
    except ImportError:
        return 0
    try:
        me = psutil.Process()
        total = me.memory_info().rss
        for child in me.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return int(total)
    except (psutil.Error, OSError):
        return 0


def describe() -> str:
    """One line for the start-up report."""
    mode = "HPC mode, " if hpc_mode() and _cap_gb[0] is None else ""
    return (
        f"{mode}{cap_gb():g} GB cap (snapshots {cache_bytes() / GB:.1f} GB, "
        f"drawing {DRAW_RESERVE_BYTES / GB:.1f} GB, "
        f"program ~{OVERHEAD_BYTES / GB:.0f} GB)"
    )
