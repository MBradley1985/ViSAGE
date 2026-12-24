"""ViSAGE's memory budget: one cap on everything it holds.

ViSAGE, its workers and the runs it starts must stay within one memory cap
(4 GB unless changed by --memory-gb or VISAGE_MEMORY_GB; in a Slurm job,
85% of the job's allocation, so what is asked for is used; 20 GB with
--hpc elsewhere), whatever the size of the box.  The fixed cost of the
program
(Python, VTK, the web server) comes off the top; a reserve is kept for
drawing; the snapshot cache gets the rest.  Galaxy snapshots hold only
the columns the view needs and read the others when used
(visage.io.galaxy_reader), so what the cache holds is what decides how
much of the cap is in use.
"""

from __future__ import annotations

import os
import sys

GB = 1024**3
DEFAULT_GB = 4.0
# HPC mode.  In a Slurm job the cap is this share of the job's memory
# allocation (the rest is margin for the libraries' own buffers): HPC
# centres expect what a job asks for to be used.  With --hpc outside Slurm
# (no allocation to go by) it is HPC_GB, within that share of the RAM.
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
# Measured on miniUchuu (OzSTAR, 2026-12): a snapshot held takes ~44 bytes
# per object (galaxy or halo; the same at every box size) plus its halo
# KD-tree's 32 bytes a halo (~16 per object: half are haloes), reading and
# preparing it peaks at ~3.4 times that (whole columns read for the cut,
# the crowding, the halo KD-tree), and VTK's copies for drawing take ~50-55
# bytes per point drawn.  Kept a little generous.
BYTES_PER_OBJECT = 60
LOAD_PEAK_FACTOR = 3.5
DRAW_BYTES_PER_POINT = 64
# On a Mac the graphics driver's copies of the drawn points are in the
# memory the cap counts (shared with the GPU): 480-670 bytes a point
# (M4, VTK 9.5 Gaussian splats, 2026-12-24), not counted elsewhere.
MAC_DRAW_BYTES_PER_POINT = 640
# Drawing may take this share of the cap: a model with more points draws
# a sample of them (visage.scene.dilution), ~2 million on a 4 GB Mac.
DRAW_SHARE = 0.3

_cap_gb: list[float | None] = [None]


def set_cap_gb(gb: float | None) -> None:
    """Set the cap (GB) for this session; None goes back to the default."""
    _cap_gb[0] = None if gb is None else max(0.5, float(gb))


def hpc_mode() -> bool:
    """On an HPC node: inside a Slurm job, or asked for (--hpc sets
    VISAGE_HPC)."""
    return bool(os.environ.get("SLURM_JOB_ID") or os.environ.get("VISAGE_HPC"))


def in_slurm_job() -> bool:
    return bool(os.environ.get("SLURM_JOB_ID"))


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
    """The cap in GB: as set (--memory-gb), else VISAGE_MEMORY_GB, else in
    a Slurm job HPC_JOB_SHARE of its allocation, else with --hpc HPC_GB
    (within that share of the RAM), else DEFAULT_GB."""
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
        if job is None:
            return HPC_GB
        share = HPC_JOB_SHARE * job / GB
        gb = share if in_slurm_job() else min(HPC_GB, share)
        return max(0.5, round(gb, 1))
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


# The biggest snapshot loaded so far: what drawing it and loading the next
# one take is set aside from the snapshot cache.
_largest = {"bytes": 0, "points": 0}


def note_snapshot(nbytes: int, points: int) -> None:
    """A snapshot was loaded: remember the biggest."""
    _largest["bytes"] = max(_largest["bytes"], int(nbytes))
    _largest["points"] = max(_largest["points"], int(points))


def forget_snapshots() -> None:
    _largest["bytes"] = _largest["points"] = 0


def draw_bytes_per_point() -> int:
    """Memory one drawn point takes, as the cap counts it."""
    return (
        MAC_DRAW_BYTES_PER_POINT
        if sys.platform == "darwin"
        else (DRAW_BYTES_PER_POINT)
    )


def drawable_points(cap: int | None = None) -> int:
    """The most points (galaxies and haloes) drawn at once within the cap
    (bytes; default this session's); a snapshot with more draws a
    sample."""
    cap = cap_bytes() if cap is None else int(cap)
    return int(DRAW_SHARE * cap) // draw_bytes_per_point()


def _draw_bytes(points: int, cap: int | None = None) -> int:
    drawn = min(int(points), drawable_points(cap))
    return max(DRAW_RESERVE_BYTES, draw_bytes_per_point() * drawn)


def draw_reserve() -> int:
    """Kept for drawing: VTK's (and on a Mac the graphics driver's) copies
    of the biggest snapshot's points drawn, frame buffers, plots (never
    under DRAW_RESERVE_BYTES)."""
    return _draw_bytes(_largest["points"])


def load_reserve() -> int:
    """Kept for loading a snapshot: its peak beyond what it then holds."""
    return int((LOAD_PEAK_FACTOR - 1.0) * _largest["bytes"])


def need_bytes(points: int, cap: int | None = None) -> int:
    """The least memory a model whose biggest snapshot has `points`
    objects needs: the program, drawing that snapshot (or the sample of it
    the cap draws), and holding it while
    the next one loads (the cache then holds just the one in use)."""
    held = BYTES_PER_OBJECT * int(points)
    return int(
        OVERHEAD_BYTES
        + _draw_bytes(points, cap)
        + (LOAD_PEAK_FACTOR + 1.0) * held
    )


class TooBig(RuntimeError):
    """A model needs more memory than the cap allows."""

    def __init__(self, name: str, need: int, points: int) -> None:
        self.need_gb = need / GB
        self.cap_gb = cap_gb()
        # The smallest whole cap it fits (a bigger cap draws more of it).
        suggest = int(self.cap_gb) + 1
        while need_bytes(points, suggest * GB) > suggest * GB:
            suggest += 1
        super().__init__(
            f"{name} needs about {self.need_gb:.1f} GB of memory to show in "
            f"full (its biggest snapshot has {points:,} galaxies and "
            f"haloes), more than ViSAGE's {self.cap_gb:g} GB cap.  Run it "
            f"with --memory-gb {suggest} (if this machine has that much "
            f"free), or on an HPC node."
        )


def cache_bytes() -> int:
    """What every snapshot cache together may hold: the cap less the fixed
    cost, drawing and loading the biggest snapshot (only the snapshot in
    use while HD is open)."""
    if _hd_open[0]:
        return MIN_CACHE_BYTES
    return max(
        MIN_CACHE_BYTES,
        cap_bytes() - OVERHEAD_BYTES - draw_reserve() - load_reserve(),
    )


def hd_mb() -> int:
    """The most memory HD may use (MB): the cap less the fixed cost, the
    drawing reserve and the snapshots held now."""
    from visage.parallel.loader import held_bytes

    free = (
        cap_bytes()
        - OVERHEAD_BYTES
        - draw_reserve()
        - load_reserve()
        - held_bytes()
    )
    return max(0, int(free // 1024**2))


def process_bytes(proc) -> int:
    """Memory one process (a psutil.Process) holds.  On macOS its physical
    footprint, what Activity Monitor shows and memory pressure counts:
    the resident size also counts freed pages the allocator keeps for
    reuse (an HD build worker: 1.6 GB resident, 0.15 GB footprint), which
    the system takes back when it needs them.  Elsewhere the resident
    size."""
    if sys.platform == "darwin":
        try:
            import ctypes

            buf = (ctypes.c_uint64 * 64)()  # rusage_info_v2 fits
            lib = ctypes.CDLL("/usr/lib/libproc.dylib")
            if lib.proc_pid_rusage(int(proc.pid), 2, ctypes.byref(buf)) == 0:
                return int(buf[9])  # ri_phys_footprint: after a 16-byte uuid
        except Exception:
            pass
    return int(proc.memory_info().rss)


def used_bytes() -> int:
    """Memory ViSAGE and every process it started are using now: in a
    Slurm job, what its cgroup holds that can't be given back (shared
    memory and tmpfs files count there, and the job is killed by that
    count); else each one's process_bytes summed; 0 if neither can be
    read."""
    from visage import system

    if in_slurm_job():
        # The job's cgroup counts ViSAGE and all it started, as Slurm
        # does: no walk through every process on the node (~1.5 s a call
        # on OzSTAR, dozens of calls opening a big box).
        held = system.cgroup_memory_in_use()
        if held:
            return int(held)
    total = 0
    try:
        import psutil

        me = psutil.Process()
        total = process_bytes(me)
        for child in me.children(recursive=True):
            try:
                total += process_bytes(child)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:  # psutil missing, or a process gone
        total = 0
    return int(total)


def describe() -> str:
    """One line for the start-up report."""
    mode = "HPC mode, " if hpc_mode() and _cap_gb[0] is None else ""
    return (
        f"{mode}{cap_gb():g} GB cap (snapshots {cache_bytes() / GB:.1f} GB, "
        f"drawing {DRAW_RESERVE_BYTES / GB:.1f} GB, "
        f"program ~{OVERHEAD_BYTES / GB:.0f} GB)"
    )
