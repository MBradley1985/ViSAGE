"""ViSAGE's memory budget: one cap on everything it holds.

ViSAGE, its workers and the runs it starts must stay within one memory cap
(4 GB unless changed by --memory-gb, VISAGE_MEMORY_GB or the app's
setting), whatever the size of the box.  The fixed cost of the program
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


def cap_gb() -> float:
    """The cap in GB: as set, else VISAGE_MEMORY_GB, else DEFAULT_GB."""
    if _cap_gb[0] is not None:
        return _cap_gb[0]
    env = os.environ.get("VISAGE_MEMORY_GB")
    if env:
        try:
            return max(0.5, float(env))
        except ValueError:
            pass
    return DEFAULT_GB


def cap_bytes() -> int:
    return int(cap_gb() * GB)


def cache_bytes() -> int:
    """What every snapshot cache together may hold: the cap less the fixed
    cost and the drawing reserve."""
    return max(
        MIN_CACHE_BYTES, cap_bytes() - OVERHEAD_BYTES - DRAW_RESERVE_BYTES
    )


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
    return (
        f"{cap_gb():g} GB cap (snapshots {cache_bytes() / GB:.1f} GB, "
        f"drawing {DRAW_RESERVE_BYTES / GB:.1f} GB, "
        f"program ~{OVERHEAD_BYTES / GB:.0f} GB)"
    )
