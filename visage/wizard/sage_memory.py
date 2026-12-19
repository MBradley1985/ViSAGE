"""About how much memory a SAGE26 run will need, for Launch Mode to show
before it starts (it never stops a run: tool runs are outside ViSAGE's
memory cap).

SAGE26 builds one forest at a time on each MPI rank, allocating two galaxy
arrays of one ``struct GALAXY`` (11,440 bytes: its history arrays are
fixed at 256 snapshots) per halo of the forest (sage.c, MAXGALFAC = 1, at
least 10,000).  So a rank's peak follows the largest forest it gets, on
top of a baseline that grows with the share of the box it handles; the
total grows with the number of ranks.  The coefficients below were
measured on the 2026-12 benchmark runs (every history saved, DarkSAGEMode
and DustySAGEMode on) and are meant as a guide, not a promise.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

GALAXY_BYTES = 11_440
MIN_GALAXIES = 10_000


@lru_cache(maxsize=16)
def _forests(tree_files: tuple[str, ...]) -> tuple[int, int]:
    """(total haloes, haloes in the largest forest) from the tree files'
    headers (lhalo_binary, or the TreeTable of Gadget4 trees)."""
    total = largest = 0
    for name in tree_files:
        path = Path(name)
        try:
            if h5py.is_hdf5(path):
                with h5py.File(path, "r") as f:
                    if "TreeTable" in f:
                        n = f["TreeTable/Length"][()]
                    elif "Header/TreeNHalos" in f:
                        n = f["Header/TreeNHalos"][()]
                    else:
                        continue
            else:
                with open(path, "rb") as f:
                    nf = int(np.fromfile(f, np.int32, 1)[0])
                    np.fromfile(f, np.int32, 1)
                    n = np.fromfile(f, np.int32, nf)
        except (OSError, ValueError, IndexError, KeyError):
            continue
        if len(n):
            total += int(np.sum(n, dtype=np.int64))
            largest = max(largest, int(np.max(n)))
    return total, largest


def tree_stats(cfg) -> tuple[int, int] | None:
    """(total haloes, largest forest) of the run's trees, or None."""
    from visage.io import halo_reader

    files = halo_reader._resolve_tree_files(
        Path(cfg.tree_dir),
        cfg.tree_name,
        cfg.first_file,
        cfg.last_file,
        getattr(cfg, "tree_type", ""),
    )
    if not files:
        return None
    total, largest = _forests(tuple(str(f) for f in files))
    return (total, largest) if total else None


# Fitted to the benchmark runs (2026-12): a rank's baseline (MB) grows with
# the log of its share of the haloes; the rank that builds the largest
# forest adds FOREST_SHARE of its two galaxy arrays.  Totals came within
# -24% to +48% of the measured ones.
BASE_MB = 357.0
BASE_PER_E_MB = 238.0
FOREST_SHARE = 0.39
# Without the saved histories (SaveFullSFH/MH/ICS off) runs measured ~30%
# lower.
NO_HISTORY = 0.7


def estimate(stats: tuple[int, int], ranks: int, histories: bool = True):
    """(GB in all, GB on the busiest rank) for a run on `ranks` processes,
    from the trees' (total haloes, largest forest)."""
    total, largest = stats
    ranks = max(1, int(ranks))
    per_rank = max(total / ranks, 1e4)
    base = BASE_MB + BASE_PER_E_MB * np.log(per_rank / 1e4)
    forest = (
        FOREST_SHARE
        * 2
        * GALAXY_BYTES
        * max(largest - MIN_GALAXIES, 0)
        / 1024**2
    )
    scale = 1.0 if histories else NO_HISTORY
    busiest = (base + forest) * scale
    return (base * (ranks - 1) * scale + busiest) / 1024, busiest / 1024


def describe_gb(gb: float) -> str:
    """'about 4.5 GB' (to the half GB; under 1 GB to the tenth)."""
    if gb < 1:
        return f"about {max(gb, 0.1):.1f} GB"
    return f"about {round(gb * 2) / 2:g} GB"
