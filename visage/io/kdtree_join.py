"""A cone's KD-tree built in parts, one per core, and joined.

sage2kdtree works one snapshot at a time, and its snapshots don't depend
on each other.  So, as SAGE26 shares a box's forests among its MPI ranks
and each rank writes its own file, the snapshots a cone needs are shared
out in contiguous blocks of about equal size, and one sage2kdtree process
per block (``--snaps A-B``) writes its own part, side by side.

join() then writes the KD-tree LightSAGE's cone reads, without copying
the parts: its long columns (``data/*``, ``lightcone/data``) are HDF5
virtual datasets running through the parts in snapshot order, and each
snapshot's small tree (``lightcone/snapshotNNN``) is copied in with its
cell offsets moved to where its part starts.  Keep the parts in the
KD-tree's folder; they go with it.

    python -m visage.io.kdtree_join out-kdtree.h5 part0.h5 part1.h5 ...
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np


def snapshot_bytes(
    output_dir, keep=None, exclude=(), raw=False
) -> dict[int, int]:
    """Stored bytes of each snapshot over the run's rank files and SAGE26's
    SED files beside them (their columns go into the KD-tree too; `raw`: as
    numbers, uncompressed), without the columns left out (fnmatch
    patterns); only `keep` if given.  Sizes only, nothing read."""
    import fnmatch

    sizes: dict[int, int] = {}
    from visage.io.sage_files import run_files

    for f in run_files(output_dir, sed=True):
        try:
            with h5py.File(f, "r") as h:
                for key in h:
                    if not key.startswith("Snap_") or not key[5:].isdigit():
                        continue
                    s = int(key[5:])
                    if keep is not None and s not in keep:
                        continue
                    for name, d in h[key].items():
                        if isinstance(d, h5py.Dataset) and not any(
                            fnmatch.fnmatch(name, p) for p in exclude
                        ):
                            sizes[s] = sizes.get(s, 0) + (
                                d.size * d.dtype.itemsize
                                if raw
                                else d.id.get_storage_size()
                            )
        except OSError:
            continue
    return sizes


def blocks(sizes: dict[int, int], n: int) -> list[tuple[int, int]]:
    """Contiguous snapshot ranges (first, last), at most `n`, of about
    equal size: the largest block is as small as contiguous blocks allow."""
    snaps = sorted(s for s in sizes if sizes[s] > 0)
    if not snaps:
        return []
    n = max(1, min(n, len(snaps)))
    w = [sizes[s] for s in snaps]

    def cut(limit):
        out, start, acc = [], 0, 0
        for i, x in enumerate(w):
            if acc and acc + x > limit:
                out.append((start, i - 1))
                start, acc = i, 0
            acc += x
        out.append((start, len(w) - 1))
        return out

    lo, hi = max(w), sum(w)
    while lo < hi:  # the smallest largest-block that needs <= n blocks
        mid = (lo + hi) // 2
        if len(cut(mid)) <= n:
            hi = mid
        else:
            lo = mid + 1
    return [(snaps[a], snaps[b]) for a, b in cut(lo)]


def part_name(kdtree: Path, k: int) -> Path:
    return kdtree.with_name(f"{kdtree.stem}.part{k}.h5")


def _virtual(out, key, parts, rows, shape_tail, dtype, attrs) -> None:
    n = int(sum(rows))
    layout = h5py.VirtualLayout(shape=(n, *shape_tail), dtype=dtype)
    a = 0
    for p, c in zip(parts, rows, strict=True):
        if c:
            layout[a : a + c] = h5py.VirtualSource(
                "./" + p.name, key, shape=(c, *shape_tail), dtype=dtype
            )
        a += c
    v = out.create_virtual_dataset(key, layout)
    for k, val in attrs.items():
        v.attrs[k] = val


def join(kdtree: str | Path, parts: list[Path]) -> Path:
    """Write `kdtree` from `parts` (in snapshot order; each holds its own
    snapshots, the rest empty)."""
    kdtree = Path(kdtree)
    parts = [Path(p) for p in parts]
    if any(p.parent != kdtree.parent for p in parts):
        raise ValueError("the parts must be in the KD-tree's folder")
    hs = [h5py.File(p, "r", locking=False) for p in parts]
    try:
        counts = np.array([h["snapshot_counts"][()] for h in hs], np.uint64)
        if ((counts > 0).sum(0) > 1).any():
            raise ValueError("two parts hold the same snapshot")
        total = counts.sum(0)
        displs = np.concatenate([[0], np.cumsum(total)]).astype(np.uint64)
        rows = counts.sum(1).astype(np.int64)
        start = np.concatenate([[0], np.cumsum(rows)[:-1]]).astype(np.uint64)
        tmp = kdtree.with_name(f".{kdtree.name}.{os.getpid()}")
        with h5py.File(tmp, "w", libver=("earliest", "v114")) as out:
            first = hs[0]
            for k, v in first.attrs.items():
                out.attrs[k] = v
            for key in first:
                if key in (
                    "data",
                    "lightcone",
                    "snapshot_counts",
                    "snapshot_displs",
                ):
                    continue
                first.copy(first[key], out, name=key)
            out["snapshot_counts"] = total
            out["snapshot_displs"] = displs
            g = out.create_group("data")
            for key, d in first["data"].items():
                _virtual(
                    out,
                    f"data/{key}",
                    parts,
                    rows,
                    d.shape[1:],
                    d.dtype,
                    d.attrs,
                )
            lc = out.create_group("lightcone")
            d = first["lightcone/data"]
            _virtual(
                out,
                "lightcone/data",
                parts,
                rows,
                d.shape[1:],
                d.dtype,
                d.attrs,
            )
            for name in first["lightcone"]:
                if name == "data":
                    continue
                s = int(name.replace("snapshot", ""))
                owner = int(np.argmax(counts[:, s])) if total[s] else 0
                hs[owner].copy(hs[owner][f"lightcone/{name}"], lc, name=name)
                offs = lc[f"{name}/cell_offs"]
                if total[s]:
                    offs[...] = offs[()] + start[owner]
                else:  # empty: where it would start, as one process writes
                    offs[...] = np.full(offs.shape, displs[s], offs.dtype)
            del g
        os.replace(tmp, kdtree)
    finally:
        for h in hs:
            h.close()
    return kdtree


def plan_parts(
    output_dir, alist, zmax: float, exclude=(), workers=None, cap_gb=None
) -> list[str]:
    """How to build a cone's KD-tree here, side by side: sage2kdtree --snaps
    ranges ("A-B"), one process each, of about equal size.  As many as
    there are workers and snapshots, and as fit in the memory cap: a
    process holds one snapshot at a time (KDTREE_MEM_PER_BYTE x its stored
    size + KDTREE_MEM_BASE_GB, measured).  [] when the sizes can't be read
    (the caller then builds it in one process)."""
    from visage import system
    from visage.hpc.tasks import (
        KDTREE_MEM_BASE_GB,
        KDTREE_MEM_PER_BYTE,
        cone_snapshot_bytes,
    )
    from visage.utils import budget

    sizes = cone_snapshot_bytes(output_dir, alist, zmax, exclude)
    sizes = {k: v for k, v in sizes.items() if v > 0}
    if not sizes:
        return []
    per_gb = KDTREE_MEM_PER_BYTE * max(sizes.values()) / 1024**3
    per_gb += KDTREE_MEM_BASE_GB
    cap = budget.cap_gb() if cap_gb is None else cap_gb
    n = min(
        system.workers() if workers is None else workers,
        len(sizes),
        max(1, int(cap // per_gb)),
    )
    return [f"{a}-{b}" for a, b in blocks(sizes, n)]


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--plan"]:
        # python -m visage.io.kdtree_join --plan OUTPUT_DIR ALIST ZMAX
        #   [PATTERN ...]: the parts' --snaps ranges, one a line.
        out, alist, zmax, *exclude = argv[1:]
        for r in plan_parts(out, alist, float(zmax), exclude):
            print(r)
        return
    p = argparse.ArgumentParser(
        prog="python -m visage.io.kdtree_join",
        description="Join a KD-tree built in parts (sage2kdtree --snaps).",
    )
    p.add_argument("kdtree", help="The KD-tree to write")
    p.add_argument("parts", nargs="+", help="Its parts, in snapshot order")
    a = p.parse_args(argv)
    print(f"KD-tree: {join(a.kdtree, [Path(x) for x in a.parts])}")


if __name__ == "__main__":
    main()
