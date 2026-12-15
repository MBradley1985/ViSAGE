"""A lightcone as files observers can use: by observed redshift, each a few
GB, with an index that opens them as one catalogue.

A cone from a big box is tens of GB in one HDF5 file: too big to move,
open or share.  Observers think in sky area and redshift, so a cone is
split by observed redshift (``redshift_observed``: with peculiar
velocities, as a survey measures it) into files of about ``--gb`` GB each
once photometry has added its columns.  The boundaries are rounded to
0.01 in redshift, and every galaxy is in exactly one file (the last
includes its upper edge).  Each file stands alone: every column, with its
units and description, the simulation and photometry headers, and its own
redshift, RA and Dec range in its attributes.

Beside them, ``<name>.h5`` is a small HDF5 virtual file whose datasets are
the pieces' joined in order: h5py, ViSAGE or any HDF5 reader opens it as
one cone (keep it in the folder with the pieces).  ``<name>_files.json``
lists the pieces with their ranges, galaxy counts and sizes.

SAGE26's columns are stored as SAGE26 stores them (LightSAGE writes
doubles), with SAGE26's units and descriptions, when the run's rank files
are given (--sage).  After photometry, ``--index`` finishes the pieces for
release (visage.io.cone_release) and indexes them again.

    python -m visage.io.cone_split cone.h5 [--gb 3.5] [--sage DIR]  # split
    python -m visage.io.cone_split --index cone.h5 [--sage DIR]     # finish
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

KEY = "redshift_observed"
TARGET_GB = 3.5
# Photometry adds magnitude columns after the split: ~16% on a GAMA-band
# cone (micro-Uchuu, 11 bands both frames, AGN and ICS light); sized for it.
GROWTH = 1.2
STEP = 0.01  # boundaries rounded to this in redshift


def piece_name(name: str, lo: float, hi: float) -> str:
    return f"{name}_z{lo:.2f}-{hi:.2f}.h5"


def _rows(f: h5py.File) -> int:
    return int(f[KEY].shape[0])


def edges_for(z: np.ndarray, per_piece: int) -> list[float]:
    """Redshift boundaries, rounded to STEP, so each piece holds about
    `per_piece` galaxies (rounding moves a boundary by under STEP)."""
    lo = np.floor(z.min() / STEP) * STEP
    hi = np.ceil(z.max() / STEP + 1e-9) * STEP
    lo, hi = round(float(lo), 2), round(float(hi), 2)
    if len(z) <= per_piece:
        return [lo, hi]
    zs = np.sort(z)
    edges = [lo]
    for k in range(per_piece, len(zs), per_piece):
        e = round(float(np.round(zs[k] / STEP) * STEP), 2)
        if e > edges[-1] + STEP / 2 and e < hi - STEP / 2:
            edges.append(e)
    edges.append(hi)
    return edges


def _filters(d: h5py.Dataset) -> dict:
    """create_dataset keywords keeping `d`'s compression."""
    if d.compression:
        return dict(
            compression=d.compression,
            compression_opts=d.compression_opts,
            shuffle=bool(d.shuffle),
            chunks=True,
        )
    return {}


def _copy_attrs(src, dst) -> None:
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def split(
    path: str | Path,
    gb: float = TARGET_GB,
    growth: float = GROWTH,
    keep: bool = False,
    progress=print,
    sage_dir=None,
) -> list[Path]:
    """Split the cone at `path` into redshift files beside it; the pieces.
    The cone itself is removed once every piece is written and their
    galaxies add up to its own (unless `keep`)."""
    from visage.io import cone_release as rel

    path = Path(path)
    name = path.stem
    folder = path.parent
    sage = rel.sage_columns(sage_dir)
    size = path.stat().st_size
    with h5py.File(path, "r", locking=False) as f:
        n = _rows(f)
        z = f[KEY][()].astype(float)
        per_gal = size / max(n, 1) * growth
        per_piece = max(1, int(gb * 1024**3 / per_gal))
        edges = edges_for(z, per_piece)
        masks = []
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            last = i == len(edges) - 2
            masks.append((z >= lo) & ((z <= hi) if last else (z < hi)))
        assert sum(int(m.sum()) for m in masks) == n, "pieces miss galaxies"
        paths = [
            folder / piece_name(name, lo, hi)
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        progress(
            f"Splitting {path.name} ({n:,} galaxies, {size / 1e9:.1f} GB)"
            f" into {len(paths)} files by {KEY}: "
            + ", ".join(
                f"{lo:.2f}-{hi:.2f}"
                for lo, hi in zip(edges, edges[1:], strict=False)
            )
        )
        outs = [h5py.File(p, "w") for p in paths]
        try:
            for out, m, lo, hi, i in zip(
                outs,
                masks,
                edges[:-1],
                edges[1:],
                range(len(paths)),
                strict=True,
            ):
                _copy_attrs(f, out)
                out.attrs["PieceRedshiftKey"] = KEY
                out.attrs["PieceRedshiftRange"] = np.array([lo, hi])
                out.attrs["PieceIndex"] = i
                out.attrs["PieceCount"] = len(paths)
                out.attrs["PieceOf"] = path.name
                out.attrs["PieceGalaxies"] = int(m.sum())
            for key, d in f.items():
                if isinstance(d, h5py.Group):
                    for out in outs:
                        f.copy(d, out, name=key)
                    continue
                if d.ndim == 0 or d.shape[0] != n:
                    for out in outs:
                        f.copy(d, out, name=key)
                    continue
                col = d[()].astype(
                    rel.sage_dtype(key, d.dtype, sage), copy=False
                )
                for out, m in zip(outs, masks, strict=True):
                    o = out.create_dataset(key, data=col[m], **_filters(d))
                    _copy_attrs(d, o)
                    rel.label(o, key, sage)
                del col
            for out, m in zip(outs, masks, strict=True):
                for c, lab in (("ra", "PieceRA"), ("dec", "PieceDec")):
                    if c in out and m.any():
                        v = out[c][()]
                        out.attrs[lab] = np.array(
                            [float(v.min()), float(v.max())]
                        )
        finally:
            for out in outs:
                out.close()
    got = 0
    for p in paths:
        with h5py.File(p, "r") as g:
            got += _rows(g)
    if got != n:
        raise RuntimeError(f"the pieces hold {got:,} galaxies, the cone {n:,}")
    if not keep:
        path.unlink()
    index(folder / f"{name}.h5", paths)
    return paths


def pieces_of(index_path: str | Path) -> list[Path]:
    """The pieces beside an index (or where a cone was), in redshift order."""
    index_path = Path(index_path)
    found = sorted(
        (
            p
            for p in index_path.parent.glob(f"{index_path.stem}_z*-*.h5")
            if not p.stem.endswith("_histories")
        ),
        key=lambda p: float(p.stem.rsplit("_z", 1)[1].split("-")[0]),
    )
    return found


def _join(out, key, d, files, counts, n) -> None:
    """A virtual dataset `key` in `out`: the files' own, end to end."""
    layout = h5py.VirtualLayout(shape=(n, *d.shape[1:]), dtype=d.dtype)
    a = 0
    for p, c in zip(files, counts, strict=True):
        layout[a : a + c] = h5py.VirtualSource(
            "./" + p.name, key, shape=(c, *d.shape[1:])
        )
        a += c
    v = out.create_virtual_dataset(key, layout)
    _copy_attrs(d, v)


def index(
    index_path: str | Path,
    pieces: list[Path] | None = None,
    sums: dict | None = None,
) -> Path:
    """Write the virtual file joining `pieces` (default: those beside it),
    and their histories files where they have them, and the list of files
    (with `sums`, their SHA-256).  Run again after photometry: the index
    then has its columns too."""
    from visage.io.cone_release import histories_path

    index_path = Path(index_path)
    pieces = list(pieces) if pieces is not None else pieces_of(index_path)
    if not pieces:
        raise FileNotFoundError(f"no pieces beside {index_path}")
    sums = sums or {}
    hists = [histories_path(p) for p in pieces]
    if not all(h.exists() for h in hists):
        hists = []
    handles = [h5py.File(p, "r", locking=False) for p in pieces]
    try:
        counts = [_rows(h) for h in handles]
        n = sum(counts)
        first = handles[0]
        tmp = index_path.with_name(f".{index_path.name}.{os.getpid()}")
        with h5py.File(tmp, "w", libver=("earliest", "v114")) as out:
            _copy_attrs(first, out)
            for k in (
                "PieceRedshiftRange",
                "PieceIndex",
                "PieceGalaxies",
                "PieceRA",
                "PieceDec",
            ):
                if k in out.attrs:
                    del out.attrs[k]
            out.attrs["Pieces"] = [p.name for p in pieces]
            for key, d in first.items():
                if (
                    isinstance(d, h5py.Group)
                    or d.ndim == 0
                    or d.shape[0] != counts[0]
                ):
                    first.copy(d, out, name=key)
                    continue
                # Only columns every piece has (photometry runs piece by piece).
                if not all(key in h for h in handles):
                    continue
                _join(out, key, d, pieces, counts, n)
            if hists:  # the histories, joined the same way
                with h5py.File(hists[0], "r", locking=False) as h0:
                    for key, d in h0.items():
                        if key in out or not isinstance(d, h5py.Dataset):
                            continue
                        _join(out, key, d, hists, counts, n)
        os.replace(tmp, index_path)
        files = [
            dict(
                file=p.name,
                galaxies=c,
                bytes=p.stat().st_size,
                **{
                    k: [float(x) for x in h.attrs[a]]
                    for k, a in (
                        ("redshift", "PieceRedshiftRange"),
                        ("ra", "PieceRA"),
                        ("dec", "PieceDec"),
                    )
                    if a in h.attrs
                },
                **({"sha256": sums[p.name]} if p.name in sums else {}),
                **{
                    kind: {
                        "file": q.name,
                        "bytes": q.stat().st_size,
                        **({"sha256": sums[q.name]} if q.name in sums else {}),
                    }
                    for kind, q in (
                        ("histories", histories_path(p)),
                        ("fits", p.with_suffix(".fits")),
                    )
                    if q.exists()
                },
            )
            for p, h, c in zip(pieces, handles, counts, strict=True)
        ]
    finally:
        for h in handles:
            h.close()
    listing = index_path.with_name(index_path.stem + "_files.json")
    listing.write_text(
        json.dumps(
            dict(
                index=index_path.name,
                redshift=KEY,
                galaxies=n,
                files=files,
                note=(
                    "Each file stands alone; open the index (in this folder) "
                    "to read them as one catalogue."
                ),
            ),
            indent=1,
        )
    )
    return index_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="python -m visage.io.cone_split",
        description="Split a lightcone into files by observed redshift, "
        "with an index that opens them as one.",
    )
    p.add_argument("cone", help="The cone (or, with --index, its index)")
    p.add_argument("--gb", type=float, default=TARGET_GB, help="File size")
    p.add_argument(
        "--growth",
        type=float,
        default=GROWTH,
        help="Growth expected from photometry still to come (1 if done)",
    )
    p.add_argument("--keep", action="store_true", help="Keep the whole cone")
    p.add_argument(
        "--index",
        action="store_true",
        help="After photometry: finish the pieces for release, index again",
    )
    p.add_argument("--sage", help="The SAGE26 run's output folder")
    p.add_argument("--lightsage", help="The LightSAGE checkout (its version)")
    p.add_argument("--workers", type=int, help="Pieces finished at a time")
    a = p.parse_args(argv)
    if a.index:
        from visage.io import cone_release as rel

        pieces = pieces_of(a.cone)
        sums = rel.finish(pieces, a.sage, a.lightsage, a.workers)
        path = index(a.cone, pieces, sums)
        listing = json.loads(
            path.with_name(path.stem + "_files.json").read_text()
        )
        meta, table = rel.read_header(pieces[0])
        print(f"Index: {path}")
        print(f"README: {rel.readme(path, listing, meta, table)}")
        return
    pieces = split(a.cone, a.gb, a.growth, a.keep, sage_dir=a.sage)
    for piece in pieces:
        print(f"  {piece.name}  {piece.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
