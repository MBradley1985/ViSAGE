"""The galaxy files of one SAGE run, read as a single catalogue.

A serial SAGE run writes ``model_0.hdf5``.  An MPI run with N ranks writes
one file per rank, ``model_0.hdf5`` … ``model_<N-1>.hdf5``, each holding the
forests that rank processed (spread across the whole box), plus a master
``model.hdf5`` of external links.  Reading only ``model_0`` would show 1/N
of the galaxies.

``open_snapshot`` hides the difference: it yields one group for a
snapshot.  For a single file that is the real HDF5 group; for an MPI run
it is a MergedGroup that joins every rank's rows in rank order, so
``grp[name]``, ``np.asarray(grp[name])`` and row indexing behave as if
SAGE had written one file.  A galaxy's row index (``sage_indices``) is
therefore its position in that concatenation.
"""

from __future__ import annotations

import re
import sys
import threading
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import h5py
import numpy as np

LIGHTCONE_UNSUPPORTED = ("DarkSAGE", "DustySAGE")


def is_side_file(path: str | Path) -> bool:
    """A file SAGE26 writes beside each rank file, not a rank file:
    <FileNameGalaxies>_sed_<task>.hdf5 (MentariSEDOn: the same Snap_N groups
    and rows, the galaxies' light) and <FileNameGalaxies>_histories_<task>.hdf5
    (the history bins Mentari needs but the SaveFull* toggles leave out,
    there only while Mentari runs or after it failed)."""
    return re.search(r"_(sed|histories)_\d+$", Path(path).stem) is not None


def sed_file(rank_file: str | Path) -> Path | None:
    """The SED file beside rank file ``rank_file``, if SAGE26 wrote one."""
    p = Path(rank_file)
    m = re.match(r"^(.*)_(\d+)$", p.stem)
    if not m:
        return None
    q = p.with_name(f"{m.group(1)}_sed_{m.group(2)}{p.suffix}")
    return q if q.is_file() else None


def first_files(folder: str | Path) -> list[Path]:
    """The first rank file (<name>_0.hdf5) of each run in ``folder``, not
    SAGE26's SED or histories files."""
    return sorted(
        f for f in Path(folder).glob("*_0.hdf5") if not is_side_file(f)
    )


def run_files(folder: str | Path, sed: bool = False) -> list[Path]:
    """Every rank file of every run in ``folder`` (galaxy_files: never one
    an earlier run with more ranks left behind), and with ``sed`` each one's
    SED file where SAGE26 wrote one.  A run missing some of its rank files
    (crashed, or still being written) is left out, not an error: callers
    size and plan from what is there."""
    out = []
    for first in first_files(folder):
        try:
            files = galaxy_files(first)
        except OSError:
            continue
        for f in files:
            out.append(f)
            if sed and (s := sed_file(f)) is not None:
                out.append(s)
    return out


def galaxy_files(first: str | Path) -> list[Path]:
    """Every rank file of the run whose first file is ``first`` (cached per
    file: see _galaxy_files)."""
    first = Path(first)
    try:
        st = first.stat()
        key = (str(first), st.st_mtime_ns, st.st_size)
    except OSError:
        return _galaxy_files(first)
    hit = _RANK_FILES.get(key)
    if hit is None:
        hit = _RANK_FILES[key] = tuple(_galaxy_files(first))
    return list(hit)


# galaxy_files reads the first file's header; lean snapshots ask on every
# column they read.
_RANK_FILES: dict[tuple, tuple] = {}


def _galaxy_files(first: str | Path) -> list[Path]:
    """Every rank file of the run whose first file is ``first``.

    The rank count comes from ``Header/Misc/num_cores`` in the first file,
    so files left behind by an earlier run with more ranks are ignored.
    Older outputs without that attribute fall back to the unbroken run of
    ``<name>_0``, ``<name>_1``, … files on disk.
    """
    first = Path(first)
    m = re.match(r"^(.*)_(\d+)$", first.stem)
    if not m or int(m.group(2)) != 0:
        return [first]
    base = first.with_name(m.group(1))

    def _rank(i: int) -> Path:
        return base.with_name(f"{base.name}_{i}{first.suffix}")

    n = None
    try:
        with h5py.File(first, "r") as f:
            misc = f.get("Header/Misc")
            if misc is not None and "num_cores" in misc.attrs:
                n = int(misc.attrs["num_cores"])
    except OSError:
        return [first]
    if n is not None and n >= 1:
        files = [_rank(i) for i in range(n)]
        missing = [p.name for p in files if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{first.name} says the run used {n} MPI ranks, but "
                f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
                f"missing from {first.parent}"
            )
        return files
    files = [first]
    while _rank(len(files)).is_file():
        files.append(_rank(len(files)))
    return files


class MergedDataset:
    """One column of a snapshot, joined across rank files (read on use).

    Its type and shape come from the first rank and the rows each rank
    holds; the column is opened in the other rank files only when its
    values are read (each lookup is a metadata read, slow on a parallel
    filesystem with many rank files), and checked then."""

    def __init__(
        self,
        parts: list[h5py.Dataset] | None = None,
        *,
        groups=None,
        name: str | None = None,
        rows: list[int] | None = None,
    ) -> None:
        if parts is not None:  # opened already
            groups, name, rows = None, None, [p.shape[0] for p in parts]
            first = parts[0]
        else:
            first = groups[0][name]
        self._open = parts
        self._groups, self._name = groups, name
        self._offsets = np.cumsum([0] + list(rows))
        self.attrs = first.attrs
        self.dtype = first.dtype
        self.shape = (int(self._offsets[-1]), *first.shape[1:])
        self.ndim = len(self.shape)

    @property
    def _parts(self) -> list[h5py.Dataset]:
        if self._open is None:
            parts = [g.get(self._name) for g in self._groups]
            for k, part in enumerate(parts):
                if (
                    not isinstance(part, h5py.Dataset)
                    or part.dtype != self.dtype
                    or part.shape[1:] != self.shape[1:]
                    or part.shape[0] != self._offsets[k + 1] - self._offsets[k]
                ):
                    raise ValueError(
                        f"rank file {k} has a different {self._name!r} "
                        "from the first (a run written by another SAGE?)"
                    )
            self._open = parts
        return self._open

    def __len__(self) -> int:
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        from visage.io import rank_reads

        # Many rank files: read in parallel (the same array).
        out = rank_reads.whole(self._parts)
        if out is None:
            out = np.concatenate([np.asarray(p) for p in self._parts])
        return out if dtype is None else out.astype(dtype)

    def _rows(self, rows) -> np.ndarray:
        """Global row indices -> values, in the order asked for."""
        rows = np.asarray(rows, dtype=np.int64)
        rows = np.where(rows < 0, rows + len(self), rows)
        rank = np.searchsorted(self._offsets, rows, side="right") - 1
        out = np.empty((len(rows), *self.shape[1:]), dtype=self.dtype)
        for r in np.unique(rank):
            sel = np.nonzero(rank == r)[0]
            local = rows[sel] - self._offsets[r]
            # h5py wants increasing, unique indices.
            uniq, inverse = np.unique(local, return_inverse=True)
            out[sel] = self._parts[r][uniq][inverse]
        return out

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        if isinstance(key, (int, np.integer)):
            vals = self._rows([key])[0]
        elif isinstance(key, slice):
            vals = self._rows(np.arange(len(self))[key])
        elif key is Ellipsis:
            vals = np.asarray(self)
        else:
            vals = self._rows(key)
        if not rest:
            return vals
        if isinstance(key, (int, np.integer)):
            return vals[rest]
        return vals[(slice(None), *rest)]


class MergedGroup:
    """A snapshot group joined across rank files.  Only columns every rank
    wrote with the same shape and type are offered."""

    def __init__(self, groups: list[h5py.Group]) -> None:
        # The columns as the first rank wrote them; how many rows each rank
        # holds, from one column (every galaxy column has one row per
        # galaxy).  A column whose first rank differs from that (not one
        # row per galaxy) is opened in every rank now, as before.
        self._cols: dict[str, MergedDataset] = {}
        self._groups = groups
        self.offsets = None
        first = {
            name: ds
            for name, ds in groups[0].items()
            if isinstance(ds, h5py.Dataset) and ds.ndim >= 1
        }
        if not first:
            return
        ref = "Mvir" if "Mvir" in first else next(iter(first))
        rows = []
        for g in groups:
            d = g.get(ref)
            rows.append(d.shape[0] if isinstance(d, h5py.Dataset) else -1)
        if min(rows) >= 0:
            self.offsets = np.cumsum([0] + rows)
        for name, ds in first.items():
            if ds.shape[0] == rows[0] and min(rows) >= 0:
                self._cols[name] = MergedDataset(
                    groups=groups, name=name, rows=rows
                )
                continue
            parts = [g.get(name) for g in groups]
            if all(
                isinstance(p, h5py.Dataset)
                and p.shape[1:] == ds.shape[1:]
                and p.dtype == ds.dtype
                for p in parts
            ):
                self._cols[name] = MergedDataset(parts)

    def read(self, names, rows=None) -> dict:
        """Several one-row-per-galaxy columns at once, whole or at `rows`
        (any order): read rank file by rank file in parallel when there
        are many (one visit to each file for all of them), else column by
        column.  The same values either way."""
        from visage.io import rank_reads
        from visage.io.galaxy_reader import read_rows

        names = list(names)
        columns = {n: self._pieces(n) for n in names}
        if rows is None:
            got = rank_reads.read(columns)
        else:
            rows = np.asarray(rows, dtype=np.int64)
            order = np.argsort(rows, kind="stable")
            got = rank_reads.read(columns, rows[order])
            if got is not None:
                for n, v in got.items():
                    back = np.empty_like(v)
                    back[order] = v
                    got[n] = back
        if got is not None:
            for n, v in got.items():
                ds = self._cols[n]
                if v.dtype != ds.dtype or v.shape[1:] != ds.shape[1:]:
                    raise ValueError(
                        f"a rank file has a different {n!r} from the "
                        "first (a run written by another SAGE?)"
                    )
            return got
        if rows is None:
            return {n: np.asarray(self._cols[n]) for n in names}
        return {n: read_rows(self._cols[n], rows) for n in names}

    def _pieces(self, name) -> list:
        """A column's [(file, dataset, rows)], rank by rank, without
        opening it in every rank file here (the workers do, in parallel)."""
        from visage.io import rank_reads

        ds = self._cols[name]
        if ds._open is not None or ds._groups is None:
            return rank_reads.pieces(ds._parts)
        rows = np.diff(ds._offsets)
        return [
            (g.file.filename, f"{g.name}/{name}", int(n))
            for g, n in zip(ds._groups, rows, strict=True)
        ]

    def __contains__(self, name) -> bool:
        return name in self._cols

    def __getitem__(self, name) -> MergedDataset:
        return self._cols[name]

    def get(self, name, default=None):
        return self._cols.get(name, default)

    def keys(self):
        return self._cols.keys()

    def items(self):
        return self._cols.items()

    def __iter__(self):
        return iter(self._cols)

    def __len__(self) -> int:
        return len(self._cols)


def stale_rank_files(first: str | Path) -> list[Path]:
    """Rank files left beside ``first`` by an earlier run with more ranks.

    ViSAGE ignores them (see ``galaxy_files``), but LightSAGE's sage2kdtree
    reads every file in the folder, giving a cone with duplicated galaxies
    whose newer fields are zero."""
    first = Path(first)
    m = re.match(r"^(.*)_0$", first.stem)
    if not m:
        return []
    n = len(galaxy_files(first))
    ranks = (
        re.match(rf"^{re.escape(m.group(1))}_(\d+)$", f.stem)
        for f in first.parent.glob(f"{m.group(1)}_*{first.suffix}")
    )
    return sorted(
        first.with_name(f"{r.group(0)}{first.suffix}")
        for r in ranks
        if r and int(r.group(1)) >= n
    )


def is_dataset(obj) -> bool:
    """True for an HDF5 dataset or a MergedDataset."""
    return isinstance(obj, (h5py.Dataset, MergedDataset))


@contextmanager
def open_snapshot(first: str | Path, snap_num: int):
    """Yield snapshot ``snap_num`` of the run as one group (the real HDF5
    group for a single file, a MergedGroup for an MPI run), or None if no
    rank file has it."""
    files = galaxy_files(first)
    key = f"Snap_{snap_num}"
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(p, "r")) for p in files]
        groups = [h[key] for h in handles if key in h]
        if not groups:
            yield None
        elif len(groups) == 1:
            yield groups[0]
        else:
            yield MergedGroup(groups)


@contextmanager
def open_sed_snapshot(first: str | Path, snap_num: int):
    """Yield snapshot ``snap_num`` of the run's SED files (SAGE26's
    MentariSEDOn, one beside each rank file; the same rows) as one group,
    or None if the run has none or not for every rank."""
    seds = [sed_file(p) for p in galaxy_files(first)]
    key = f"Snap_{snap_num}"
    if not seds or any(p is None for p in seds):
        yield None
        return
    with ExitStack() as stack:
        handles = [stack.enter_context(h5py.File(p, "r")) for p in seds]
        groups = [h[key] for h in handles if key in h]
        if len(groups) != len(handles):
            yield None
        elif len(groups) == 1:
            yield groups[0]
        else:
            yield MergedGroup(groups)


# Rank files kept open for reading columns on demand (lean snapshots read
# many columns, one at a time; reopening the files and re-indexing the
# snapshot's datasets for each costs ~20 ms).  Keyed by path, modification
# time and size, so a run written again is reopened.
_OPEN_FILES: dict[tuple, h5py.File] = {}
_GROUPS: OrderedDict[tuple, object] = OrderedDict()
_GROUPS_KEEP = 16
_CHUNK_CACHE_BYTES = 64 * 1024
_open_lock = threading.Lock()


def _file_key(path: Path) -> tuple:
    st = path.stat()
    return (str(path), st.st_mtime_ns, st.st_size)


def snapshot_group(first: str | Path, snap_num: int):
    """Snapshot ``snap_num`` of the run as one group, like open_snapshot,
    but from files kept open between calls (None if no rank file has it).
    For reading; don't close what it returns."""
    files = galaxy_files(first)
    keys = tuple(_file_key(Path(p)) for p in files)
    gkey = (keys, snap_num)
    with _open_lock:
        hit = _GROUPS.get(gkey)
        if hit is not None:
            _GROUPS.move_to_end(gkey)
            return hit
        handles = []
        for k in keys:
            h = _OPEN_FILES.get(k)
            if h is None or not h.id.valid:
                for old in [o for o in _OPEN_FILES if o[0] == k[0]]:
                    try:
                        _OPEN_FILES.pop(old).close()
                    except Exception:
                        pass
                # A small chunk cache: every dataset these files open keeps
                # its own, and many stay open (the default 1 MB each could
                # add up to gigabytes against the memory cap).
                h = _OPEN_FILES[k] = h5py.File(
                    k[0], "r", rdcc_nbytes=_CHUNK_CACHE_BYTES
                )
            handles.append(h)
        name = f"Snap_{snap_num}"
        groups = [h[name] for h in handles if name in h]
        grp = (
            None
            if not groups
            else groups[0] if len(groups) == 1 else MergedGroup(groups)
        )
        _GROUPS[gkey] = grp
        while len(_GROUPS) > _GROUPS_KEEP:
            _GROUPS.popitem(last=False)
        return grp


def written_snapshots(first: str | Path) -> list[int]:
    """The snapshots the run wrote (any rank file has them), in order.  A
    SAGE26 run can write only some (NumOutputs with a list); the rest of the
    snapshot table has no galaxies."""
    found: set[int] = set()
    for name in galaxy_files(first):
        try:
            with h5py.File(name, "r") as f:
                found.update(
                    int(k[5:])
                    for k in f.keys()
                    if k.startswith("Snap_") and k[5:].isdigit()
                )
        except OSError:
            continue
    return sorted(found)


def probe_snapshot(first: str | Path, preferred: int) -> int | None:
    """``preferred`` if the run has that snapshot, else the first one it
    has (for detecting which fields a model offers)."""
    try:
        with h5py.File(first, "r") as f:
            if f"Snap_{preferred}" in f:
                return preferred
            for k in f.keys():
                if k.startswith("Snap_") and k[5:].isdigit():
                    return int(k[5:])
    except OSError:
        pass
    return None


def family_model(first: str | Path) -> str:
    """The model that wrote a converted output (visage.io.family_binary),
    "" for any other SAGE output."""
    with h5py.File(first, "r") as f:
        misc = f.get("Header/Misc")
        version = misc.attrs.get("sage_version", "") if misc else ""
    version = version.decode() if isinstance(version, bytes) else str(version)
    return version if version in LIGHTCONE_UNSUPPORTED else ""


def mimic_output(folder: Path) -> bool:
    """True for a folder holding MIMIC's own output (its master model.hdf5
    and per-file tables), which LightSAGE would take for SAGE rank files.
    ViSAGE's conversion of the run is in its visage/ subfolder."""
    master = folder / "model.hdf5"
    try:
        with h5py.File(master, "r") as f:
            return "RunProperties/FieldMetadata" in f
    except OSError:
        return False


def snapshot_gap(first: str | Path) -> str:
    """Why LightSAGE can't index a run's snapshots ("" when it can): never,
    now.  The LightSAGE fork ViSAGE uses (visage-3 on) takes whichever
    snapshots a run wrote, with or without Snap_0 or gaps between them
    (SAGE26's NumOutputs, MIMIC's SHAM window): each written snapshot fills
    the shell out to halfway to the next written one.  (It once needed
    every snapshot from Snap_0, and this refused other runs.)  Kept so
    callers needn't change."""
    return ""


def haloes_only(first: str | Path) -> bool:
    """True for a run whose rows are haloes, with no galaxy physics (MIMIC's
    halos-only package): no stellar masses, and not a sample of massless
    galaxies (MIMIC's HOD, flagged in Header/Misc)."""
    try:
        with h5py.File(first, "r") as f:
            misc = f.get("Header/Misc")
            if misc is not None and misc.attrs.get("massless_galaxies"):
                return False
            snaps = [k for k in f if k.startswith("Snap_")]
            return bool(snaps) and all(
                "StellarMass" not in f[k] for k in snaps
            )
    except OSError:
        return False


def no_lightcone(first: str | Path) -> str:
    """Why a run can't make a lightcone ("" when it can): haloes alone
    aren't a lightcone's galaxies, and LightSAGE needs snapshots."""
    if haloes_only(first):
        return "Haloes only, with no galaxies: no lightcone"
    return snapshot_gap(first)


def main(argv: list[str] | None = None) -> None:
    """Stop with an error if LightSAGE can't use a SAGE output folder: it
    holds stale rank files, MIMIC's own output, a model LightSAGE doesn't
    support, a run of haloes alone, or a run with no snapshots."""
    folder = Path((argv if argv is not None else sys.argv[1:])[0])
    if mimic_output(folder):
        sys.exit(
            f"{folder} holds MIMIC's own output, which LightSAGE can't read. "
            f"Use ViSAGE's conversion in {folder / 'visage'} (a run made "
            "before ViSAGE kept it there: run it again, or convert it with "
            "python -m visage.io.mimic_hdf5)."
        )
    for first in first_files(folder):
        if model := family_model(first):
            sys.exit(f"LightSAGE doesn't work with {model}: {first}")
    stale = [p for f in first_files(folder) for p in stale_rank_files(f)]
    if stale:
        names = ", ".join(p.name for p in stale)
        sys.exit(
            f"Stale files from an earlier run with more MPI ranks in {folder}"
            f": {names}. Delete them, and any KD-tree built with them, or "
            "the lightcone will hold duplicated galaxies."
        )
    for first in first_files(folder):
        if why := no_lightcone(first):
            sys.exit(f"{why} ({first}).")


if __name__ == "__main__":
    main()
