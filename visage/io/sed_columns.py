"""A box snapshot's columns from SAGE26's SED files, read when used.

SAGE26's SED files (MentariSEDOn) hold a score of columns a snapshot
(magnitudes in every band, the dust); a box at miniUchuu's size has tens
of millions of rows, so reading them all with every snapshot would cost
minutes on a parallel filesystem.  A load only lists them.  One galaxy's
value (its card, HD) reads its own row; a whole column (colouring by a
magnitude) is read when it is first asked for as an array, and kept.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin


class SedColumn(NDArrayOperatorsMixin):
    """Column `name` of snapshot `snap` of the run whose first model file
    is `path`, at the snapshot's rows `rows` (as the box keeps them)."""

    def __init__(self, path, snap: int, name: str, rows, data=None) -> None:
        self.path, self.snap, self.name = str(path), int(snap), name
        self.rows = np.asarray(rows, dtype=np.int64)
        self._data = data
        self._some: dict = {}  # a few rows read together (fetch)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def loaded(self) -> bool:
        return self._data is not None

    def _open(self):
        from visage.io.sage_files import open_sed_snapshot

        return open_sed_snapshot(self.path, self.snap)

    def _full(self) -> np.ndarray:
        if self._data is None:
            with self._open() as g:
                col = np.asarray(g[self.name], dtype=np.float32)
            self._data = col[self.rows]
        return self._data

    def __array__(self, dtype=None, copy=None):
        a = self._full()
        return a if dtype is None else a.astype(dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """Arithmetic and comparisons on the column read whole (g - r,
        tau > 0.5, np.isfinite(...)), as on an array."""
        args = [
            np.asarray(x) if isinstance(x, SedColumn) else x for x in inputs
        ]
        return getattr(ufunc, method)(*args, **kwargs)

    def __getitem__(self, idx):
        if self._data is None and isinstance(idx, (int, np.integer)):
            if int(idx) in self._some:
                return self._some[int(idx)]
            with self._open() as g:
                return np.float32(g[self.name][int(self.rows[idx])])
        return self._full()[idx]

    def subset(self, mask, shared: dict | None = None) -> SedColumn:
        """These rows where `mask`; `shared` (one dict for a snapshot's
        columns) lets them all keep one copy of the new rows."""
        shared = {} if shared is None else shared
        rows = shared.get(id(self.rows))
        if rows is None:
            rows = shared[id(self.rows)] = self.rows[mask]
        data = None if self._data is None else self._data[mask]
        return SedColumn(self.path, self.snap, self.name, rows, data)

    def __repr__(self) -> str:
        state = "read" if self.loaded else "not read"
        return f"SedColumn({self.name}, {len(self):,} rows, {state})"


def fetch(columns, idx) -> None:
    """Read rows `idx` of several of one snapshot's SedColumns in one visit
    to the SED files (a group's members before its HD build), kept for
    their one-row reads until the next fetch."""
    cols = [c for c in columns if isinstance(c, SedColumn) and not c.loaded]
    if not cols:
        return
    idx = np.unique(np.asarray(idx, dtype=np.int64))
    rows = cols[0].rows[idx]
    order = np.argsort(rows, kind="stable")
    idx, rows = idx[order], rows[order]
    with cols[0]._open() as g:
        if g is None:
            return
        if hasattr(g, "read"):  # rank files joined (MergedGroup)
            got = g.read([c.name for c in cols], rows)
        else:
            got = {c.name: g[c.name][rows] for c in cols}
    for c in cols:
        vals = np.asarray(got[c.name], dtype=np.float32)
        c._some = dict(zip(idx.tolist(), vals, strict=True))
