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
