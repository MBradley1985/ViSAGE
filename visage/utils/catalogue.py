from __future__ import annotations

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

if TYPE_CHECKING:
    from visage.config import SimConfig
    from visage.io.snapshot_table import SnapshotTable

# 2D arrays — included in HDF5 output, skipped for flat (CSV/TXT/FITS) formats
_2D_KEYS = {"SFHMassDisk", "SFHMassBulge"}

# Unit annotations — purely informational, no conversion applied
_UNITS: dict[str, str] = {
    "Posx": "Mpc/h",
    "Posy": "Mpc/h",
    "Posz": "Mpc/h",
    "StellarMass": "10^10 Msun/h",
    "BulgeMass": "10^10 Msun/h",
    "ColdGas": "10^10 Msun/h",
    "Mvir": "10^10 Msun/h",
    "CentralMvir": "10^10 Msun/h",
    "BlackHoleMass": "10^10 Msun/h",
    "IntraClusterStars": "10^10 Msun/h",
    "H2gas": "10^10 Msun/h",
    "CGMgas": "10^10 Msun/h",
    "HotGas": "10^10 Msun/h",
    "SfrDisk": "Msun/yr",
    "SfrBulge": "Msun/yr",
    "SFHMassDisk": "10^10 Msun/h",
    "SFHMassBulge": "10^10 Msun/h",
}


def _build_metadata(
    snap_num: int,
    snap_label: str,
    n_galaxies: int,
    scope_label: str,
    scope_bounds: dict | None,
    cfg: SimConfig | None,
    snap_table: SnapshotTable | None,
    hdf5_path: Path | None = None,
) -> dict[str, str]:
    """Build an ordered metadata dict covering export info, simulation
    parameters, cosmology, selection bounds and provenance."""
    meta: dict[str, str] = {}

    # ── Export info ───────────────────────────────────────────────────────
    meta["exported"] = datetime.datetime.now().isoformat(timespec="seconds")
    meta["scope"] = scope_label
    meta["n_galaxies"] = str(n_galaxies)
    meta["snapshot"] = str(snap_num)
    meta["snap_label"] = snap_label

    if snap_table is not None:
        try:
            z = snap_table.snap_to_z(snap_num)
            a = snap_table.snap_to_a(snap_num)
            meta["redshift"] = np.format_float_positional(
                z, unique=True, trim="-"
            )
            meta["scale_factor"] = np.format_float_positional(
                a, unique=True, trim="-"
            )
            meta["n_snapshots"] = str(snap_table.count)
        except Exception:
            pass

    # ── Simulation parameters ─────────────────────────────────────────────
    if cfg is not None:
        meta["par_file"] = str(cfg.par_path)
        meta["output_dir"] = str(cfg.output_dir)
        meta["file_name_galaxies"] = cfg.file_name_galaxies
        meta["first_file"] = str(cfg.first_file)
        meta["last_file"] = str(cfg.last_file)
        meta["tree_type"] = cfg.tree_type
        meta["tree_name"] = cfg.tree_name
        meta["simulation_dir"] = str(cfg.simulation_dir)
        meta["snap_list_path"] = str(cfg.snap_list_path)
        meta["last_snapshot_nr"] = str(cfg.last_snapshot_nr)
        meta["num_sim_tree_files"] = str(cfg.num_sim_tree_files)

        # ── Cosmology + box ───────────────────────────────────────────────
        meta["hubble_h"] = np.format_float_positional(
            cfg.hubble_h, unique=True, trim="-"
        )
        meta["H0_km_s_Mpc"] = np.format_float_positional(
            cfg.hubble_h * 100, unique=True, trim="-"
        )
        meta["omega_matter"] = np.format_float_positional(
            cfg.omega, unique=True, trim="-"
        )
        meta["omega_lambda"] = np.format_float_positional(
            cfg.omega_lambda, unique=True, trim="-"
        )
        meta["box_size_Mpch"] = np.format_float_positional(
            cfg.box_size, unique=True, trim="-"
        )
        meta["part_mass_1e10Msun_h"] = np.format_float_positional(
            cfg.part_mass, unique=True, trim="-"
        )

        # Extra keys from the par file (anything not in the standard fields)
        for k, v in sorted(cfg.extra.items()):
            meta[f"par_{k}"] = str(v)

    meta["units_note"] = (
        "Raw SAGE26 output — no unit conversion. "
        "Masses in 10^10 Msun/h, positions in Mpc/h, SFR in Msun/yr."
    )

    # ── Selection bounds ──────────────────────────────────────────────────
    if scope_bounds:
        for k, v in scope_bounds.items():
            meta[f"selection_{k}"] = str(v)

    # ── Provenance (visage.utils.provenance): what made these galaxies ───
    # Short keys: FITS headers keep only the first 8 characters.
    if hdf5_path is not None:
        from visage.utils import provenance

        prov = provenance.read(hdf5_path)
        for i, line in enumerate(provenance.summary(prov), 1):
            meta[f"prov{i}"] = line
        if cfg is not None and prov.get("kind") == "box":
            for i, w in enumerate(provenance.check(cfg, prov), 1):
                meta[f"warn{i}"] = w

    return meta


# Most bytes of galaxy rows an export holds at once: it reads and writes in
# chunks of rows, so a whole box exports within the memory cap.
_CHUNK_BYTES = 64 * 1024**2


def _columns(grp, flat: bool) -> list[tuple[str, np.dtype, tuple]]:
    """(name, dtype, per-row shape) of every column an export writes, as the
    whole-column readers chose them, without reading any data."""
    from visage.io.sage_files import is_dataset

    out = []
    n_total = len(grp["Posx"]) if "Posx" in grp else None
    for key in sorted(grp.keys()):
        ds = grp[key]
        if flat and not isinstance(ds, h5py.Dataset):
            continue
        if not flat and not is_dataset(ds):
            continue
        if ds.ndim == 1:
            if n_total is not None and ds.shape[0] != n_total:
                continue
            out.append((key, np.dtype(ds.dtype), ()))
        elif ds.ndim == 2 and key in _2D_KEYS:
            if n_total is None or ds.shape[0] == n_total:
                out.append((key, np.dtype(ds.dtype), tuple(ds.shape[1:])))
    return out


def _chunks(grp, cols, sage_indices: np.ndarray):
    """The rows in order, a chunk at a time: {name: values}."""
    from visage.io.galaxy_reader import read_rows

    row_bytes = sum(
        dt.itemsize * int(np.prod(shape, dtype=np.int64))
        for _, dt, shape in cols
    )
    step = max(1, _CHUNK_BYTES // max(row_bytes, 1))
    for a in range(0, len(sage_indices), step):
        rows = sage_indices[a : a + step]
        yield a, {name: read_rows(grp[name], rows) for name, _, _ in cols}


def write_catalogue(
    hdf5_path: Path,
    snap_num: int,
    snap_label: str,
    sage_indices: np.ndarray,
    out_path: Path,
    fmt: str,
    hubble_h: float = 0.73,
    scope_label: str = "",
    scope_bounds: dict | None = None,
    cfg: SimConfig | None = None,
    snap_table: SnapshotTable | None = None,
    flat: bool = False,
    progress=None,
    compress: bool = True,
) -> str:
    """Export raw SAGE HDF5 galaxy rows to *out_path* in format *fmt*
    (HDF5 gzip-compressed unless `compress` is False).

    No unit conversion is applied — values are exactly as stored by SAGE26.
    ``flat=True`` reads a flat lightcone file (top-level datasets, no
    ``Snap_N`` group), which also carries any synthetic-photometry columns.
    Rows are read and written a chunk at a time (_CHUNK_BYTES), so memory
    stays bounded however many are exported; ``progress(done, total)`` is
    called after each chunk.  Returns the resolved output path string.
    """
    sage_indices = np.asarray(sage_indices, dtype=np.int64)
    if len(sage_indices) == 0:
        raise ValueError("No galaxies match the selected scope.")
    if fmt not in ("csv", "hdf5", "fits", "txt"):
        raise ValueError(f"Unknown format: {fmt!r}")

    meta = _build_metadata(
        snap_num=snap_num,
        snap_label=snap_label,
        n_galaxies=len(sage_indices),
        scope_label=scope_label,
        scope_bounds=scope_bounds,
        cfg=cfg,
        snap_table=snap_table,
        hdf5_path=hdf5_path,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from contextlib import ExitStack

    from visage.io.sage_files import open_snapshot

    with ExitStack() as stack:
        if flat:
            grp = stack.enter_context(h5py.File(str(hdf5_path), "r"))
        else:
            grp = stack.enter_context(open_snapshot(hdf5_path, snap_num))
            if grp is None:
                raise KeyError(f"Snap_{snap_num} not found in {hdf5_path}")
        cols = _columns(grp, flat)
        units = {name: _UNITS.get(name, "") for name, _, _ in cols}
        writer = {
            "csv": _CsvWriter,
            "txt": _TxtWriter,
            "hdf5": _Hdf5Writer,
            "fits": _FitsWriter,
        }[fmt](out_path, cols, units, meta, len(sage_indices))
        writer.compress = compress
        with writer:
            n = len(sage_indices)
            for start, chunk in _chunks(grp, cols, sage_indices):
                writer.write(start, chunk)
                if progress is not None:
                    progress(
                        min(start + len(next(iter(chunk.values()))), n), n
                    )
    return str(out_path)


# ── Formatting ────────────────────────────────────────────────────────────────


def _fmt(val, dtype) -> str:
    """Format a scalar without scientific notation and without truncation.

    Integers → plain int string.
    Floats → fixed-point with just enough digits to round-trip the stored
    value (np.format_float_positional with unique=True).
    """
    if dtype.kind in ("i", "u"):
        return str(int(val))
    return np.format_float_positional(val, unique=True, trim="-")


# ── Format writers ────────────────────────────────────────────────────────────


class _Writer:
    """Writes an export as its rows arrive, a chunk at a time."""

    def __init__(self, out_path, cols, units, meta, n):
        self.path = Path(out_path)
        self.cols = cols
        self.scalar = [(c, dt) for c, dt, shape in cols if shape == ()]
        self.units = units
        self.meta = meta
        self.n = n

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def open(self):
        pass

    def write(self, start: int, chunk: dict) -> None:
        raise NotImplementedError

    def close(self):
        pass


class _CsvWriter(_Writer):
    def open(self):
        import csv

        self.f = open(self.path, "w", newline="")
        for k, v in self.meta.items():
            self.f.write(f"# {k}: {v}\n")
        names = [c for c, _ in self.scalar]
        unit_notes = ", ".join(
            f"{k}[{u}]" for k, u in self.units.items() if u and k in names
        )
        if unit_notes:
            self.f.write(f"# column_units: {unit_notes}\n")
        self.w = csv.writer(self.f)
        self.w.writerow(names)

    def write(self, start, chunk):
        arrs = [chunk[c] for c, _ in self.scalar]
        for i in range(len(arrs[0])):
            self.w.writerow([_fmt(a[i], a.dtype) for a in arrs])

    def close(self):
        self.f.close()


class _TxtWriter(_Writer):
    def open(self):
        self.f = open(self.path, "w")
        for k, v in self.meta.items():
            self.f.write(f"# {k}: {v}\n")
        header = "  ".join(
            f"{c}[{self.units.get(c, '')}]" if self.units.get(c) else c
            for c, _ in self.scalar
        )
        self.f.write(f"# {header}\n")

    def write(self, start, chunk):
        arrs = [chunk[c] for c, _ in self.scalar]
        for i in range(len(arrs[0])):
            self.f.write("  ".join(_fmt(a[i], a.dtype) for a in arrs) + "\n")

    def close(self):
        self.f.close()


class _Hdf5Writer(_Writer):
    def open(self):
        self.f = h5py.File(str(self.path), "w")
        mg = self.f.create_group("Metadata")
        for k, v in self.meta.items():
            mg.attrs[k] = str(v)
        gg = self.f.create_group("Galaxies")
        self.ds = {}
        for name, dt, shape in self.cols:
            ds = gg.create_dataset(
                name,
                shape=(self.n, *shape),
                dtype=dt,
                **(
                    dict(compression="gzip", compression_opts=4, shuffle=True)
                    if getattr(self, "compress", True)
                    else {}
                ),
            )
            u = self.units.get(name, "")
            if u:
                ds.attrs["units"] = u
            self.ds[name] = ds

    def write(self, start, chunk):
        for name, values in chunk.items():
            self.ds[name][start : start + len(values)] = values

    def close(self):
        self.f.close()


_ASCII_SUBS = {
    "—": "-",  # em dash
    "–": "-",  # en dash
    "−": "-",  # minus sign
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "…": "...",
    "°": "deg",
    "µ": "u",
    "μ": "u",
    "×": "x",
}


def _ascii(text: str) -> str:
    """Coerce *text* to printable ASCII, as required by FITS headers."""
    import unicodedata

    out = "".join(_ASCII_SUBS.get(ch, ch) for ch in str(text))
    # Strip accents (Ü -> U) rather than dropping the letter entirely.
    out = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", out)
        if not unicodedata.combining(ch)
    )
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in out)


class _FitsWriter(_Writer):
    """A FITS binary table written as the standard lays it out (header,
    then the rows big-endian, then padding to 2880 bytes), so the rows can
    arrive in chunks; the header is the one astropy makes for the columns."""

    def open(self):
        from astropy.io import fits
        from astropy.table import Table

        tbl = Table()
        for col, dt in self.scalar:
            tbl[col] = np.zeros(1, dtype=dt)
            u = _ascii(self.units.get(col, ""))
            if u:
                tbl[col].unit = u
        hdr = fits.Header()
        for k, v in self.meta.items():
            # FITS keyword: max 8 chars, uppercase, no spaces
            fits_key = _ascii(k).upper().replace(" ", "_")[:8]
            hdr[fits_key] = _ascii(v)[:72]
        hdu = fits.BinTableHDU(tbl, header=hdr, name="GALAXIES")
        hdu.header["NAXIS2"] = self.n
        # The rows' layout in the file: each column big-endian, packed.
        self.dtype = np.dtype(
            [(c, hdu.data.dtype[c].newbyteorder(">")) for c, _ in self.scalar]
        )
        self.f = open(self.path, "wb")
        self.f.write(fits.PrimaryHDU().header.tostring().encode("ascii"))
        self.f.write(hdu.header.tostring().encode("ascii"))
        self.nbytes = 0

    def write(self, start, chunk):
        n = len(next(iter(chunk.values())))
        rows = np.empty(n, dtype=self.dtype)
        for c, _ in self.scalar:
            rows[c] = chunk[c]
        buf = rows.tobytes()
        self.f.write(buf)
        self.nbytes += len(buf)

    def close(self):
        pad = (-self.nbytes) % 2880
        if pad:
            self.f.write(b"\0" * pad)
        self.f.close()
