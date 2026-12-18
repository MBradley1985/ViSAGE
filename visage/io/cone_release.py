"""A split lightcone finished for release: what anyone needs to use it
without ViSAGE.

After photometry, each redshift piece (visage.io.cone_split) is finished:

- The 50-bin star-formation and metal histories (SFHMass*, MHMetals*) and
  SAGE26's spectra (Spectrum, SpectrumYoung, SpectrumOld; its Mentari
  post-processing), most of a piece's bytes, move to
  ``<piece>_histories.h5``: row i there is row i of the piece.  Photometry
  has used them; most users won't, so the pieces they download are small.
  The index still opens both as one catalogue.
- SAGE26's columns keep SAGE26's own types (float32 mostly; LightSAGE
  writes doubles) and units and descriptions.
- Every file carries a ``ReleaseHeader``: cosmology and the h
  conventions, the sky area, the completeness limit from the particle
  resolution, the box-replication caveat, provenance and what to cite
  (published references).
- A FITS copy of each piece (not of the histories), with TUNIT and TCOMM.
- SHA-256 checksums in ``<name>_files.json`` and a ``<name>_README.txt``.

The pieces are independent, so they are finished side by side, one
process each, as many as the job's cores and memory allow.  Running it
again does only what is missing.

    python -m visage.io.cone_split --index cone.h5 [--sage DIR] [--workers N]
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

HISTORY_PREFIXES = ("SFHMass", "MHMetals", "Spectrum")
HEADERS = (
    "SageOutputHeader",
    "LightconeOutputHeader",
    "PhotometryHeader",
    "MentariHeader",
)

# Published references only.  The simulation's is added when its name says
# which; SAGE26's own papers are added once given.
CITE_CONE = (
    "Bernyk M., et al., 2016, ApJS, 223, 9 (TAO, LightSAGE's cone code)",
    "Kitzbichler M. G., White S. D. M., 2007, MNRAS, 376, 2 (snapshot shells)",
)
CITE_PHOTOMETRY = (
    "Triani D. P., Croton D. J., Sinha M., 2020, Proc. IAU Symp. 341, 119 "
    "(Mentari, SAGE26's galaxy light)",
    "Triani D. P., et al., 2023, MNRAS, 519, 2500 (Mentari's dust and its "
    "infrared)",
    "Bruzual G., Charlot S., 2003, MNRAS, 344, 1000 (stellar populations)",
    "Charlot S., Fall S. M., 2000, ApJ, 539, 718 (dust)",
    "Lagos C. d. P., et al., 2019, MNRAS, 489, 4196 (birth clouds)",
    "Trayford J. W., et al., 2020, MNRAS, 491, 3937 (diffuse-ISM dust)",
    "Dale D. A., et al., 2014, ApJ, 784, 83 (mid-infrared)",
    "Safarzadeh M., et al., 2016, ApJ, 818, 62 (far-infrared)",
    "Davis T. M., et al., 2011, ApJ, 741, 67 (luminosity distance with "
    "peculiar velocities)",
)
CITE_SIMULATION = {
    "uchuu": "Ishiyama T., et al., 2021, MNRAS, 506, 4210 (Uchuu)",
    "millennium": "Springel V., et al., 2005, Nature, 435, 629 (Millennium)",
}


def _text(v) -> str:
    if isinstance(v, bytes | np.bytes_):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return _text(v[()])
    return str(v)


def is_history(name: str) -> bool:
    return name.startswith(HISTORY_PREFIXES)


def histories_path(piece: Path) -> Path:
    return piece.with_name(piece.stem + "_histories.h5")


# ── SAGE26's own types and labels ─────────────────────────────────────────


def sage_columns(sage_dir: str | Path | None) -> dict:
    """{column: (dtype, {attr: value})} as SAGE26 writes them, from the
    run's first rank file and the SED file beside it (MentariSEDOn); {}
    when it can't be found."""
    if not sage_dir:
        return {}
    from visage.io.sage_files import first_files

    files = first_files(sage_dir)
    if not files:
        return {}
    from visage.io.sage_files import sed_file

    out: dict = {}
    for path in (files[0], sed_file(files[0])):
        if path is None:
            continue
        with h5py.File(path, "r", locking=False) as f:
            snaps = sorted(
                (k for k in f if k.startswith("Snap_") and k[5:].isdigit()),
                key=lambda k: int(k[5:]),
            )
            for s in reversed(snaps):  # the last snapshot with the columns
                for name, d in f[s].items():
                    if isinstance(d, h5py.Dataset) and name not in out:
                        out[name] = (d.dtype, dict(d.attrs))
    return out


def sage_dtype(name: str, current: np.dtype, sage: dict) -> np.dtype:
    """The type to store `name` as: SAGE26's own where SAGE26 has the
    column and both are numbers; otherwise unchanged."""
    if name in sage:
        want = np.dtype(sage[name][0])
        if want.kind in "iuf" and np.dtype(current).kind in "iuf":
            return want
    return np.dtype(current)


def label(ds: h5py.Dataset, name: str, sage: dict) -> None:
    """Give `ds` SAGE26's units and description where it has none."""
    if name not in sage:
        return
    for k, v in sage[name][1].items():
        if k not in ds.attrs:
            ds.attrs[k] = v


# ── What every file says about the cone ───────────────────────────────────


def _comoving_mpc_h(z: np.ndarray, om: float) -> np.ndarray:
    """Comoving distance in Mpc/h, flat LCDM."""
    from astropy.cosmology import FlatLambdaCDM

    return FlatLambdaCDM(H0=100.0, Om0=om).comoving_distance(z).value


def completeness(pieces: list[Path], mass_unit: float) -> np.ndarray:
    """Per snapshot in the cone: its redshift range and the lowest stellar
    mass above which centrals' haloes are resolved (ViSAGE's rule,
    visage.utils.resolution); NaN where too few centrals to tell."""
    from visage.utils import resolution as res

    n = res.particles("box")
    cols = {k: [] for k in ("SnapNum", "StellarMass", "Len", "Type")}
    zc = []
    for p in pieces:
        with h5py.File(p, "r", locking=False) as f:
            if not all(k in f for k in cols):
                return np.zeros(0)
            for k in cols:
                cols[k].append(f[k][()])
            zc.append(f["redshift_cosmological"][()])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    z = np.concatenate(zc)
    rows = []
    for s in np.unique(c["SnapNum"]):
        m = c["SnapNum"] == s
        lim = res.resolved_stellar_mass(
            c["StellarMass"][m], c["Len"][m], c["Type"][m] == 0, n
        )
        lim = np.nan if lim is None else lim
        rows.append(
            (int(s), z[m].min(), z[m].max(), lim, lim * mass_unit, int(n))
        )
    return np.array(
        rows,
        dtype=[
            ("SnapNum", "i4"),
            ("z_min", "f4"),
            ("z_max", "f4"),
            ("StellarMass_limit", "f4"),
            ("StellarMass_limit_Msun", "f4"),
            ("Particles", "i4"),
        ],
    )


def describe(
    pieces: list[Path], lightsage_dir=None
) -> tuple[dict, np.ndarray]:
    """The ReleaseHeader's attributes (one dict for every file) and the
    completeness table, from the pieces' own headers."""
    from visage import _version
    from visage.utils import provenance

    with h5py.File(pieces[0], "r", locking=False) as f:
        sim = dict(f["SageOutputHeader/Simulation"].attrs)
        misc = dict(f["SageOutputHeader/Misc"].attrs)
        lc = dict(f["LightconeOutputHeader"].attrs)
        phot = (
            dict(f["PhotometryHeader"].attrs)
            if "PhotometryHeader" in f
            else {}
        )
    h = float(sim["hubble_h"])
    om, ol = float(sim["omega_matter"]), float(sim["omega_lambda"])
    box = float(sim["box_size"])
    ra = (float(lc["ramin"]), float(lc["ramax"]))
    dec = (float(lc["decmin"]), float(lc["decmax"]))
    area = (
        np.radians(ra[1] - ra[0])
        * (np.sin(np.radians(dec[1])) - np.sin(np.radians(dec[0])))
        * (180.0 / np.pi) ** 2
    )
    zg = np.linspace(0.0, 10.0, 20001)
    beyond = zg[np.searchsorted(_comoving_mpc_h(zg, om), box)]
    simdir = _text(sim.get("SimulationDir", ""))
    cite = [*CITE_CONE]
    for key, ref in CITE_SIMULATION.items():
        if key in simdir.lower():
            cite.append(ref)
    if phot:
        cite += CITE_PHOTOMETRY
    ls = provenance.git_info(lightsage_dir) if lightsage_dir else {}
    meta = {
        "SimulationTrees": simdir,
        "hubble_h": h,
        "Omega_m": om,
        "Omega_Lambda": ol,
        "Omega_b_sigma8_ns": "not recorded by SAGE26: see the simulation's paper",
        "BoxSize_Mpc_h": box,
        "ParticleMass_1e10Msun_h": float(sim["particle_mass"]),
        "Units": (
            "SAGE26's columns keep SAGE26's units, with h (e.g. StellarMass "
            "in 1e10 Msun/h, positions and distance in comoving Mpc/h); see "
            "each column's Units"
        ),
        "Magnitudes": (
            "AB; apparent (observed frame) and absolute (rest frame), with "
            f"h = {h:g}: no -5 log h"
            if phot
            else "none (no photometry)"
        ),
        "Redshifts": (
            "redshift_cosmological; redshift_observed includes peculiar "
            "velocities (the pieces are split by it)"
        ),
        "RA_deg": np.array(ra),
        "Dec_deg": np.array(dec),
        "Area_deg2": float(area),
        "z_range": np.array([float(lc["zmin"]), float(lc["zmax"])]),
        "Replication": (
            (
                "unique cone: no box replication"
                if int(lc.get("unique", 0))
                else "the box is tiled with random rotations and translations"
            )
            + f"; the line of sight passes one box length ({box:g} Mpc/h) "
            f"at z = {beyond:.3f}, beyond which structures repeat"
        ),
        "Completeness": (
            "see CompletenessMassLimit: per snapshot, the stellar mass above "
            f"which {100 * 0.9:.0f}% of centrals have resolved haloes; NaN "
            "where too few centrals to tell"
        ),
        "SAGE26_version": _text(misc.get("sage26_version", "")),
        "SAGE26_commit": _text(misc.get("git_SHA_reference", "")),
        "LightSAGE": ls.get("tag", "") or "unknown",
        "ViSAGE_version": _version.__version__,
        "Cite": "; ".join(cite),
        "Cite_note": "SAGE26's papers: to be added",
    }
    mass_unit = 1.0e10 / h
    return meta, completeness(pieces, mass_unit)


# ── One piece ─────────────────────────────────────────────────────────────


def _write_header(f: h5py.File, meta: dict, table: np.ndarray) -> None:
    if "ReleaseHeader" in f:
        del f["ReleaseHeader"]
    g = f.create_group("ReleaseHeader")
    for k, v in meta.items():
        g.attrs[k] = v
    if table.size:
        g.create_dataset("CompletenessMassLimit", data=table)


def _move_histories(piece: Path, sage: dict) -> None:
    """Histories to their own file; the piece rewritten without them, in
    SAGE26's types.  Done only once."""
    with h5py.File(piece, "r", locking=False) as f:
        names = [k for k in f if is_history(k)]
    if not names and not sage:
        return
    hist = histories_path(piece)
    tmp = piece.with_name(f".{piece.name}.{os.getpid()}")
    with h5py.File(piece, "r", locking=False) as f:
        if names:
            with h5py.File(hist, "w") as out:
                for k, v in f.attrs.items():
                    out.attrs[k] = v
                for k in names:
                    f.copy(f[k], out, name=k)
                if "GalaxyIndex" in f:
                    f.copy(f["GalaxyIndex"], out, name="GalaxyIndex")
                out.attrs["RowsMatch"] = piece.name
        with h5py.File(tmp, "w") as out:
            for k, v in f.attrs.items():
                out.attrs[k] = v
            for k, d in f.items():
                if is_history(k):
                    continue
                if isinstance(d, h5py.Group) or d.ndim == 0:
                    f.copy(d, out, name=k)
                    continue
                want = sage_dtype(k, d.dtype, sage)
                if want == d.dtype:
                    f.copy(d, out, name=k)
                else:
                    kw = {}
                    if d.compression:
                        kw = dict(
                            compression=d.compression,
                            compression_opts=d.compression_opts,
                            shuffle=bool(d.shuffle),
                            chunks=True,
                        )
                    o = out.create_dataset(k, data=d[()].astype(want), **kw)
                    for a, v in d.attrs.items():
                        o.attrs[a] = v
                label(out[k], k, sage)
    os.replace(tmp, piece)


def _fits_card(v):
    if isinstance(v, np.ndarray):
        return " ".join(f"{x:g}" for x in v.ravel())
    if isinstance(v, bytes | np.bytes_):
        return _text(v)
    if isinstance(v, np.generic):
        return v.item()
    return v


# SAGE26's unit words that have an exact FITS-standard form (FITS 4.0,
# sec. 4.3; astropy's "fits" unit format).  Units with h, code units and
# "Unitless" have none: they get no TUNIT, and SAGE26's text leads TCOMM.
FITS_UNITS = {
    "degrees": "deg",
    "AB mag": "mag",
    "Msun": "solMass",
    "Msun/yr": "solMass/yr",
    "Msun/Gyr": "solMass/Gyr",
    "Lsun": "solLum",
}


def fits_unit(unit: str) -> str:
    """The FITS-standard form of a SAGE26 unit, or "" when there is none."""
    import warnings

    from astropy import units

    import re

    u = FITS_UNITS.get(unit.strip(), unit.strip())
    if not u or u.lower() in ("unitless", "dimensionless"):
        return ""
    # SAGE26's h (Hubble parameter): FITS would read it as hours.
    if re.search(r"(^|[^A-Za-z])h([^A-Za-z]|$)", u):
        return ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            units.Unit(u, format="fits")
        except ValueError:
            return ""
    return u


def write_fits(piece: Path, meta: dict, table: np.ndarray) -> Path:
    """The piece as FITS: a GALAXIES table and a COMPLETENESS table; the
    ReleaseHeader in the primary header.  A column's TUNIT is its unit's
    FITS-standard form where there is one; its TCOMM is its description,
    led by SAGE26's own unit text where that differs, e.g.
    "[1.0e10 Msun/h] Mass of stars." """
    from astropy.io import fits

    out = piece.with_suffix(".fits")
    cols, units, notes = [], [], []
    with h5py.File(piece, "r", locking=False) as f:
        n = int(f["redshift_observed"].shape[0])
        for k, d in f.items():
            if not isinstance(d, h5py.Dataset) or d.ndim == 0:
                continue
            if d.shape[0] != n or d.dtype.kind not in "iuf":
                continue
            a = d[()]
            fmt = {
                ("f", 4): "E",
                ("f", 8): "D",
                ("i", 2): "I",
                ("i", 4): "J",
                ("i", 8): "K",
                ("u", 1): "B",
            }.get((a.dtype.kind, a.dtype.itemsize))
            if fmt is None:  # other unsigned: widen to a signed type
                a = a.astype(np.int64)
                fmt = "K"
            per = int(np.prod(a.shape[1:])) if a.ndim > 1 else 1
            cols.append(
                fits.Column(
                    name=k,
                    format=f"{per}{fmt}" if per > 1 else fmt,
                    dim=(
                        f"({','.join(str(s) for s in reversed(a.shape[1:]))})"
                        if a.ndim > 2
                        else None
                    ),
                    array=a,
                )
            )
            units.append(_text(d.attrs.get("Units", "")))
            notes.append(_text(d.attrs.get("Description", "")))
        piece_attrs = {
            k: _fits_card(v)
            for k, v in f.attrs.items()
            if k.startswith("Piece")
        }
    prim = fits.PrimaryHDU()
    hdr = prim.header
    for k, v in {**meta, **piece_attrs}.items():
        v = _fits_card(v)
        if isinstance(v, str) and len(v) > 60:
            hdr.add_comment(f"{k}: {v}")
        else:
            hdr[f"HIERARCH {k}"] = v
    gal = fits.BinTableHDU.from_columns(cols, name="GALAXIES")
    for i, (u, c) in enumerate(zip(units, notes, strict=True), 1):
        std = fits_unit(u)
        if std:
            gal.header[f"TUNIT{i}"] = std
        if u and u != std and u.lower() not in ("unitless", "dimensionless"):
            c = f"[{u}] {c}".strip()
        if c:
            gal.header[f"TCOMM{i}"] = c
    hdus = [prim, gal]
    if table.size:
        hdus.append(fits.BinTableHDU(table, name="COMPLETENESS"))
    tmp = out.with_name(f".{out.name}.{os.getpid()}")
    fits.HDUList(hdus).writeto(tmp, overwrite=True)
    os.replace(tmp, out)
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finish_piece(
    piece: str, meta: dict, table: np.ndarray, sage: dict
) -> dict:
    """Finish one piece; {file name: sha256} of what it now has."""
    piece = Path(piece)
    _move_histories(piece, sage)
    files = [piece]
    if histories_path(piece).exists():
        files.append(histories_path(piece))
    for p in files:
        with h5py.File(p, "a") as f:
            _write_header(f, meta, table)
    files.append(write_fits(piece, meta, table))
    return {p.name: sha256(p) for p in files}


# ── The whole cone ────────────────────────────────────────────────────────


def light_bytes(piece: Path) -> int:
    """Uncompressed bytes of a piece's columns, histories left out."""
    with h5py.File(piece, "r", locking=False) as f:
        return sum(
            d.size * d.dtype.itemsize
            for k, d in f.items()
            if isinstance(d, h5py.Dataset) and not is_history(k)
        )


def _workers(pieces: list[Path], asked: int | None) -> int:
    """One process per piece, within the job's cores and memory (a piece's
    columns are held while its FITS copy is written).  Off a batch job,
    two at most, so a laptop stays usable."""
    if asked:
        cores = asked
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        cores = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        cores = 2
    need = max(light_bytes(p) for p in pieces) * 2.5  # columns + FITS copy
    mem = os.environ.get("SLURM_MEM_PER_NODE")  # MB
    if mem:
        cores = min(cores, max(1, int(int(mem) * 2**20 * 0.8 // need)))
    return max(1, min(cores, len(pieces)))


def finish(
    pieces: list[Path],
    sage_dir=None,
    lightsage_dir=None,
    workers: int | None = None,
    progress=print,
) -> dict:
    """Finish every piece; {file name: sha256} of all of them."""
    sage = sage_columns(sage_dir)
    if sage_dir and not sage:
        progress(f"No SAGE26 rank file in {sage_dir}: types and labels kept")
    meta, table = describe(pieces, lightsage_dir)
    n = _workers(pieces, workers)
    progress(f"Finishing {len(pieces)} pieces, {n} at a time")
    sums: dict = {}
    if n == 1:
        for p in pieces:
            sums.update(finish_piece(str(p), meta, table, sage))
            progress(f"  {p.name}")
        return sums
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from visage import procs

    pool = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"))
    stop = lambda: procs.stop_pool(pool)  # noqa: E731
    procs.add_cleanup(stop)
    try:
        jobs = {
            pool.submit(finish_piece, str(p), meta, table, sage): p
            for p in pieces
        }
        for fut in as_completed(jobs):
            sums.update(fut.result())
            progress(f"  {jobs[fut].name}")
    finally:
        procs.stop_pool(pool)
        procs.remove_cleanup(stop)
    return sums


def readme(
    index_path: Path, listing: dict, meta: dict, table: np.ndarray
) -> Path:
    """A plain-text README beside the files."""
    name = index_path.stem
    lines = [
        f"{name}: a SAGE26 lightcone (trees: {meta['SimulationTrees']}), made with "
        f"ViSAGE {meta['ViSAGE_version']}",
        "",
        "Files",
    ]
    for e in listing["files"]:
        z = e.get("redshift", ["?", "?"])
        lines.append(
            f"  {e['file']:<34} z {z[0]:.2f}-{z[1]:.2f}  "
            f"{e['galaxies']:>11,} galaxies  {e['bytes'] / 1e9:6.2f} GB"
        )
        for extra in ("histories", "fits"):
            if extra in e:
                lines.append(
                    f"    {e[extra]['file']:<32} {e[extra]['bytes'] / 1e9:6.2f} GB"
                )
    lines += [
        f"  {index_path.name:<34} opens every piece and history as one "
        "catalogue (keep it in this folder)",
        f"  {name}_files.json{'':<17} each file's ranges, counts, sizes, SHA-256",
        "",
        "Each .h5 piece stands alone, with units and descriptions on every "
        "column; the .fits copy holds the same galaxies (no histories).",
        "A piece's _histories.h5 holds the 50-bin star-formation and metal "
        "histories, and SAGE26's spectra where its run wrote them "
        "(Spectrum, on MentariHeader/Wavelength): row i matches row i of "
        "the piece.",
        "",
        f"Sky         RA {meta['RA_deg'][0]:g} to {meta['RA_deg'][1]:g} deg, "
        f"Dec {meta['Dec_deg'][0]:g} to {meta['Dec_deg'][1]:g} deg, "
        f"{meta['Area_deg2']:.1f} deg^2; "
        f"z {meta['z_range'][0]:g} to {meta['z_range'][1]:g}",
        f"Redshifts   {meta['Redshifts']}",
        f"Cosmology   h = {meta['hubble_h']:g}, Omega_m = {meta['Omega_m']:g}, "
        f"Omega_Lambda = {meta['Omega_Lambda']:g}; Omega_b, sigma_8, n_s: "
        "see the simulation's paper",
        f"Units       {meta['Units']}",
        f"Magnitudes  {meta['Magnitudes']}",
        f"Replication {meta['Replication']}",
        f"Complete    {meta['Completeness']}",
    ]
    if table.size:
        lines.append(
            "            snapshot  z range        limit [1e10 Msun/h]  [Msun]"
        )
        for r in table:
            lim = (
                "too few centrals"
                if np.isnan(r["StellarMass_limit"])
                else f"{r['StellarMass_limit']:.3g}{'':<14}"
                f"{r['StellarMass_limit_Msun']:.3g}"
            )
            lines.append(
                f"            {r['SnapNum']:>8}  {r['z_min']:.3f}-{r['z_max']:.3f}"
                f"  {lim}"
            )
    lines += [
        f"Made with   SAGE26 {meta['SAGE26_version']} "
        f"({meta['SAGE26_commit'][:12]}), LightSAGE {meta['LightSAGE']}, "
        f"ViSAGE {meta['ViSAGE_version']}; every SAGE26 parameter is in "
        "SageOutputHeader, the photometry's choices in PhotometryHeader",
        "Cite        " + meta["Cite"].replace("; ", "\n            "),
        f"            ({meta['Cite_note']})",
        "",
    ]
    out = index_path.with_name(f"{name}_README.txt")
    out.write_text("\n".join(lines))
    return out


def read_header(path: Path) -> tuple[dict, np.ndarray]:
    with h5py.File(path, "r", locking=False) as f:
        g = f["ReleaseHeader"]
        t = (
            g["CompletenessMassLimit"][()]
            if "CompletenessMassLimit" in g
            else np.zeros(0)
        )
        return dict(g.attrs.items()), t


def save_listing(listing_path: Path, listing: dict) -> None:
    listing_path.write_text(json.dumps(listing, indent=1))
