"""MIMIC's HDF5 output as a run ViSAGE can read.

MIMIC (github.com/darrencroton/mimic) writes `model.hdf5`, a master file
whose `SnapNNN/FileNNN/Galaxies` links point at one table of galaxies per
input tree file. ViSAGE reads SAGE26's layout, so a finished run is
converted to `model_0.hdf5`, with `Snap_<n>` groups of one dataset per field
and a `Header`, through the same writer as DarkSAGE and DustySAGE. Only what
MIMIC wrote goes in, under the names ViSAGE looks up: nothing is derived or
filled in, so a package's output speaks for itself.

MIMIC keeps the cosmology with the simulation, not the output, so it comes
from the run's `simulation_info.yaml`. MIMIC doesn't write merger links
(mergeIntoID, mergeType: merged galaxies aren't written), so a tracked
galaxy's track ends where it merges.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import yaml

from visage.io.family_binary import _write_snapshot, write_header

# SAGE26's names for MIMIC's persistent galaxy IDs.
IDS = {
    "UniqueGalaxyID": "GalaxyIndex",
    "UniqueCentralGalaxyID": "CentralGalaxyIndex",
}
# MIMIC's names for fields SAGE26 also writes (same quantity and units).
RENAME = {
    "EjectedGas": "EjectedMass",
    "MetalsEjectedGas": "MetalsEjectedMass",
    "SupernovaOutflowRate": "OutflowRate",
    "Rheat": "r_heat",
}
# The converted run's folder inside MIMIC's output folder. MIMIC's own
# per-file tables (model_000.hdf5, ...) look like SAGE rank files to
# LightSAGE, so ViSAGE's model_0.hdf5 sits apart from them.
FOLDER = "visage"


def converted(out_dir: str | Path) -> Path:
    """Where `convert` writes a MIMIC run's file for ViSAGE."""
    return Path(out_dir) / FOLDER / "model_0.hdf5"


# MIMIC's default UniqueGalaxyID forest multiplier (simulation_info.yaml
# unique_galaxy_id_multiplier): forest = ID // this, as in SAGE.
DEFAULT_MULFAC = 10**9


def simulation(info: str | Path) -> dict:
    """The .par-style values ViSAGE needs from a `simulation_info.yaml`."""
    s = yaml.safe_load(Path(info).read_text())["simulation"]
    c = s["cosmology"]
    return {
        "Hubble_h": c["hubble_h"],
        "Omega": c["omega_matter"],
        "OmegaLambda": c["omega_lambda"],
        "BoxSize": s["box_size"]["value"],
        "PartMass": s["particle_mass"]["value"],
    }


def read_snapshot(master: h5py.File, snap: int) -> np.ndarray | None:
    """Every galaxy at one snapshot, the input files' tables joined."""
    group = master.get(f"Snap{snap:03d}")
    if group is None:
        return None
    parts = [
        group[name]["Galaxies"][:]
        for name in sorted(group)
        if "Galaxies" in group[name]
    ]
    return np.concatenate(parts) if parts else None


def _fields(gals: np.ndarray) -> dict:
    """MIMIC's own values under the names ViSAGE looks them up by. Nothing
    MIMIC didn't write is added: a package without stellar masses or star
    formation rates (halos-only, HOD) has none, and SAGE16's one
    StarFormationRate stays one total."""
    names = gals.dtype.names
    out = {new: gals[old] for old, new in IDS.items() if old in names}
    if "MostBoundID" in names:
        # As SAGE26 names a galaxy's halo: its most bound particle's ID.
        out["SimulationHaloIndex"] = gals["MostBoundID"]
    return out


# Flags marking rows that are not galaxies of a package's sample (the halo
# scaffold HOD and SHAM keep in their output); MIMIC's contract for both is
# that consumers keep the rows where the flag is 0.
GHOSTS = ("HODGhost", "ShamGhost")


def _sample(gals: np.ndarray) -> np.ndarray:
    """The package's galaxy sample: every row, less those a ghost flag
    marks."""
    for flag in GHOSTS:
        if flag in gals.dtype.names:
            gals = gals[gals[flag] == 0]
    return gals


def _has_field(master: h5py.File, name: str) -> bool:
    meta = master.get("RunProperties/FieldMetadata")
    return meta is not None and any(
        r["field_name"].decode() == name for r in meta[:]
    )


def _sage_layout(gals: np.ndarray) -> np.ndarray:
    """MIMIC's table under SAGE26's names (RENAME), values as MIMIC wrote
    them."""
    return gals.astype(
        np.dtype(
            [
                (RENAME.get(n, n), gals.dtype[n].base, gals.dtype[n].shape)
                for n in gals.dtype.names
            ]
        )
    )


def convert(
    out_dir: str | Path, info: str | Path, alist: str | Path, model: str
) -> Path:
    """Write the MIMIC run in `out_dir` as `converted(out_dir)`; the
    path. `info` is the run's simulation_info.yaml, `alist` its snapshot
    scale factors, `model` the name the header records."""
    out_dir = Path(out_dir)
    master_path = out_dir / "model.hdf5"
    if not master_path.is_file():
        raise FileNotFoundError(f"No model.hdf5 in {out_dir}")
    a = np.loadtxt(alist)
    sim = yaml.safe_load(Path(info).read_text()).get("simulation", {})
    mulfac = int(sim.get("unique_galaxy_id_multiplier", DEFAULT_MULFAC))
    out = converted(out_dir)
    out.parent.mkdir(exist_ok=True)
    with h5py.File(master_path, "r") as master, h5py.File(out, "w") as f:
        write_header(f, simulation(info), Path(alist), model)
        # One file: never pair it with MIMIC's own model_000.hdf5 and kin.
        f["Header/Misc"].attrs["num_cores"] = 1
        # A sample of galaxies with no masses (HOD): keep every one.
        if any(_has_field(master, flag) for flag in ("HODGhost",)):
            f["Header/Misc"].attrs["massless_galaxies"] = 1
        # MIMIC's own ID scheme: forest = UniqueGalaxyID // this.
        f.create_group("TreeInfo").attrs["ForestNr_Mulfac"] = mulfac
        meta = _field_metadata(master)
        for snap in range(len(a)):
            gals = read_snapshot(master, snap)
            if gals is None:
                continue
            gals = _sample(gals)
            group = f.create_group(f"Snap_{snap}")
            group.attrs["num_gals"] = len(gals)
            group.attrs["redshift"] = float(1 / a[snap] - 1)
            _write_snapshot(group, _sage_layout(gals))
            for field, data in _fields(gals).items():
                group[field] = data
            _label(group, meta)
    return out


def _field_metadata(master: h5py.File) -> dict:
    """MIMIC's own units and description of each field it wrote."""
    rows = master.get("RunProperties/FieldMetadata")
    if rows is None:
        return {}
    return {
        r["field_name"].decode(): (
            r["units"].decode(),
            r["description"].decode(),
        )
        for r in rows[:]
    }


def _label(group, meta: dict) -> None:
    """Each dataset's Units and Description, as SAGE26 labels its own,
    from MIMIC's metadata (Posx from Pos, EjectedMass from EjectedGas)."""
    back = {new: old for old, new in RENAME.items()}
    back.update({new: old for old, new in IDS.items()})
    for name, ds in group.items():
        src = back.get(name, name)
        if src not in meta and name[:-1] in ("Pos", "Vel", "Spin"):
            src = name[:-1]
        if src in meta:
            ds.attrs["Units"] = meta[src][0]
            ds.attrs["Description"] = meta[src][1]


def write_par(
    par: str | Path,
    out_dir: str | Path,
    info: str | Path,
    trees: dict,
) -> Path:
    """A SAGE-style .par for the converted run, so ViSAGE and LightSAGE
    open it as any model (galaxies from `converted(out_dir)`, haloes from
    the trees).
    `trees` holds the run's input: simulation_dir, tree_name, tree_type,
    first_file, last_file and snapshot_list_file."""
    p = simulation(info)
    lines = {
        "OutputDir": f"{converted(out_dir).parent}/",
        "FileNameGalaxies": "model",
        "OutputFormat": "sage_hdf5",
        "FirstFile": trees["first_file"],
        "LastFile": trees["last_file"],
        "NumSimulationTreeFiles": trees["last_file"] + 1,
        "TreeName": trees["tree_name"],
        "TreeType": trees["tree_type"],
        "SimulationDir": f"{Path(trees['simulation_dir'])}/",
        "FileWithSnapList": trees["snapshot_list_file"],
        "LastSnapShotNr": len(np.loadtxt(trees["snapshot_list_file"])) - 1,
        "NumOutputs": -1,
        **p,
    }
    par = Path(par)
    par.write_text(
        "% Written by ViSAGE for a MIMIC run; MIMIC itself reads the .yaml\n"
        + "".join(f"{k:<24}{v}\n" for k, v in lines.items())
    )
    return par


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="visage-mimic",
        description="Convert a MIMIC run for ViSAGE.",
    )
    ap.add_argument("out_dir", help="the run's output directory")
    ap.add_argument("--info", required=True, metavar="YAML")
    ap.add_argument("--alist", required=True, metavar="FILE")
    ap.add_argument("--model", default="MIMIC")
    a = ap.parse_args(argv)
    print(convert(a.out_dir, a.info, a.alist, a.model))


if __name__ == "__main__":
    main()
