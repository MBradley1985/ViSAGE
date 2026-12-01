"""Lightcones from MIMIC boxes: where the converted run sits, what LightSAGE
is given, and how ViSAGE reads the cone back."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from visage.io import mimic_hdf5 as mh
from visage.io import sage_files
from visage.io.lightcone_reader import load_lightcone_snapshot
from visage.wizard import controller as wc

from tests.test_lightcone_flow import _ctrl
from tests.test_mimic import _convert, _run

PATCHES = Path(wc.__file__).parent / "patches" / "lightsage"


def test_converted_run_sits_apart_from_mimics_files(tmp_path):
    path = _convert(tmp_path, ["StellarMass"])
    out = tmp_path / "out"
    assert path == out / "visage" / "model_0.hdf5"
    # Only ViSAGE's file where LightSAGE looks: MIMIC's model_000.hdf5 and
    # master stay a folder up.
    assert sorted(p.name for p in path.parent.iterdir()) == ["model_0.hdf5"]
    par = mh.write_par(
        tmp_path / "box.par",
        out,
        tmp_path / "info.yaml",
        {
            "simulation_dir": tmp_path,
            "tree_name": "trees",
            "tree_type": "lhalo_binary",
            "first_file": 0,
            "last_file": 0,
            "snapshot_list_file": tmp_path / "a.list",
        },
    )
    line = next(x for x in par.read_text().splitlines() if "OutputDir" in x)
    assert line.split()[1] == f"{out / 'visage'}/"


def test_lightsage_check_refuses_mimics_own_output(tmp_path):
    out = _run(tmp_path, ["StellarMass"])
    with h5py.File(out / "model.hdf5", "r+") as f:
        f.create_dataset(
            "RunProperties/FieldMetadata",
            data=np.array(
                [(b"Type", b"", b"")],
                [("field_name", "S8"), ("units", "S8"), ("description", "S8")],
            ),
        )
    with pytest.raises(SystemExit, match="MIMIC's own output"):
        sage_files.main([str(out)])
    mh.convert(out, tmp_path / "info.yaml", tmp_path / "a.list", "MIMIC")
    assert not sage_files.mimic_output(out / "visage")  # ViSAGE's is fine


def test_mimic_boxes_found_in_both_layouts(tmp_path):
    c = _ctrl()
    c._mimic_dir = tmp_path
    out = c._mimic_out()
    for name, hdf5 in (
        ("new", out / "new" / "visage" / "model_0.hdf5"),
        ("old", out / "old" / "model_0.hdf5"),
    ):
        hdf5.parent.mkdir(parents=True)
        hdf5.touch()
        (out / f"{name}.par").write_text("")
    (out / "gone.par").write_text("")  # a .par whose run was deleted
    found = {m["name"]: m["hdf5"] for m in c._mimic_models()}
    assert found == {
        "new": out / "new" / "visage" / "model_0.hdf5",
        "old": out / "old" / "model_0.hdf5",
    }


def test_photometry_off_without_histories_and_back_after(monkeypatch):
    c = _ctrl()
    vals = {"SED_ENABLED": {"value": "1"}}
    monkeypatch.setattr(c, "_cfg_values", lambda mode: vals)

    def put(mode, new):
        for k, v in new.items():
            vals[k] = {"value": v}

    monkeypatch.setattr(c, "_cfg_set", put)
    c._lc_photometry("sagelightcone", sfh=False)  # a MIMIC box
    assert vals["SED_ENABLED"]["value"] == "0"
    c._lc_photometry("sagelightcone", sfh=False)
    c._lc_photometry("sagelightcone", sfh=True)  # back to a SAGE26 model
    assert vals["SED_ENABLED"]["value"] == "1"


def test_tools_rebuilt_when_a_patch_is_missing(tmp_path):
    c = _ctrl()
    lc = tmp_path / "LightSAGE"
    (lc / "bin").mkdir(parents=True)
    assert not c._lc_patched(lc)  # built before ViSAGE kept a list
    names = sorted(p.name for p in PATCHES.glob("*.patch"))
    (lc / "bin" / "visage-patches").write_text("\n".join(names[:-1]))
    assert not c._lc_patched(lc)
    (lc / "bin" / "visage-patches").write_text("\n".join(names))
    assert c._lc_patched(lc)


def test_build_script_lists_its_patches():
    assert "visage-patches" in wc._LC_BUILD_SCRIPT_TEMPLATE
    patch = (PATCHES / "0004-sfr-only-from-disc-and-bulge.patch").read_text()
    for path in ("kdtree_backend.hh", "lightcone.hh", "hdf5.hh"):
        assert path in patch


def _cone(path, fields, misc=None, n=6):
    """A small cli_lightcone-style file."""
    rng = np.random.default_rng(1)
    with h5py.File(path, "w") as f:
        for k in ("Posx", "Posy", "Posz"):
            f[k] = rng.uniform(0, 50, n)
        f["Type"] = np.array([0, 1] * (n // 2), np.int32)
        f["Mvir"] = np.full(n, 100.0)  # 1e12 Msun/h
        f["Rvir"] = np.full(n, 0.2)
        f["SnapNum"] = np.full(n, 63, np.int32)
        f["redshift_cosmological"] = np.linspace(0.01, 0.2, n)
        for k, v in fields.items():
            f[k] = np.full(n, v)
        sim = f.create_group("SageOutputHeader/Simulation")
        sim.attrs["hubble_h"] = 0.73
        if misc:
            m = f.create_group("SageOutputHeader/Misc")
            for k, v in misc.items():
                m.attrs[k] = v
    return path


def test_cone_reads_a_total_sfr(tmp_path):
    path = _cone(
        tmp_path / "c.h5", {"StellarMass": 1.0, "StarFormationRate": 2.0}
    )
    g = load_lightcone_snapshot(path).galaxies
    assert not g.sfr_split
    assert np.allclose(g.sfr, 2.0) and not g.sfr_disk.any()


def test_cone_keeps_a_massless_sample(tmp_path):
    path = _cone(tmp_path / "c.h5", {}, misc={"massless_galaxies": 1})
    assert (
        load_lightcone_snapshot(path, min_stellar_mass=1e8).galaxies.count == 6
    )


def test_haloes_alone_make_no_lightcone(tmp_path):
    path = tmp_path / "model_0.hdf5"
    with h5py.File(path, "w") as f:
        for s in range(2):
            f.create_group(f"Snap_{s}")["Mvir"] = np.ones(3)
    assert "no lightcone" in sage_files.no_lightcone(path)
    with pytest.raises(SystemExit, match="Haloes only"):
        sage_files.main([str(tmp_path)])
    with h5py.File(path, "a") as f:  # HOD: massless galaxies, not haloes
        f.create_group("Header/Misc").attrs["massless_galaxies"] = 1
    assert sage_files.no_lightcone(path) == ""


def test_a_run_without_its_early_snapshots_is_refused(tmp_path):
    path = tmp_path / "model_0.hdf5"
    with h5py.File(path, "w") as f:
        f.create_group("Snap_49")["StellarMass"] = np.ones(2)  # SHAM's one
    assert sage_files.snapshot_gap(path).endswith("this run has Snap_49")
    with pytest.raises(SystemExit, match="every snapshot from Snap_0"):
        sage_files.main([str(tmp_path)])
    with h5py.File(path, "a") as f:
        for s in range(49):
            f.create_group(f"Snap_{s}")["StellarMass"] = np.ones(2)
    assert sage_files.snapshot_gap(path) == ""
