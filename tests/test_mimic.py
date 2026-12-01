"""MIMIC output as a run ViSAGE reads."""

from __future__ import annotations

import h5py
import numpy as np

from visage.io import mimic_hdf5 as mh
from visage.io import sage_files

INFO = """
simulation:
  cosmology:
    omega_matter: 0.25
    omega_lambda: 0.75
    hubble_h: 0.73
  box_size:
    value: 62.5
    units: Mpc/h
  particle_mass:
    value: 0.0860657
    units: 1e10 Msun/h
"""


def _table(fields, n, start):
    dtype = [("Type", "<i4"), ("UniqueGalaxyID", "<i8")]
    dtype += [("UniqueCentralGalaxyID", "<i8"), ("Pos", "<f4", (3,))]
    dtype += [(f, "<f4") for f in fields]
    gals = np.zeros(n, dtype)
    gals["UniqueGalaxyID"] = np.arange(start, start + n)
    gals["UniqueCentralGalaxyID"] = start
    gals["Pos"][:, 0] = np.arange(n)
    for f in fields:
        gals[f] = 1.0
    return gals


def _run(tmp_path, fields):
    """A MIMIC-style run: two input files, galaxies at snapshot 1 only."""
    (tmp_path / "info.yaml").write_text(INFO)
    (tmp_path / "a.list").write_text("0.5\n1.0\n")
    out = tmp_path / "out"
    out.mkdir()
    for i, n in enumerate((2, 3)):
        with h5py.File(out / f"model_{i:03d}.hdf5", "w") as f:
            f["Snap001/Galaxies"] = _table(fields, n, 10 * i)
    with h5py.File(out / "model.hdf5", "w") as f:
        f.create_group("RunProperties")
        for i in range(2):
            f[f"Snap001/File{i:03d}/Galaxies"] = h5py.ExternalLink(
                f"model_{i:03d}.hdf5", "Snap001/Galaxies"
            )
    return out


def _convert(tmp_path, fields):
    out = _run(tmp_path, fields)
    return mh.convert(
        out, tmp_path / "info.yaml", tmp_path / "a.list", "MIMIC sage16"
    )


def test_convert_joins_files_and_renames(tmp_path):
    path = _convert(tmp_path, ["StellarMass", "StarFormationRate"])
    with h5py.File(path, "r") as f:
        assert "Snap_0" not in f
        g = f["Snap_1"]
        assert g.attrs["num_gals"] == 5
        assert g.attrs["redshift"] == 0.0
        assert list(g["Posx"][:]) == [0, 1, 0, 1, 2]
        assert list(g["GalaxyIndex"][:]) == [0, 1, 10, 11, 12]
        assert list(g["CentralGalaxyIndex"][:]) == [0, 0, 10, 10, 10]
        # SAGE16's one rate stays one total: no disc/bulge split made up.
        assert list(g["StarFormationRate"][:]) == [1] * 5
        assert "SfrDisk" not in g and "SfrBulge" not in g
        sim = f["Header/Simulation"].attrs
        assert sim["box_size"] == 62.5 and sim["hubble_h"] == 0.73
        assert f["Header/Runtime"].attrs["PartMass"] == 0.0860657
        assert f["Header/Misc"].attrs["num_cores"] == 1


def test_halos_only_writes_only_what_mimic_wrote(tmp_path):
    path = _convert(tmp_path, [])
    with h5py.File(path, "r") as f:
        for field in ("StellarMass", "BulgeMass", "ColdGas", "SfrDisk"):
            assert field not in f["Snap_1"]


def test_reader_takes_a_total_sfr_and_no_masses(tmp_path):
    from visage.io.galaxy_reader import load_galaxy_snapshot
    from visage.scene.model import with_totals

    path = _convert(tmp_path, ["Mvir", "StellarMass", "StarFormationRate"])
    g = load_galaxy_snapshot(path, 1, min_stellar_mass=0, hubble_h=0.73)
    assert not g.sfr_split and list(g.sfr) == [1] * 5
    assert with_totals({"sfr_total": True})["sfr"]
    assert not with_totals({"sfr_disk": True})["sfr"]
    (tmp_path / "h").mkdir()
    bare = _convert(tmp_path / "h", ["Mvir"])
    h = load_galaxy_snapshot(bare, 1, min_stellar_mass=0, hubble_h=0.73)
    assert h.count == 0 or not h.stellar_mass.any()


def test_sage_files_reads_the_converted_run(tmp_path):
    path = _convert(tmp_path, ["StellarMass", "SfrDisk", "SfrBulge"])
    with sage_files.open_snapshot(path, 1) as g:
        assert len(g["StellarMass"]) == 5


RUNFILE = """model:
  name: sage16

output:
  output_directory: output/sage16-mini-millennium  # where
  snapshot_list: [63, 37]   # Leave empty for all snapshots

modules:
  phases:
    galaxy_physics:
      - sage_apply_cooling:   process_by_galaxy
      - sage_quasar_mode:     process_by_galaxy
    satellite_mergers:
      - sage_quasar_mode:     process_per_event   # merger event consumer

  parameters:
    # Star Formation
    SfrEfficiency: 0.05                 # Star formation efficiency
    # Mergers
    ThresholdMajorMerger: 0.3
"""


def test_pipeline_stages_and_edits_keep_the_file():
    import yaml

    from visage.wizard import mimic, mimic_pipeline as mp

    sts = mp.stages(RUNFILE)
    assert [(s["key"], len(s["items"])) for s in sts] == [
        ("galaxy_physics", 2),
        ("satellite_mergers", 1),
    ]
    quasar = sts[0]["items"][1]
    off = mp.toggle(RUNFILE, quasar["line"])
    assert "      # - sage_quasar_mode:     process_by_galaxy" in off
    assert mp.toggle(off, quasar["line"]) == RUNFILE
    # Move cooling below quasar mode, then into the merger phase.
    moved = mp.move(RUNFILE, sts[0]["items"][0]["line"], "galaxy_physics", 1)
    names = [i["name"] for i in mp.stages(moved)[0]["items"]]
    assert names == ["sage_quasar_mode", "sage_apply_cooling"]
    across = mp.move(
        RUNFILE, sts[0]["items"][0]["line"], "satellite_mergers", 0
    )
    d = yaml.safe_load(across)["modules"]["phases"]
    assert list(d["satellite_mergers"][0]) == ["sage_apply_cooling"]
    added = mp.add(RUNFILE, "galaxy_physics", "sage_new", "process_by_galaxy")
    assert mp.stages(added)[0]["items"][-1]["name"] == "sage_new"
    gone = mp.remove(added, mp.stages(added)[0]["items"][-1]["line"])
    assert gone == RUNFILE
    assert "# merger event consumer" in across
    assert mimic.pretty_module("sage26_apply_cooling") == "Apply cooling"
    assert mimic.pretty_module("sage26_ffb_star_formation") == (
        "FFB star formation"
    )


def test_changes_and_check_in_words():
    from visage.wizard import mimic_pipeline as mp
    from visage.wizard.controller import _apply_params, _parse_params

    def params(t):
        return {p["key"]: p["value"] for p in _parse_params(t, "yaml")}

    line = mp.stages(RUNFILE)[0]["items"][1]["line"]
    text = mp.toggle(RUNFILE, line)
    text = _apply_params(
        text, [{"key": "SfrEfficiency", "value": "0.1"}], "yaml"
    )
    assert mp.changes(RUNFILE, text, params) == [
        "sage_quasar_mode off",
        "SfrEfficiency 0.05 → 0.1",
    ]
    lib = {
        "sage_apply_cooling": {"modes": ["process_by_galaxy"]},
        "sage_quasar_mode": {
            "modes": ["process_by_galaxy", "process_per_event"]
        },
    }
    assert mp.check(RUNFILE, lib) == []
    both_off = mp.toggle(mp.toggle(RUNFILE, line), line - 1)
    assert mp.check(both_off, lib) == [
        "Each substep · galaxy physics has no modules switched on"
    ]
    bad = RUNFILE.replace(
        "sage_apply_cooling:   process_by_galaxy",
        "sage_apply_cooling:   process_full_halo",
    )
    assert mp.check(bad, lib) == ["sage_apply_cooling can't run full halo"]


def test_set_key_replaces_keeps_comments_and_adds():
    import yaml

    from visage.wizard import mimic

    t = mimic.set_key(RUNFILE, "output", "snapshot_list", "[]")
    assert "snapshot_list: []   # Leave empty for all snapshots" in t
    t = mimic.set_key(t, "output", "output_format", "hdf5")
    t = mimic.set_key(t, "input", "tree_name", "tree_49")
    d = yaml.safe_load(t)
    assert d["output"]["snapshot_list"] == []
    assert d["output"]["output_format"] == "hdf5"
    assert d["output"]["output_directory"] == "output/sage16-mini-millennium"
    assert d["input"] == {"tree_name": "tree_49"}


def test_yaml_parameters_by_section_and_written_back():
    from visage.wizard.controller import _apply_params, _parse_params

    ps = _parse_params(RUNFILE, "yaml")
    assert [(p["key"], p["section"]) for p in ps] == [
        ("SfrEfficiency", "Star Formation"),
        ("ThresholdMajorMerger", "Mergers"),
    ]
    assert ps[0]["hint"] == "Star formation efficiency"
    new = _apply_params(
        RUNFILE, [{"key": "SfrEfficiency", "value": "0.1"}], "yaml"
    )
    assert "    SfrEfficiency: 0.1                 # Star" in new
    back = [{"key": "SfrEfficiency", "value": "0.05"}]
    assert _apply_params(new, back, "yaml") == RUNFILE


def test_switching_simulation_keeps_each_tabs_physics():
    from visage.wizard.mimic import _swap_modules

    other = RUNFILE.replace(
        "output/sage16-mini-millennium", "output/sage16-micro-uchuu"
    ).replace("SfrEfficiency: 0.05", "SfrEfficiency: 0.07")
    edited = RUNFILE.replace("SfrEfficiency: 0.05", "SfrEfficiency: 0.2")
    swapped = _swap_modules(other, edited)
    assert "output/sage16-micro-uchuu" in swapped  # the new simulation's
    assert "SfrEfficiency: 0.2" in swapped  # the tab's own physics


def test_board_numbers_at_z0(tmp_path):
    from visage.wizard.mimic import _summary

    path = _convert(tmp_path, ["StellarMass", "SfrDisk", "SfrBulge"])
    with h5py.File(path, "r+") as f:
        g = f["Snap_1"]
        g["StellarMass"][...] = [0.01, 0.2, 0.3, 1.0, 2.0]  # 1e10 Msun/h
        g["SfrDisk"][...] = [0, 10, 0, 50, 0]
        g["SfrBulge"][...] = 0
    nums = _summary(path)
    # M* > 1e9 Msun: four galaxies; two of them form no stars.
    assert nums["ngal"] == "4"
    assert nums["fq"] == "50%"
    vol = (62.5 / 0.73) ** 3
    total = sum([0.01, 0.2, 0.3, 1.0, 2.0]) * 1e10 / 0.73
    assert nums["rho"] == f"{total / vol:.2e} Msun Mpc^-3"


def test_create_app_keeps_asyncio_the_modules():
    """A local `import asyncio` inside create_app makes the name local to
    the whole function, and every closure that uses it then fails (frame
    pushes raised NameError in every session without --side-by-side)."""
    from visage.app import create_app

    code = create_app.__code__
    assert "asyncio" not in code.co_varnames + code.co_cellvars


def test_converted_fields_carry_mimics_units(tmp_path):
    out = _run(tmp_path, ["StellarMass"])
    meta = np.array(
        [
            (b"StellarMass", b"1e10 Msun/h", b"Stars"),
            (b"Pos", b"Mpc/h", b"Position"),
            (b"UniqueGalaxyID", b"dimensionless", b"ID"),
        ],
        dtype=[
            ("field_name", "S64"),
            ("units", "S64"),
            ("description", "S64"),
        ],
    )
    with h5py.File(out / "model.hdf5", "a") as f:
        f["RunProperties/FieldMetadata"] = meta
    path = mh.convert(out, tmp_path / "info.yaml", tmp_path / "a.list", "M")
    with h5py.File(path, "r") as f:
        g = f["Snap_1"]
        assert g["StellarMass"].attrs["Units"] == "1e10 Msun/h"
        assert g["Posy"].attrs["Units"] == "Mpc/h"
        assert g["GalaxyIndex"].attrs["Description"] == "ID"
        assert f["TreeInfo"].attrs["ForestNr_Mulfac"] == 10**9


def test_merger_time_read_by_its_units():
    """SAGE26 writes lookback Myr/h; SAGE16 (as MIMIC writes it) cosmic
    Gyr/h. Both should give the same time since an event."""
    from types import SimpleNamespace

    from visage.hd.adapter import _since_myr, cosmic_time_gyr

    h, om, z = 0.73, 0.25, 0.5
    t_event = cosmic_time_gyr(1 / 3.0, h, om)  # an event at z = 2, Gyr
    lookback = cosmic_time_gyr(1.0, h, om) - t_event  # Gyr
    sage26 = SimpleNamespace(
        extra={"T": np.array([1e3 * lookback * h])}, extra_units={}
    )
    sage16 = SimpleNamespace(
        extra={"T": np.array([t_event * h])}, extra_units={"T": "Gyr/h"}
    )
    a = _since_myr(sage26, "T", 0, h, z, om)
    b = _since_myr(sage16, "T", 0, h, z, om)
    expect = 1e3 * (cosmic_time_gyr(1 / 1.5, h, om) - t_event)
    assert abs(a - expect) < 1e-6 and abs(b - expect) < 1e-6


def test_jet_power_from_heating_without_radio_accretion():
    from types import SimpleNamespace

    from visage.hd.model import jet_power_log

    g = SimpleNamespace(
        radio_known=False,
        heating_log=42.5,
        radio_accretion=0.0,
        radio_accretion_uncapped=-1.0,
        dt_myr=100.0,
    )
    assert jet_power_log(g) == 42.5
    g.heating_log = 0.0
    assert jet_power_log(g) == 0.0


def test_ghost_rows_are_not_galaxies(tmp_path):
    out = _run(tmp_path, ["StellarMass"])
    # MIMIC's HOD flags halo scaffold rows; only HODGhost == 0 are galaxies.
    for i, flags in ((0, [0, 1]), (1, [1, 0, 1])):
        with h5py.File(out / f"model_{i:03d}.hdf5", "a") as f:
            old = f["Snap001/Galaxies"][:]
            new = np.zeros(len(old), old.dtype.descr + [("HODGhost", "<i4")])
            for name in old.dtype.names:
                new[name] = old[name]
            new["HODGhost"] = flags
            del f["Snap001/Galaxies"]
            f["Snap001/Galaxies"] = new
    path = mh.convert(out, tmp_path / "info.yaml", tmp_path / "a.list", "M")
    with h5py.File(path, "r") as f:
        assert list(f["Snap_1"]["GalaxyIndex"][:]) == [0, 11]


def test_board_plot_skips_boxes_without_stellar_mass(tmp_path):
    from visage.wizard.mimic import _smf_png

    path = _convert(tmp_path, [])  # no stellar masses at all
    assert _smf_png([("HOD", "#fff", path.parent)]) == ""
