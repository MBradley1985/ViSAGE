"""Tests for the tree converter in Launch Mode (visage/wizard/converter.py):
the job it writes for the converter's direct mode, the formats it offers,
what it sees in a tree folder, and its setup and run screens."""

from __future__ import annotations

import asyncio
import json
import tomllib
from pathlib import Path

from visage.wizard import converter as conv
from visage.wizard.controller import WizardController, _parse_params


class _State(dict):
    def __getattr__(self, k):
        return self.get(k)

    def __setattr__(self, k, v):
        self[k] = v

    def flush(self):
        pass


class _Ctrl:
    def set(self, _name):
        return lambda f: f


class _Server:
    def __init__(self):
        self.state = _State()
        self.controller = _Ctrl()


def _ctrl() -> WizardController:
    return WizardController(_Server(), 8765, auto_start=False)


def _checkout(
    root: Path, entries: dict[str, str], registered: list[str]
) -> Path:
    """A converter checkout with these format-database entries (id ->
    driver_module) and these ids in main_driver's FORMAT_REGISTRY."""
    d = root / "sage_tree_converter"
    (d / "format-database").mkdir(parents=True)
    drivers = d / "conversion-engine" / "drivers"
    drivers.mkdir(parents=True)
    reg = "\n".join(f'    "{f}": "{f}",' for f in registered)
    (d / "conversion-engine" / "main_driver.py").write_text(
        f"FORMAT_REGISTRY: dict[str, str] = {{\n{reg}\n}}\n"
    )
    for fid, module in entries.items():
        (d / "format-database" / f"{fid}.json").write_text(
            json.dumps(
                {
                    "format_id": fid,
                    "driver_module": module,
                    "halo_finder": fid.split("_")[0].title(),
                    "tree_tool": "Tool",
                    "file_format": "ascii",
                }
            )
        )
        stem = Path(module).name.removesuffix(".py")
        (drivers / f"{stem}.py").write_text("")
    return d


def test_job_template_parses_as_shell_settings():
    keys = [p["key"] for p in _parse_params(conv.JOB_TEMPLATE, "sh")]
    assert keys[:6] == [
        "INPUT",
        "FORMAT_ID",
        "OUTPUT_FORMAT",
        "N_OUTPUT_FILES",
        "N_TREES",
        "OUTPUT_DIR",
    ]
    assert set(conv.SIM_KEYS) <= set(keys)


def test_job_toml_leaves_out_what_the_converter_works_out():
    vals = {
        "INPUT": "/trees",
        "FORMAT_ID": "rockstar_consistent_trees_ascii",
        "OUTPUT_FORMAT": "lhalo_binary",
        "N_OUTPUT_FILES": "4",
        "N_TREES": "",
        "OUTPUT_DIR": "/out/run1",
        "OMEGA_M": "0.3089",
        "H0": "",
        "N_PARTICLES_PER_SIDE": "2048",
    }
    job = tomllib.loads(conv.job_toml("run1", vals))["job"]["run1"]
    assert job["format_id"] == "rockstar_consistent_trees_ascii"
    assert job["output"] == "/out/run1/run1_STC.0"  # binary: no .hdf5
    assert job["n_output_files"] == 4
    assert "n_trees" not in job
    assert job["sim_params"] == {
        "omega_m": 0.3089,
        "n_particles_per_side": 2048,
    }
    vals.update(OUTPUT_FORMAT="lhalo_hdf5", N_TREES="100", OMEGA_M="")
    job = tomllib.loads(conv.job_toml("run1", vals))["job"]["run1"]
    assert job["output"].endswith("run1_STC.0.hdf5") and job["n_trees"] == 100
    assert job["sim_params"] == {"n_particles_per_side": 2048}


def test_formats_need_an_entry_a_driver_and_registration(tmp_path):
    d = _checkout(
        tmp_path,
        {
            "ahf_mergetree_ascii": "ahf_mergetree_ascii.py",
            "rockstar_trees": "rockstar_trees",  # bare name works too
            "unregistered": "unregistered.py",
        },
        ["ahf_mergetree_ascii", "rockstar_trees"],
    )
    (d / "format-database" / "broken.json").write_text("{not json")
    ids = [f["id"] for f in conv.formats(d)]
    assert ids == ["ahf_mergetree_ascii", "rockstar_trees"]
    assert conv.formats(d)[0]["file"] == "ASCII"
    # A missing driver file drops its format.
    (d / "conversion-engine" / "drivers" / "rockstar_trees.py").unlink()
    assert [f["id"] for f in conv.formats(d)] == ["ahf_mergetree_ascii"]
    assert conv.formats(None) == []


def test_scan_guesses_the_format_from_the_files(tmp_path):
    assert not conv.scan_input("")["ok"]
    assert not conv.scan_input(tmp_path / "nope")["ok"]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert conv.scan_input(empty)["why"] == "The folder has no files"
    cases = {
        "lhalo": (["trees_063.0", "trees_063.1"], "subfind_lhalotree_binary"),
        "ct": (
            ["tree_0_0_0.dat", "forests.list"],
            "rockstar_consistent_trees_ascii",
        ),
        "ahf": (
            ["sim.snap_010.AHF_halos", "sim.snap_010_croco"],
            "ahf_mergetree_ascii",
        ),
        "other": (["halos.txt"], None),
    }
    for name, (files, guess) in cases.items():
        d = tmp_path / name
        d.mkdir()
        for f in files:
            (d / f).write_bytes(b"x" * 10)
        got = conv.scan_input(d)
        assert got["ok"] and got["n"] == len(files) and got["guess"] == guess


def test_scan_looks_inside_hdf5_for_gadget4(tmp_path):
    import h5py

    with h5py.File(tmp_path / "trees.hdf5", "w") as h:
        h["TreeHalos/SubhaloLen"] = [1]
        h["TreeTable/Length"] = [1]
    assert conv.scan_input(tmp_path)["guess"] == "subfind_gadget4_hdf5"


def test_output_files_in_number_order(tmp_path):
    for i in (0, 10, 2, 1):
        (tmp_path / f"run_STC.{i}.hdf5").write_text("")
    (tmp_path / "run_STC.x.hdf5").write_text("")
    (tmp_path / "other_STC.0.hdf5").write_text("")
    got = [f.name for f in conv.output_files("run", tmp_path, "lhalo_hdf5")]
    assert got == [f"run_STC.{i}.hdf5" for i in (0, 1, 2, 10)]
    assert conv.output_files("run", tmp_path, "lhalo_binary") == []


def test_setup_choices_and_name_edit_the_job(tmp_path):
    c = _ctrl()
    c._conv_dir = _checkout(
        tmp_path,
        {"ahf_mergetree_ascii": "ahf_mergetree_ascii.py"},
        ["ahf_mergetree_ascii"],
    )
    c._setup_mode = "converter"
    c._status = {"converter": {"ready": True}}
    c._render_setup = lambda: None
    asyncio.run(c._conv_setup())

    def val(k):
        return c._cfg_values("converter")[k]["value"]

    assert val("OUTPUT_DIR").endswith("output/visage/my_trees")
    for choice in (
        "fmt:ahf_mergetree_ascii",
        "ofmt:lhalo_binary",
        "nfiles:8",
        "ntrees:100",
    ):
        asyncio.run(c._setup_choose(choice))
    assert val("FORMAT_ID") == "ahf_mergetree_ascii"
    assert val("OUTPUT_FORMAT") == "lhalo_binary"
    assert val("N_OUTPUT_FILES") == "8"
    assert val("N_TREES") == "100"
    asyncio.run(c._setup_choose("ntrees:0"))
    assert val("N_TREES") == ""
    c._cfg_set("converter", c._name_values("converter", "bolshoi"))
    assert val("OUTPUT_DIR").endswith("output/visage/bolshoi")


def test_typing_the_folder_picks_the_format_it_looks_like(tmp_path):
    c = _ctrl()
    c._conv_dir = _checkout(
        tmp_path,
        {"subfind_lhalotree_binary": "subfind_lhalotree_binary.py"},
        ["subfind_lhalotree_binary"],
    )
    trees = tmp_path / "trees"
    trees.mkdir()
    (trees / "trees_063.0").write_bytes(b"x")
    c._setup_mode = "converter"
    c._status = {"converter": {"ready": True}}
    c._render_setup = lambda: None
    asyncio.run(c._conv_setup())
    c._st.wiz_view = "setup"
    c._on_conv_input(wiz_conv_input=str(trees))
    vals = c._cfg_values("converter")
    assert vals["INPUT"]["value"] == str(trees)
    assert vals["FORMAT_ID"]["value"] == "subfind_lhalotree_binary"
    groups, note, _name = c._conv_groups(vals)
    assert note == ""
    assert "look like" in groups[0]["note"]
    fmt = groups[1]["items"][0]
    assert fmt["on"] and "matches the files" in fmt["sub"]


def test_progress_from_the_converters_output():
    c = _ctrl()
    c._st.wiz_conv_text = conv.JOB_TEMPLATE
    c._run_init("converter")
    c._st.wiz_view = "run"
    c._run_output(b"2026-12-26 INFO Driver imported: drivers.x\r\n")
    assert c._run["stage"] == 1
    c._run_output(b"Converting trees:  42%|####      | 42/100 [00:01<00:01]\r")
    c._run_publish(force=True)
    assert c._st.wiz_run["pct"] == 42
    c._run_output(b"2026-12-26 INFO Conversion complete. Output: x\r\n")
    assert c._run["stage"] == 2 and c._run["pct"] == 100


def test_card_sits_after_sageswarm():
    from visage.wizard.controller import _MODE_ACTIONS, _MODE_META

    order = list(_MODE_META)
    assert order.index("converter") == order.index("sageswarm") + 1
    assert set(_MODE_ACTIONS["converter"]) == {
        "run",
        "install",
        "update",
        "clone",
    }
