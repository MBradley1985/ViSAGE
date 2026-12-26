"""Tests for the tree converter in Launch Mode (visage/wizard/converter.py):
the job it writes for the converter's direct mode, the formats it offers,
what it sees in a tree folder, and its setup and run screens."""

from __future__ import annotations

import asyncio
import json
import tomllib
from pathlib import Path

import pytest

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


def _auditor_script(d: Path, names: str) -> None:
    (d / "scripts").mkdir(parents=True, exist_ok=True)
    (d / "scripts" / "run_auditor.sh").write_text(
        'if [ -z "${AUDITOR_CLI:-}" ]; then\n'
        f"    for candidate in {names}; do\n"
        '        if command -v "$candidate"; then break; fi\n'
        "    done\nfi\n"
    )


def test_assistants_come_from_the_converters_own_list(tmp_path, monkeypatch):
    d = tmp_path / "conv"
    _auditor_script(d, "one two three")
    assert conv.assistants(d) == ["one", "two", "three"]
    assert conv.assistants(tmp_path / "none") == []
    installed = {"two", "three"}
    monkeypatch.setattr(
        conv.shutil, "which", lambda n: f"/bin/{n}" if n in installed else None
    )
    assert conv.assistant(d) == "two"  # the first installed, in its order
    assert conv.assistant(d, "three") == "three"  # chosen and installed
    assert conv.assistant(d, "one") == "two"  # chosen but missing
    assert conv.assistant(d, "other") == "two"  # not one it supports
    installed.clear()
    assert conv.assistant(d) is None


def test_env_keeps_the_persons_own_lines(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "SECRET_KEY=abc\n# PYTHON_BIN=old comment\nPYTHON_BIN=python3\n"
    )
    conv.write_env(
        tmp_path, {"PYTHON_BIN": "/venv/python", "SAGE_BINARY_PATH": "/s"}
    )
    lines = env.read_text().splitlines()
    assert "SECRET_KEY=abc" in lines
    assert "# PYTHON_BIN=old comment" in lines
    assert (
        "PYTHON_BIN=/venv/python" in lines
        and "PYTHON_BIN=python3" not in lines
    )
    assert lines[-1] == "SAGE_BINARY_PATH=/s"
    conv.write_env(tmp_path, {"SAGE_BINARY_PATH": "/t"})
    assert env.read_text().count("SAGE_BINARY_PATH") == 1


def test_trees_are_linked_in_not_copied(tmp_path):
    d = tmp_path / "conv"
    d.mkdir()
    trees, other = tmp_path / "trees", tmp_path / "other"
    trees.mkdir()
    other.mkdir()
    link = conv.link_input(d, "run1", trees)
    assert link.is_symlink() and link.resolve() == trees.resolve()
    conv.link_input(d, "run1", other)  # an old link is replaced
    assert link.resolve() == other.resolve()
    real = d / "input" / "run2"
    real.mkdir()
    conv.link_input(d, "run2", trees)  # a real folder is left alone
    assert real.is_dir() and not real.is_symlink()


def test_something_else_card_hands_over_to_the_ai_route(tmp_path, monkeypatch):
    c = _ctrl()
    c._conv_dir = _checkout(
        tmp_path,
        {"ahf_mergetree_ascii": "ahf_mergetree_ascii.py"},
        ["ahf_mergetree_ascii"],
    )
    _auditor_script(c._conv_dir, "helper")
    c._setup_mode = "converter"
    c._status = {"converter": {"ready": True}}
    c._render_setup = lambda: None
    asyncio.run(c._conv_setup())
    monkeypatch.setattr(conv.shutil, "which", lambda n: None)
    groups, _, _ = c._conv_groups(c._cfg_values("converter"))
    card = groups[1]["items"][-1]
    assert card["label"] == "Something else" and card["off"]
    monkeypatch.setattr(conv.shutil, "which", lambda n: f"/bin/{n}")
    asyncio.run(c._setup_choose(f"fmt:{conv.AI}"))
    groups, _, _ = c._conv_groups(c._cfg_values("converter"))
    assert groups[1]["items"][-1]["on"] and not groups[1]["items"][-1]["off"]
    assert "approve each stage" in groups[1]["note"]
    # The output choices belong to the direct route: the AI route asks.
    assert [g["title"] for g in groups] == ["Merger trees", "Their format"]


def test_typing_reaches_the_program_only_while_it_takes_input():
    import base64

    c = _ctrl()
    got = []

    class _Proc:
        def write(self, data):
            got.append(data)

    c._run_proc = _Proc()
    key = "page.1:" + base64.b64encode(b"y\r").decode()
    c._on_pty_input(wiz_pty_input=key)
    assert got == []  # not an interactive run
    c._st.wiz_term_input = True
    c._on_pty_input(wiz_pty_input=key)
    assert c._st.wiz_pty_ack == "page.1"  # the page sends the next batch
    c._on_pty_input(wiz_pty_input=key)  # sent again (no answer seen): once
    c._on_pty_input(wiz_pty_input="junk")
    assert got == [b"y\r"]
    c._on_pty_input(wiz_pty_input="page.2:" + base64.b64encode(b"es").decode())
    assert got == [b"y\r", b"es"] and c._st.wiz_pty_ack == "page.2"
    c._run_proc = None
    c._on_pty_input(wiz_pty_input="page.3:" + base64.b64encode(b"x").decode())
    assert got == [b"y\r", b"es"]  # nothing running: dropped


def test_scale_factors_found_beside_the_trees(tmp_path):
    trees = tmp_path / "trees"
    trees.mkdir()
    (trees / "trees_063.0").write_bytes(b"\0" * 64)
    (trees / "notes.txt").write_text("2\n1\n")  # falls: not a list
    assert conv.scale_factors(trees)[0] is None
    (trees / "sim.a_list").write_text("# a\n0.1\n0.5\n1.0\n")
    vals, src = conv.scale_factors(trees)
    assert vals == [0.1, 0.5, 1.0] and "sim.a_list" in src
    assert conv.scale_factors(tmp_path / "none")[0] is None


def test_gadget4_scale_factors_from_its_own_table(tmp_path):
    h5py = pytest.importorskip("h5py")
    trees = tmp_path / "g4"
    trees.mkdir()
    with h5py.File(trees / "trees.hdf5", "w") as h:
        h["TreeTimes"] = [0.2, 0.6, 1.0]
    vals, src = conv.scale_factors(trees)
    assert vals == pytest.approx([0.2, 0.6, 1.0]) and "TreeTimes" in src


def test_sage26_par_keeps_the_template_and_sets_the_simulation():
    templ = (
        "TreeName      trees_063   % names\n"
        "TreeType      lhalo_binary\n"
        "PartMass      0.0860657\n"
        "SfrEfficiency 0.05\n"
    )
    out = conv.sage26_par(
        templ,
        {"TreeName": "run_STC", "TreeType": "lhalo_hdf5", "PartMass": "0.1"},
    )
    assert "TreeName      run_STC   % names" in out
    assert "TreeType      lhalo_hdf5" in out and "PartMass      0.1" in out
    assert "SfrEfficiency 0.05" in out


def test_repeated_keys_are_found():
    text = "A 1\n% A 2\nB 2 % note\n-> 63 37\nA 3\n"
    assert conv.repeated_keys(text) == ["A"]
