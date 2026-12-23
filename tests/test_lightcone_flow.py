"""Tests for the LightSAGE (sage-lightcone) wizard flow (discovery, build
detection, run-script seeding). The flow clones/builds/runs a third-party
package, so we only ever exercise the pure helpers here — no network or
subprocess calls."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from visage.wizard.controller import (
    WizardController,
    _STEPS,
    _STEPS_SAGELIGHTCONE,
    _LC_RUN_SCRIPT,
    _LC_RUN_SCRIPT_TEMPLATE,
)


class _FakeState:
    def __init__(self):
        object.__setattr__(self, "_d", {})

    def __setattr__(self, k, v):
        self._d[k] = v

    def __getattr__(self, k):
        try:
            return self._d[k]
        except KeyError as exc:
            raise AttributeError(k) from exc

    def __setitem__(self, k, v):
        self._d[k] = v

    def __getitem__(self, k):
        return self._d[k]

    def flush(self):
        pass


class _FakeCtrl:
    def set(self, name):
        def deco(fn):
            return fn

        return deco


class _FakeServer:
    def __init__(self):
        self.state = _FakeState()
        self.controller = _FakeCtrl()


def _ctrl():
    return WizardController(_FakeServer(), 0, auto_start=False)


def _make_checkout(root: Path, name: str = "LightSAGE") -> Path:
    """A minimal directory that looks like a LightSAGE (sage-lightcone) checkout."""
    lc = root / name
    (lc / "scripts").mkdir(parents=True)
    (lc / "scripts" / "sage2kdtree.sh").write_text("#!/bin/bash\n")
    (lc / "scripts" / "lightcone.sh").write_text("#!/bin/bash\n")
    (lc / "build_platform_aware.sh").write_text("#!/bin/bash\n")
    return lc


def test_steps_have_same_chip_count():
    # The header renders a fixed number of chips (len(_STEPS)); the lightcone
    # labels must match that count or the UI would over/under-fill.
    assert len(_STEPS_SAGELIGHTCONE) == len(_STEPS) == 6


def test_find_sagelightcone_by_scripts(tmp_path, monkeypatch):
    lc = _make_checkout(tmp_path)  # default name: LightSAGE
    monkeypatch.chdir(tmp_path)
    c = _ctrl()
    # Discovery searches cwd/parent/home; cwd is tmp_path so it finds lc.
    assert c._find_sagelightcone() == lc


def test_find_sagelightcone_back_compat_alias(tmp_path, monkeypatch):
    # A checkout under the upstream repo's own name (pre-rebrand / manual
    # clone) is still discovered.
    lc = _make_checkout(tmp_path, name="sage-lightcone")
    monkeypatch.chdir(tmp_path)
    c = _ctrl()
    assert c._find_sagelightcone() == lc


def test_find_sagelightcone_requires_wrapper_script(tmp_path, monkeypatch):
    # A directory named LightSAGE but without the wrapper script is not it.
    (tmp_path / "LightSAGE").mkdir()
    monkeypatch.chdir(tmp_path)
    c = _ctrl()
    assert c._find_sagelightcone() is None


def test_lc_built_detects_executables(tmp_path):
    lc = _make_checkout(tmp_path)
    c = _ctrl()

    built, tools = c._lc_built(lc)
    assert built is False and tools == []

    (lc / "bin").mkdir()
    (lc / "bin" / "sage2kdtree").write_text("")
    built, tools = c._lc_built(lc)
    assert built is True and tools == ["sage2kdtree"]

    (lc / "bin" / "cli_lightcone").write_text("")
    built, tools = c._lc_built(lc)
    assert built is True and tools == ["sage2kdtree", "cli_lightcone"]


def test_lc_script_path_is_outside_repo(tmp_path):
    # The editable run script must live under ~/.visage, never in the checkout.
    c = _ctrl()
    p = c._lc_script_path()
    assert p == Path.home() / ".visage" / _LC_RUN_SCRIPT
    assert "LightSAGE" not in str(p)


def test_lc_config_resyncs_stale_lightcone_dir(tmp_path, monkeypatch):
    # A saved run_lightcone.sh can point at a checkout that no longer exists
    # (moved, deleted, or cloned under an older folder-naming convention).
    # LIGHTCONE_DIR is an environment fact with exactly one correct answer
    # (unlike the ra/dec/z ranges, which are genuine user preferences), so
    # loading a stale script must still resync it to whatever this session
    # actually found and verified.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    lc = _make_checkout(tmp_path, name="LightSAGE")
    (lc / "bin").mkdir()
    (lc / "bin" / "sage2kdtree").write_text("")
    (lc / "bin" / "cli_lightcone").write_text("")

    stale_dir = tmp_path / "sage-lightcone"  # old alias; doesn't exist anymore
    script_path = tmp_path / ".visage" / _LC_RUN_SCRIPT
    script_path.parent.mkdir(parents=True)
    script_path.write_text(
        _LC_RUN_SCRIPT_TEMPLATE.format(
            lightcone_dir=str(stale_dir),
            sage_output_dir="/x/out",
            param_file="/x/m.par",
            alist_file="/x/a_list",
            outdir="/x/sage_outputs/lightcone",
            python_exe="/usr/bin/python3",
        )
    )

    c = _ctrl()
    c._lc_dir = lc
    asyncio.run(c._step_lc_config())

    text = c._st.wiz_lc_script_text
    assert f'LIGHTCONE_DIR="{lc}"' in text
    assert str(stale_dir) not in text


def test_lc_scan_offers_load_existing(tmp_path, monkeypatch):
    # The LightSAGE screen always offers "Load existing", and it
    # discovers cli_lightcone .h5 files in the standard output folder so they
    # can be opened without building/running anything.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)  # no legacy dir
    monkeypatch.chdir(tmp_path)
    lcdir = tmp_path / "sage_outputs" / "lightcone"
    lcdir.mkdir(parents=True)
    import numpy as _np
    import h5py as _h5

    cone = lcdir / "lightcone.h5"
    with _h5.File(cone, "w") as f:
        f["Posx"] = _np.zeros(3)
        f["Posy"] = _np.zeros(3)
        f["Posz"] = _np.zeros(3)

    c = _ctrl()
    found = c._discover_lightcones()
    assert cone.resolve() in found

    # The LightSAGE screen offers Load existing, and counts the cone.
    asyncio.run(c._step_lc_scan())
    info = c._st.wiz_mode_info
    assert c._st.wiz_view == "mode"
    assert "act:sagelightcone:load" in [a["value"] for a in info["actions"]]
    assert {"text": f"{len(found)} lightcones", "ok": True} in info["chips"]

    asyncio.run(c._step_lc_load())
    vals = [ch["value"] for ch in c._st.wiz_choices]
    assert any(v == f"lc_open:{cone.resolve()}" for v in vals)


_OLD_FORMAT_LC_SCRIPT = """\
#!/bin/bash
set -e
LIGHTCONE_DIR="/old/LightSAGE"
SAGE_OUTPUT_DIR="/x/sage/output/millennium"
PARAM_FILE="/x/sage/input/millennium.par"
ALIST_FILE="/x/sage/input/millennium/trees/millennium.a_list"
KDTREE_OUT="./millennium-kdtree.h5"
RAMIN=0
RAMAX=10
DECMIN=0
DECMAX=5
ZMIN=0
ZMAX=0.1
OUTDIR="./lightcone_output"
OUTFILE="lightcone.h5"
SED_ENABLED=1
SED_BANDS="sdss_u sdss_g sdss_r sdss_i sdss_z"
SED_FRAME="both"
"""


def test_lc_config_migrates_old_format_script(tmp_path, monkeypatch):
    # A script saved before the per-band checkbox refactor has a single
    # SED_BANDS text field and no BAND_*_ENABLED keys at all -- loading it
    # must upgrade the structure (so the new checkboxes actually appear in
    # the parameter form) while carrying forward every value the user could
    # have customized, mapping the old band list onto the new checkboxes.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    lc = _make_checkout(tmp_path, name="LightSAGE")
    (lc / "bin").mkdir()
    (lc / "bin" / "sage2kdtree").write_text("")
    (lc / "bin" / "cli_lightcone").write_text("")

    script_path = tmp_path / ".visage" / _LC_RUN_SCRIPT
    script_path.parent.mkdir(parents=True)
    script_path.write_text(_OLD_FORMAT_LC_SCRIPT)

    c = _ctrl()
    c._lc_dir = lc
    asyncio.run(c._step_lc_config())

    text = c._st.wiz_lc_script_text
    # Structure upgraded: survey checkboxes present, old text field gone.
    assert "SURVEY_SDSS_ENABLED" in text
    assert "SED_BANDS" not in text and "BAND_" not in text
    # User's chosen values carried forward.
    assert 'SAGE_OUTPUT_DIR="/x/sage/output/millennium"' in text
    assert "DECMAX=5" in text and "ZMAX=0.1" in text
    assert "SED_ENABLED=1" in text
    assert "SED_FRAME" not in text  # (rest-frame magnitudes: SAGE26's own)
    # Old SED_BANDS mapped onto the matching survey...
    assert "SURVEY_SDSS_ENABLED=1" in text
    # ...and surveys NOT in the old list are off, not defaulted on.
    assert "SURVEY_GALEX_ENABLED=0" in text
    assert "SURVEY_WISE_ENABLED=0" in text
    # Old hardcoded OUTDIR default upgraded to the new convention.
    assert 'OUTDIR="./lightcone_output"' not in text
    assert "sage_outputs/lightcone" in text.replace("\\", "/")
    # The KD-tree goes beside the lightcone, not into ~/.visage.
    assert "KDTREE_OUT" not in text
    assert 'kdtree_out="$OUTDIR/' in text
    # LIGHTCONE_DIR also resynced (migration regenerates from the seed
    # template, which already fills the verified checkout).
    assert f'LIGHTCONE_DIR="{lc}"' in text


def test_lc_migrate_script_is_noop_for_current_format():
    from visage.wizard.controller import _LC_RUN_SCRIPT_TEMPLATE

    c = _ctrl()
    current = _LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir="/x/LightSAGE",
        sage_output_dir="/x/out",
        param_file="/x/m.par",
        alist_file="/x/a_list",
        outdir="/x/sage_outputs/lightcone",
        python_exe="/usr/bin/python3",
    )
    assert c._lc_migrate_script(current) == current


def test_lc_migrate_adds_alist_and_keeps_choices(tmp_path, monkeypatch):
    # A 2.2.0-era script has the band checkboxes but predates --alist. Loading
    # it must upgrade the SED call to pass --alist (so relative header a_list
    # paths resolve) while preserving the user's band + dust choices.
    from visage.wizard.controller import _LC_RUN_SCRIPT_TEMPLATE

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    lc = _make_checkout(tmp_path, name="LightSAGE")
    (lc / "bin").mkdir()
    (lc / "bin" / "sage2kdtree").write_text("")
    (lc / "bin" / "cli_lightcone").write_text("")

    # Simulate a pre-alist script: current template with the --alist line and
    # a couple of choices changed.
    text = _LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir=str(lc),
        sage_output_dir="/x/out",
        param_file="/x/m.par",
        alist_file="/x/trees/a_list",
        outdir="/x/sage_outputs/lightcone",
        python_exe="/usr/bin/python3",
    )
    text = text.replace('\\\n      --alist "$ALIST_FILE"', "")  # drop --alist
    text = text.replace("SURVEY_WISE_ENABLED=1", "SURVEY_WISE_ENABLED=0")
    text = text.replace("SED_LINES_ENABLED=1", "SED_LINES_ENABLED=0")
    assert "--alist" not in text  # precondition

    script_path = tmp_path / ".visage" / _LC_RUN_SCRIPT
    script_path.parent.mkdir(parents=True)
    script_path.write_text(text)

    c = _ctrl()
    c._lc_dir = lc
    asyncio.run(c._step_lc_config())
    out = c._st.wiz_lc_script_text

    assert '--alist "$ALIST_FILE"' in out  # upgraded
    assert "SURVEY_WISE_ENABLED=0" in out  # user's unticked survey preserved
    assert "SED_LINES_ENABLED=0" in out  # user's lines choice preserved


def test_lc_seed_script_prefills_sage_paths(tmp_path):
    c = _ctrl()
    c._lc_dir = tmp_path / "LightSAGE"
    c._sage26_dir = tmp_path / "SAGE26"
    text = c._lc_seed_script()

    assert str(c._lc_dir) in text  # LIGHTCONE_DIR filled in
    assert str(c._sage26_dir / "output" / "millennium") in text
    assert str(c._sage26_dir / "input" / "millennium.par") in text
    # Calls the repo wrappers, never edits the repo.
    assert "scripts/sage2kdtree.sh" in text
    assert "scripts/lightcone.sh" in text


def test_lc_seed_script_falls_back_without_sage26():
    c = _ctrl()
    c._lc_dir = None
    c._sage26_dir = None
    text = c._lc_seed_script()
    assert "/path/to/LightSAGE" in text
    assert "../SAGE26/output/millennium" in text


def test_lc_seed_script_outdir_uses_sage_outputs(tmp_path, monkeypatch):
    # Output should land in ViSAGE's standard sage_outputs/ folder (same
    # convention as screenshots/recordings/catalogues), not a scratch dir
    # buried in ~/.visage.
    monkeypatch.chdir(tmp_path)
    c = _ctrl()
    text = c._lc_seed_script()
    expected = str(tmp_path / "sage_outputs" / "lightcone")
    assert f'OUTDIR="{expected}"' in text
    assert 'mkdir -p "$OUTDIR"' in text


def test_run_template_formats_cleanly():
    # No stray braces that would break str.format on the shell body.
    s = _LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir="/x/LightSAGE",
        sage_output_dir="/x/out",
        param_file="/x/m.par",
        alist_file="/x/a_list",
        outdir="/x/sage_outputs/lightcone",
        python_exe="/usr/bin/python3",
    )
    assert "sage2kdtree.sh" in s and "lightcone.sh" in s
    assert "$LIGHTCONE_DIR" in s
    assert "/usr/bin/python3" in s and "visage.sed.photometry" in s


def test_run_template_offers_surveys_as_checkboxes():
    # Each survey is a SURVEY_<KEY>_ENABLED checkbox ticking its whole
    # filter set; the params parser picks them up plus SED_ENABLED
    # -- but NOT the lowercase internal accumulator vars (never editable, or
    # a user's edit could desync them from the checkboxes above).
    from visage.sed.filters import SURVEYS
    from visage.wizard.controller import _parse_params

    s = _LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir="/x/LightSAGE",
        sage_output_dir="/x/out",
        param_file="/x/m.par",
        alist_file="/x/a_list",
        outdir="/x/sage_outputs/lightcone",
        python_exe="/usr/bin/python3",
    )
    assert "SED_BANDS" not in s and "BAND_" not in s
    keys = [p["key"] for p in _parse_params(s, "sh")]
    for key, _, filters, on in SURVEYS:
        assert f"SURVEY_{key}_ENABLED={int(on)}" in s
        assert f"SURVEY_{key}_ENABLED" in keys
        assert " ".join(filters) in s  # its filters go to --bands
    assert "SED_ENABLED=1" in s  # photometry on by default
    assert "SED_ENABLED" in keys and "SED_FRAME" not in keys
    assert "sed_bands" not in keys and "bands_csv" not in keys


def test_survey_checkbox_label_names_the_survey():
    from visage.wizard.controller import WizardController

    assert (
        WizardController._pretty_param_label("SURVEY_SDSS_ENABLED")
        == "SDSS (ugriz)"
    )


def test_run_template_observes_sage26s_light():
    # The photometry stage observes SAGE26's own spectra (MentariSEDOn):
    # no SED synthesis options left, and SAGE26's folder is passed on.
    s = _LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir="/x/LightSAGE",
        sage_output_dir="/x/out",
        param_file="/x/m.par",
        alist_file="/x/a_list",
        outdir="/x/sage_outputs/lightcone",
        python_exe="/usr/bin/python3",
    )
    from visage.wizard.controller import _parse_params

    keys = [p["key"] for p in _parse_params(s, "sh")]
    assert "SED_LINES_ENABLED" in keys and "SED_NOISE_ENABLED" in keys
    for gone in ("SED_METALLICITY_ENABLED", "SED_DUST_ENABLED", "SED_DUST2"):
        assert gone not in keys
    assert '--sage-dir "$SAGE_OUTPUT_DIR"' in s
    assert "Photometry not made (see the message above)" in s

    import inspect
    from visage.sed.photometry import compute_photometry

    params = inspect.signature(compute_photometry).parameters
    assert {"lines", "sage_dir", "bands"} <= set(params)
    assert "frame" not in params  # rest-frame magnitudes are SAGE26's


def test_run_template_forwards_alist_to_sed():
    # The SED stage must be handed the absolute ALIST_FILE explicitly — the
    # path in the lightcone header is relative to the original SAGE run dir
    # (e.g. microUchuu's) and won't resolve from where the SED step runs.
    s = _LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir="/x/LightSAGE",
        sage_output_dir="/x/out",
        param_file="/x/m.par",
        alist_file="/x/trees/a_list",
        outdir="/x/sage_outputs/lightcone",
        python_exe="/usr/bin/python3",
    )
    assert '--alist "$ALIST_FILE"' in s


def test_resolve_alist(tmp_path):
    from visage.sed.photometry import _resolve_alist

    lc = tmp_path / "sage_outputs" / "lightcone" / "lc.h5"
    lc.parent.mkdir(parents=True)
    al = tmp_path / "trees" / "scale.txt"
    al.parent.mkdir(parents=True)
    al.write_text("1.0\n")

    # explicit override wins even when the header value is bogus
    assert _resolve_alist("bogus/rel.txt", str(al), lc) == al
    # relative header path resolves against an ancestor of the lightcone dir
    got = _resolve_alist("trees/scale.txt", None, lc)
    assert got is not None and got.samefile(al)
    # genuinely missing -> None (caller raises a helpful error)
    assert _resolve_alist("nope/missing.txt", None, lc) is None


def test_pretty_param_label_shortens_band_checkboxes():
    from visage.wizard.controller import WizardController

    assert (
        WizardController._pretty_param_label("BAND_SDSS_G_ENABLED") == "sdss_g"
    )
    assert (
        WizardController._pretty_param_label("BAND_2MASS_KS_ENABLED")
        == "2mass_ks"
    )
    # Non-BAND checkboxes (and everything else) are left alone.
    assert WizardController._pretty_param_label("SED_ENABLED") == "SED_ENABLED"


# ── Lightcone reader / output-format tests ────────────────────────────────

import numpy as np  # noqa: E402
import h5py  # noqa: E402


def _make_lightcone(path, n=200):
    """Write a minimal but conformant flat lightcone HDF5 file."""
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        # Observer-frame cone-ish positions
        dist = rng.uniform(20, 400, n)
        f["Posx"] = dist.astype(np.float64)
        f["Posy"] = rng.uniform(0, 40, n)
        f["Posz"] = rng.uniform(0, 40, n)
        f["StellarMass"] = rng.uniform(0.001, 5.0, n)  # 1e10 Msun/h
        f["Mvir"] = rng.uniform(0.01, 50.0, n)
        f["Rvir"] = rng.uniform(0.05, 0.5, n)
        f["Vmax"] = rng.uniform(50, 400, n)
        f["ColdGas"] = rng.uniform(0.0, 1.0, n)
        f["SfrDisk"] = rng.uniform(0, 5, n)
        f["SfrBulge"] = rng.uniform(0, 1, n)
        # half centrals, half satellites
        t = np.zeros(n, np.int64)
        t[n // 2 :] = 1
        f["Type"] = t
        f["GalaxyIndex"] = np.arange(n, dtype=np.int64)
        f["CentralGalaxyIndex"] = np.arange(n, dtype=np.int64)
        f["SnapNum"] = rng.integers(58, 64, n).astype(np.int64)
        f["redshift_cosmological"] = rng.uniform(0.0, 0.2, n)
        hdr = f.create_group("SageOutputHeader")
        sim = hdr.create_group("Simulation")
        sim.attrs["hubble_h"] = 0.73
        lch = f.create_group("LightconeOutputHeader")
        lch.attrs["zmax"] = 0.2


def test_reader_builds_galaxies_and_haloes(tmp_path):
    from visage.io.lightcone_reader import load_lightcone_snapshot

    p = tmp_path / "lightcone.h5"
    _make_lightcone(p, n=200)
    lc = load_lightcone_snapshot(p, min_stellar_mass=0.0, min_halo_mass=0.0)

    assert lc.count == 200
    assert lc.galaxies.positions.shape == (200, 3)
    # StellarMass converted 1e10 Msun/h -> Msun
    assert lc.galaxies.stellar_mass.max() > 1e9
    # Host haloes = the Type==0 centrals (100 of them).
    assert lc.halos.count == 100
    assert lc.hubble_h == 0.73
    assert lc.snapnum.min() >= 58 and lc.snapnum.max() <= 63
    assert 0.0 <= lc.redshift.min() and lc.redshift.max() <= 0.2
    # bounds/extent sane
    assert lc.box_extent > 0
    assert "StellarMass" in lc.present_fields


def test_catalogue_export_flat_lightcone_includes_sed(tmp_path):
    # Exporting a lightcone must read the FLAT file (no Snap_N group) and
    # carry its synthetic-photometry columns through.
    from visage.utils.catalogue import write_catalogue

    p = tmp_path / "lightcone.h5"
    _make_lightcone(p, n=60)
    with h5py.File(p, "a") as f:
        f["mag_rest_sdss_g"] = np.linspace(-22, -16, 60).astype(np.float32)
        f["mag_obs_sdss_r"] = np.linspace(18, 24, 60).astype(np.float32)

    out = tmp_path / "cat.csv"
    write_catalogue(
        hdf5_path=p,
        snap_num=0,
        snap_label="lightcone",
        sage_indices=np.arange(30, dtype=np.int64),
        out_path=out,
        fmt="csv",
        scope_label="Whole Lightcone",
        flat=True,
    )
    lines = [
        ln for ln in out.read_text().splitlines() if not ln.startswith("#")
    ]
    header = lines[0].split(",")
    assert "Posx" in header and "StellarMass" in header
    assert "mag_rest_sdss_g" in header and "mag_obs_sdss_r" in header
    assert len(lines) - 1 == 30  # 30 data rows


def test_reader_mass_floor_and_downsample(tmp_path):
    from visage.io.lightcone_reader import load_lightcone_snapshot

    p = tmp_path / "lightcone.h5"
    _make_lightcone(p, n=500)
    lc = load_lightcone_snapshot(p, min_stellar_mass=1e30, min_halo_mass=0.0)
    assert lc.count == 0  # impossible floor drops everything

    lc2 = load_lightcone_snapshot(p, min_stellar_mass=0.0, max_galaxies=50)
    assert lc2.count == 50  # downsampled


def test_reader_rejects_non_lightcone(tmp_path):
    from visage.io.lightcone_reader import load_lightcone_snapshot

    p = tmp_path / "bad.h5"
    with h5py.File(p, "w") as f:
        f["NotPositions"] = np.arange(10)
    try:
        load_lightcone_snapshot(p)
        raise AssertionError("expected KeyError")
    except KeyError:
        pass


def test_param_form_parse_apply_shell():
    from visage.wizard.controller import _parse_params, _apply_params

    sh = (
        'CONFIG="../a b.par"   # config path\n'
        "RAMIN=0;  RAMAX=10    # ra range\n"
        "PARTICLES=25\n"
        'python3 ./main.py -c "$CONFIG" -o "$OUT"\n'
    )
    params = _parse_params(sh, "sh")
    keys = [p["key"] for p in params]
    # every VAR=value parses, incl. two on one line; $refs/flags ignored
    assert keys == ["CONFIG", "RAMIN", "RAMAX", "PARTICLES"]
    assert {p["key"]: p["value"] for p in params}["CONFIG"] == "../a b.par"

    for p in params:
        if p["key"] == "RAMAX":
            p["value"] = "4"
        if p["key"] == "CONFIG":
            p["value"] = "/new path.par"
    out = _apply_params(sh, params, "sh")
    assert "RAMIN=0;  RAMAX=4" in out  # only RAMAX changed, layout kept
    assert 'CONFIG="/new path.par"' in out  # stayed quoted
    assert "# ra range" in out and "# config path" in out  # comments kept
    assert '-c "$CONFIG"' in out  # command line untouched


def test_param_form_parse_apply_par():
    from visage.wizard.controller import _parse_params, _apply_params

    par = (
        "%----- section -----\n"
        "FileNameGalaxies   model\n"
        "%OutputDir  /commented/out\n"
        "Omega           0.25\n"
        "OmegaLambda     0.75\n"
        "OutputFormat    sage_hdf5 % binary or hdf5\n"
        "-> 63 37 32\n"
    )
    params = _parse_params(par, "par")
    keys = [p["key"] for p in params]
    assert keys == ["FileNameGalaxies", "Omega", "OmegaLambda", "OutputFormat"]

    for p in params:
        if p["key"] == "Omega":
            p["value"] = "0.30"
    out = _apply_params(par, params, "par")
    lines = out.splitlines()
    assert any(ln.startswith("Omega ") and "0.30" in ln for ln in lines)
    # OmegaLambda (prefix collision) is untouched
    assert any("OmegaLambda" in ln and "0.75" in ln for ln in lines)
    # comments, commented-out line and the -> directive are preserved
    assert "%OutputDir  /commented/out" in out
    assert "% binary or hdf5" in out
    assert "-> 63 37 32" in out


def test_param_form_pool_roundtrip():
    """The form binds each option to its own wiz_pv_<i> scalar; edits made
    there must fold back into the config text on sync."""
    c = _ctrl()
    text = "CONFIG_PATH=/a.par\nRAMIN=0\nRAMAX=10\nOUTFILE=out.h5\n"
    c._st.wiz_lc_script_text = text
    c._show_params(text, "sh", "lc")
    # pool populated + count set
    assert c._st.wiz_param_count == 4
    assert c._param_keys == ["CONFIG_PATH", "RAMIN", "RAMAX", "OUTFILE"]
    assert c._st["wiz_pl_2"] == "RAMAX" and c._st["wiz_pv_2"] == "10"
    # simulate the user editing the RAMAX + OUTFILE boxes (client → scalar var)
    c._st["wiz_pv_2"] = "4"
    c._st["wiz_pv_3"] = "cone.h5"
    # sync folds the edited scalar values back into the script text
    c._sync_params_to_text()
    out = c._st.wiz_lc_script_text
    assert "RAMAX=4" in out and "OUTFILE=cone.h5" in out
    assert "RAMIN=0" in out  # untouched value preserved


def test_wizard_parses_output_file():
    c = _ctrl()
    c._st.wiz_lc_script_text = (
        'OUTDIR="./lightcone_output"\nOUTFILE="cone.h5"\n'
    )
    out = c._lc_output_file()
    assert out is not None
    assert out.name == "cone.h5"
    assert out.parent.name == "lightcone_output"
    # lives under the ViSAGE-managed run dir, never the repo
    assert ".visage" in str(out)


def test_mpi_is_an_option_off_by_default(tmp_path):
    """LightSAGE is built with MPI when it can be, but the cone runs over
    MPI ranks only when chosen (LIGHTCONE_MPI_ENABLED, off by default), and
    the choice is offered only for an MPI build."""
    from visage.wizard import controller as c
    from visage.wizard.screens import _lc_mpi_tile

    build = c._LC_BUILD_SCRIPT_TEMPLATE.format(lc_dir="/lc", patch_dir="/p")
    assert "-DUSE_MPI=$USE_MPI" in build and "bin/visage-mpi" in build
    run = c._LC_RUN_SCRIPT_TEMPLATE
    assert "\nLIGHTCONE_MPI_ENABLED=0\n" in run
    gate = run[run.index('if [ "$LIGHTCONE_MPI_ENABLED" = "1" ]') :]
    assert "visage-mpi" in gate.split("then")[0]
    assert "LIGHTCONE_MPIRUN" in gate

    lc = tmp_path / "LightSAGE"
    (lc / "bin").mkdir(parents=True)
    vals = {
        "LIGHTCONE_DIR": {"value": str(lc)},
        "LIGHTCONE_MPI_ENABLED": {"value": "0"},
    }
    assert _lc_mpi_tile(vals) is None  # no MPI build: not offered
    (lc / "bin" / "visage-mpi").write_text("OFF\n")
    assert _lc_mpi_tile(vals) is None
    (lc / "bin" / "visage-mpi").write_text("ON\n")
    tile = _lc_mpi_tile(vals)
    assert tile["on"] is False and tile["value"].endswith(
        "LIGHTCONE_MPI_ENABLED"
    )


def test_compress_is_an_option_off_by_default():
    from visage.wizard import controller as c
    from visage.wizard.screens import _lc_compress_tile

    run = c._LC_RUN_SCRIPT_TEMPLATE
    assert "\nLIGHTCONE_COMPRESS_ENABLED=0\n" in run
    assert 'lc_compress="--compress"' in run and "$lc_compress" in run
    tile = _lc_compress_tile({"LIGHTCONE_COMPRESS_ENABLED": {"value": "0"}})
    assert tile["on"] is False and "COMPRESS" in tile["value"]
    assert _lc_compress_tile({}) is None


def test_photometry_columns_follow_the_cones_compression(tmp_path):
    import h5py
    import numpy as np

    from visage.sed.photometry import cone_filters, write_photometry

    plain, packed = tmp_path / "plain.h5", tmp_path / "packed.h5"
    with h5py.File(plain, "w") as f:
        f["ra"] = np.zeros(10)
    with h5py.File(packed, "w") as f:
        f.create_dataset(
            "ra", data=np.zeros(10), compression="gzip", shuffle=True
        )
    for path in (plain, packed):
        write_photometry(path, {"mag_obs_sdss_r": np.arange(10.0)})
    with h5py.File(plain) as f:
        assert f["mag_obs_sdss_r"].compression is None
        assert cone_filters(f) == {}
    with h5py.File(packed) as f:
        d = f["mag_obs_sdss_r"]
        assert d.compression == "gzip" and d.shuffle
        np.testing.assert_array_equal(d[:], np.arange(10.0))


def test_kdtree_intermediates_are_removed():
    """sage2kdtree leaves its bysnap / depth-first files beside the KD-tree
    (as big as it); the run script removes them with it."""
    from visage.wizard import controller as c

    trap = next(
        ln for ln in c._LC_RUN_SCRIPT_TEMPLATE.splitlines() if "trap 'rm" in ln
    )
    for part in ("$kdtree_out", "-bysnap.h5", "-depthfirstordered.h5"):
        assert part in trap


def test_kdtree_converts_only_the_cones_snapshots():
    from visage.wizard import controller as c

    run = c._LC_RUN_SCRIPT_TEMPLATE
    stage1 = run[run.index("Stage 1/2: sage2kdtree") :]
    assert 'lc_zmax="--zmax $ZMAX"' in stage1
    assert "$lc_zmax" in stage1.split("Stage 2/2")[0]


def test_reader_shows_sage26s_own_magnitudes(tmp_path):
    """SAGE26's Mag_* (MentariSEDOn), carried in by LightSAGE, are the
    cone's rest-frame magnitudes until ViSAGE's photometry writes a band."""
    from visage.io.lightcone_reader import load_lightcone_snapshot

    p = tmp_path / "lightcone.h5"
    _make_lightcone(p, n=60)
    with h5py.File(p, "a") as f:
        f["Mag_Sdss_r"] = np.full(60, -20.0, np.float32)
        f["Mag_Sdss_g"] = np.full(60, -19.0, np.float32)
        f["mag_rest_sdss_g"] = np.full(60, -18.0, np.float32)  # ViSAGE's
    lc = load_lightcone_snapshot(p, min_stellar_mass=0.0, min_halo_mass=0.0)
    mags = lc.galaxies.sed_mags
    assert np.all(mags["mag_rest_sdss_r"] == -20.0)
    assert np.all(mags["mag_rest_sdss_g"] == -18.0)


def test_named_cones_found_beside_the_current_one(tmp_path, monkeypatch):
    # Named cones are written to <folder>/<name>/<name>.h5; after a mode
    # switch the run script isn't loaded yet, so it's read from disk, and
    # every cone beside the current one is offered.
    import h5py as _h5
    import numpy as _np

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.chdir(tmp_path)
    cones = tmp_path / "elsewhere"
    for name in ("a", "b"):
        (cones / name).mkdir(parents=True)
        with _h5.File(cones / name / f"{name}.h5", "w") as f:
            f["ra"] = _np.zeros(3)
    (tmp_path / ".visage").mkdir()
    (tmp_path / ".visage" / "run_lightcone.sh").write_text(
        f'OUTDIR="{cones / "a"}"\nOUTFILE="a.h5"\n'
    )
    c = _ctrl()
    assert not c._st.wiz_lc_script_text
    found = c._discover_lightcones()
    assert (cones / "a" / "a.h5").resolve() in found
    assert (cones / "b" / "b.h5").resolve() in found


def test_lightcone_script_runs_this_visage():
    from visage.wizard.controller import _this_visage_env

    root = Path(_this_visage_env()["PYTHONPATH"].split(os.pathsep)[0])
    assert (root / "visage" / "wizard" / "controller.py").is_file()


def _run_script_with_stubs(tmp_path, plan: str):
    """The real run script, run by bash with LightSAGE and Python stubbed:
    each stub logs its arguments (one call a line)."""
    import stat
    import subprocess

    from visage.wizard import controller as c

    lc = tmp_path / "LightSAGE"
    (lc / "scripts").mkdir(parents=True)
    (lc / "src" / "apps").mkdir(parents=True)
    (lc / "src" / "apps" / "sage2kdtree.cc").write_text(
        '"zmax" "snaps" "exclude"'
    )
    log = tmp_path / "calls.log"
    out = tmp_path / "out"

    def stub(path, body):
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    # sage2kdtree writes its -o file and an intermediate beside it.
    stub(
        lc / "scripts" / "sage2kdtree.sh",
        f'echo "kd $*" >> {log}\n'
        'while [ $# -gt 0 ]; do [ "$1" = -o ] && o="$2"; shift; done\n'
        'touch "$o" "${o%.h5}-bysnap.h5"\nsleep 0.3\n',
    )
    stub(lc / "scripts" / "lightcone.sh", f'echo "cone $*" >> {log}\n')
    py = tmp_path / "python"
    stub(
        py,
        f'echo "py $*" >> {log}\n'
        f'if [ "$5" = --plan ]; then printf "{plan}"; fi\n',
    )
    script = c._LC_RUN_SCRIPT_TEMPLATE.format(
        lightcone_dir=lc,
        sage_output_dir=tmp_path / "run",
        param_file=tmp_path / "run.par",
        alist_file=tmp_path / "a_list",
        outdir=out,
        python_exe=py,
    ).replace("SED_ENABLED=1", "SED_ENABLED=0")
    r = subprocess.run(
        ["bash", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    return log.read_text().splitlines(), out


def test_kdtree_parts_run_side_by_side_then_join(tmp_path):
    calls, out = _run_script_with_stubs(tmp_path, "45-46\\n47-48\\n49-49\\n")
    kd = [c for c in calls if c.startswith("kd ")]
    assert len(kd) == 3
    for k, snaps in enumerate(("45-46", "47-48", "49-49")):
        line = (
            kd[k]
            if f"--snaps {snaps}" in kd[k]
            else next(c for c in kd if f"--snaps {snaps}" in c)
        )
        assert "--exclude" not in line  # every field, as before
        assert line.endswith(f"lightcone-kdtree.part{k}.h5")
    join = next(c for c in calls if "kdtree_join" in c and "--plan" not in c)
    assert join.split()[-3:] == [
        str(out / f"lightcone-kdtree.part{k}.h5") for k in range(3)
    ]
    assert any(c.startswith("cone ") for c in calls)
    # The parts and their intermediates go when the script ends.
    assert not list(out.glob("*part*"))


def test_one_part_runs_as_before(tmp_path):
    calls, out = _run_script_with_stubs(tmp_path, "45-49\\n")
    kd = [c for c in calls if c.startswith("kd ")]
    assert len(kd) == 1 and "--snaps" not in kd[0]
    assert kd[0].endswith("lightcone-kdtree.h5")
    assert not any("kdtree_join" in c and "--plan" not in c for c in calls)


def test_kdtree_parts_fit_cores_snapshots_and_memory(monkeypatch):
    from visage.hpc import tasks
    from visage.io.kdtree_join import plan_parts

    gb = 1024**3
    sizes = {45: gb // 4, 46: gb // 4, 47: gb // 4, 48: gb // 4, 49: gb // 4}
    monkeypatch.setattr(tasks, "cone_snapshot_bytes", lambda *a, **k: sizes)
    # 0.25 GB snapshots: 0.76 GB a process, so 4 GB holds 5; 4 cores, and
    # 3 parts finish as soon as 4 would (the biggest holds two snapshots).
    assert plan_parts("o", "a", 0.1, workers=4, cap_gb=4) == [
        "45-46",
        "47-48",
        "49-49",
    ]
    assert len(plan_parts("o", "a", 0.1, workers=8, cap_gb=8)) == 5
    # Big snapshots (3 GB each: 3.65 GB a process): one fits, one process.
    sizes.update(dict.fromkeys(sizes, 3 * gb))
    assert plan_parts("o", "a", 0.1, workers=4, cap_gb=4) == ["45-49"]
    assert plan_parts("o", "a", 0.1, workers=4, cap_gb=8) == ["45-47", "48-49"]
    sizes.clear()
    assert plan_parts("o", "a", 0.1, workers=4, cap_gb=4) == []
