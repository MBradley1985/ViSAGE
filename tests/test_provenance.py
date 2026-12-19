"""Provenance: read from the files and the sidecar, stage checks that name
what disagrees, and ViSAGE's own unit conversions pinned."""

from __future__ import annotations

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from visage.utils import provenance as pv

H = 0.7


def _run(path, h=H, om=0.3, box=50.0, pm=0.05, sha="abc1234", z=(1.0, 0.0)):
    """A minimal SAGE26 rank file with its header, one snapshot."""
    with h5py.File(path, "w") as f:
        f.create_group("Header/Misc").attrs.update(
            {"git_SHA_reference": sha, "sage_version": "1.00", "num_cores": 1}
        )
        f.create_group("Header/Runtime").attrs.update(
            {"DarkSAGEMode": 1, "RadioModeEfficiency": 0.05}
        )
        f["Header"].create_group("Simulation").attrs.update(
            {
                "hubble_h": h,
                "omega_matter": om,
                "omega_lambda": 1 - om,
                "box_size": box,
                "particle_mass": pm,
            }
        )
        f["Header/snapshot_redshifts"] = np.array(z)
        g = f.create_group("Snap_1")
        g["Posx"] = np.array([1.0, 2.0], np.float32)
        g["Posy"] = np.array([3.0, 4.0], np.float32)
        g["Posz"] = np.array([5.0, 6.0], np.float32)
        g["StellarMass"] = np.array([0.5, 2.0], np.float32)  # 1e10 Msun/h
        g["Mvir"] = np.array([10.0, 100.0], np.float32)
        g["Type"] = np.array([0, 0], np.int32)
        g["SfrDisk"] = np.array([1.0, 3.0], np.float32)  # Msun/yr
        g["SfrBulge"] = np.array([0.5, 0.0], np.float32)
        g["ColdGas"] = np.array([0.1, 0.2], np.float32)
    return path


def _cfg(h=H, om=0.3, box=50.0, pm=0.05):
    return SimpleNamespace(
        hubble_h=h, omega=om, omega_lambda=1 - om, box_size=box, part_mass=pm
    )


def test_reads_the_header_and_summarises(tmp_path):
    prov = pv.read(_run(tmp_path / "model_0.hdf5"))
    assert prov["kind"] == "box"
    text = "\n".join(pv.summary(prov))
    assert "SAGE26 1.00 (commit abc1234)" in text
    assert "h=0.7" in text and "box 50 Mpc/h" in text
    assert "DarkSAGEMode 1" in text


def test_sidecar_records_a_stage(tmp_path):
    run = _run(tmp_path / "model_0.hdf5")
    par = tmp_path / "run.par"
    par.write_text("BoxSize 50\n")
    side = pv.write_stage(
        tmp_path, {"tool": "SAGE26", "tag": "v1.1.2", "par_path": str(par)}
    )
    assert side == tmp_path / pv.SIDECAR
    stage = json.loads(side.read_text())["stages"][0]
    assert stage["tool"] == "SAGE26" and stage["par_text"] == "BoxSize 50\n"
    assert len(stage["par_sha256"]) == 64 and stage["visage"]
    assert any("SAGE26 v1.1.2" in line for line in pv.summary(pv.read(run)))


def test_everything_agreeing_says_nothing(tmp_path):
    prov = pv.read(_run(tmp_path / "model_0.hdf5"))
    a = 1.0 / (1.0 + np.array([1.0, 0.0]))
    assert pv.check(_cfg(), prov, a_list=a) == []


@pytest.mark.parametrize(
    "kw,word",
    [
        ({"h": 0.73}, "h:"),
        ({"box": 62.5}, "box size"),
        ({"pm": 0.08}, "particle mass"),
    ],
)
def test_par_and_output_disagreeing_is_named(tmp_path, kw, word):
    prov = pv.read(_run(tmp_path / "model_0.hdf5", **kw))
    (msg,) = pv.check(_cfg(), prov)
    assert msg.startswith(word.rstrip(":")) and ".par says" in msg


def test_snapshot_redshifts_checked(tmp_path):
    prov = pv.read(_run(tmp_path / "model_0.hdf5", z=(1.0, 0.0)))
    wrong = 1.0 / (1.0 + np.array([1.5, 0.0]))
    assert pv.check(_cfg(), prov, a_list=wrong) == [
        "Snapshot redshifts: SAGE26's output doesn't match the .par's "
        "snapshot list"
    ]


def test_gadget4_trees_cosmology_checked(tmp_path):
    prov = pv.read(_run(tmp_path / "model_0.hdf5"))
    trees = tmp_path / "trees.hdf5"
    with h5py.File(trees, "w") as f:
        f.create_group("Parameters").attrs.update(
            {
                "HubbleParam": 0.6774,
                "Omega0": 0.3,
                "OmegaLambda": 0.7,
                "BoxSize": 50.0,
            }
        )
    (msg,) = pv.check(None, prov, trees=[trees])
    assert "the trees (trees.hdf5) say 0.6774" in msg


def test_a_cone_from_another_run_is_named(tmp_path):
    box = pv.read(_run(tmp_path / "model_0.hdf5", sha="abc1234"))
    cone = {
        "kind": "cone",
        "sage": {
            "Misc": {"git_SHA_reference": "fff9999"},
            "Runtime": {"DarkSAGEMode": 1, "RadioModeEfficiency": 0.08},
            "Simulation": box["sage"]["Simulation"],
        },
    }
    msgs = pv.check(box=box, cone=cone)
    assert any("commit fff9999" in m for m in msgs)
    assert any("RadioModeEfficiency" in m for m in msgs)
    same = {"kind": "cone", "sage": box["sage"]}
    assert pv.check(box=box, cone=same) == []


def test_units_viSAGE_converts_as_SAGE26_documents(tmp_path):
    """SAGE26 writes masses in 10^10 Msun/h, positions in Mpc/h (comoving)
    and SFRs in Msun/yr; ViSAGE shows masses in Msun, keeps positions in
    Mpc/h and SFR in Msun/yr, and sSFR = SFR / M*."""
    from visage.io.galaxy_reader import load_galaxy_snapshot

    path = _run(tmp_path / "model_0.hdf5")
    g = load_galaxy_snapshot(path, 1, min_stellar_mass=0.0, hubble_h=H)
    np.testing.assert_allclose(
        g.stellar_mass, [0.5e10 / H, 2.0e10 / H], rtol=1e-6
    )
    np.testing.assert_allclose(g.cold_gas, [0.1e10 / H, 0.2e10 / H], rtol=1e-6)
    np.testing.assert_allclose(g.positions, [[1, 3, 5], [2, 4, 6]])
    np.testing.assert_allclose(g.sfr, [1.5, 3.0])
    np.testing.assert_allclose(g.ssfr, g.sfr / g.stellar_mass, rtol=1e-6)
    np.testing.assert_allclose(g.mvir, [10.0, 100.0])  # kept raw (1e10 Msun/h)
    np.testing.assert_allclose(g.redshift, 0.0)


def test_units_halo_masses_in_msun(mini_tree_path):
    from visage.io import halo_reader as hr

    snap = hr.load_halo_snapshot(
        tree_dir=mini_tree_path.parent,
        tree_name="trees_063",
        snap_num=63,
        first_file=0,
        last_file=0,
        mass_cut=0.0,
        hubble_h=H,
        n_jobs=1,
    )
    with open(mini_tree_path, "rb") as f:
        nf = int(np.fromfile(f, np.int32, 1)[0])
        nh = int(np.fromfile(f, np.int32, 1)[0])
        np.fromfile(f, np.int32, nf)
        raw = np.fromfile(f, hr.HALO_DTYPE, nh)
    mv = raw["Mvir"][(raw["SnapNum"] == 63) & (raw["Mvir"] > 0)]
    np.testing.assert_allclose(
        np.sort(snap.masses), np.sort(mv * 1.0e10 / H), rtol=1e-6
    )


def test_sage26_version_and_dirty_build_are_shown(tmp_path):
    path = _run(tmp_path / "model_0.hdf5", sha="abc1234def-dirty")
    with h5py.File(path, "a") as f:
        f["Header/Misc"].attrs["sage26_version"] = "1.1.2"
    (line,) = [x for x in pv.summary(pv.read(path)) if x.startswith("SAGE26")]
    assert line.startswith(
        "SAGE26 1.1.2 (commit abc1234def, with uncommitted changes)"
    )


def test_a_cone_from_a_run_with_few_snapshots_is_named(tmp_path):
    """Shells from written snapshots only: the cone says how many of its
    redshift range's snapshots it drew from, and the biggest offset."""
    zs = np.array([2.0, 1.5, 1.0, 0.5, 0.0])  # snapshots 0..4
    for name, snaps in (("all", (1, 2, 3, 4)), ("few", (2, 4))):
        path = tmp_path / f"{name}.h5"
        rng = np.random.default_rng(0)
        z = rng.uniform(0.0, 1.4, 4000)
        with h5py.File(path, "w") as f:
            f.create_group("LightconeOutputHeader")
            f["SageOutputHeader/snapshot_redshifts"] = zs
            near = np.array(snaps)[
                np.argmin(np.abs(zs[list(snaps)][None, :] - z[:, None]), 1)
            ]
            f["SnapNum"] = near
            f["redshift_cosmological"] = z
    full, few = pv.read(tmp_path / "all.h5"), pv.read(tmp_path / "few.h5")
    assert pv.cone_warnings(full) == []
    (msg,) = pv.cone_warnings(few)
    assert "from 2 snapshots" in msg and "Delta z" in msg
    assert few["shells"]["max_dz"] > full["shells"]["max_dz"]
