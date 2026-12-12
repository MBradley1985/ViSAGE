"""Groups, clusters and drawn regions in HD; the group card."""

from __future__ import annotations

import gc

import numpy as np
import pytest

pytest.importorskip("pyvista")

import test_hd_galaxy  # noqa: E402
from test_hd_galaxy import _disk  # noqa: E402

# (The HD panel fixture, shared.)
hd_panel_fixture = test_hd_galaxy.hd_panel


def _snap(n=6, h=0.7):
    from visage.io.galaxy_reader import GalaxySnapshot

    g = GalaxySnapshot.empty(0)
    z = np.zeros(n, np.float32)
    for k, v in vars(g).items():
        if isinstance(v, np.ndarray) and v.ndim == 1:
            setattr(g, k, np.zeros(n, v.dtype))
    g.positions = np.zeros((n, 3), np.float32)
    g.sage_indices = np.arange(n)
    g.stellar_mass = np.array([1e11, 5e10, 2e9, 5e8, 3e8, 2e8], np.float32)
    g.gal_type = np.array([0, 1, 1, 1, 1, 1], np.int32)
    g.mvir = z + 1e4 * h  # 1e14 Msun
    g.rvir = z + 1.0
    g.ssfr = np.array([1e-12, 1e-12, 1e-10, 1e-10, 1e-12, 1e-10], np.float32)
    g.extra = {
        "Velx": np.array([0, 300, -300, 100, -100, 0], np.float32),
        "Vely": z,
        "Velz": z,
    }
    return g


def test_groups_are_named_as_van_kempen_et_al_name_them():
    from visage.utils.group_info import _classify

    assert _classify(2e14, 1) == "Cluster"
    # Below a cluster, by members of at least 1e9 Msun, whatever the
    # resolution cut lets in below that.
    assert _classify(5e13, 3) == "Group"
    assert _classify(5e12, 4) == "Group"
    assert _classify(5e12, 2, close=True) == "Close pair"
    assert _classify(5e12, 2) == "Field"
    assert _classify(5e13, 1) == "Field"


def test_group_summary_describes_the_group():
    from visage.utils.group_info import group_summary

    g = _snap()
    rows = dict(group_summary(g, np.arange(6), 0.7))
    assert rows["Type"] == "Cluster"
    assert rows["Members"].startswith("6 (3 with")
    assert rows["Quenched"].startswith("50%")
    assert "Velocity dispersion (σ, 1D)" in rows
    assert rows["M* gap (1st/2nd)"] == "0.30 dex"


def test_glow_members_become_extras_when_visited(
    hd_panel_fixture, monkeypatch
):
    """Past N_HD a member is a glow; Go on it builds it on its own and
    adds it to the scene, and the card tags each member."""
    import visage.hd.group as grp_mod

    monkeypatch.setattr(grp_mod, "N_HD", 1)
    server, scene = hd_panel_fixture
    state, ctrl = server.state, server.controller
    _, galaxies = scene.active_model.loader.get(scene.current_snap)
    galaxies.central_id[:] = np.arange(1, galaxies.count + 1)
    # (Four: singles, pairs and triplets are always all HD.)
    galaxies.central_id[[0, 3, 5, 7]] = 99
    state.nav_gal_idx = 0
    state.sel_kind = "halo"
    ctrl.toggle_hd()
    state.flush()
    layer = [
        o for o in gc.get_objects() if isinstance(o, grp_mod.HDGroupLayer)
    ]
    grp = next(g for g in layer if g.active)
    # The selected galaxy and the most massive are models.
    n0 = len(grp.members)
    tags = dict(state.hd_member_tags)
    assert "glow" in tags.values()
    glow = next(k for k, t in tags.items() if t == "glow")
    state.nav_gal_idx = int(glow)
    state.flush()
    ctrl.go_to_galaxy_enter()
    assert len(grp.members) == n0 + 1
    assert state.hd_member_tags[int(glow)] == "HD extra"
    assert state.hd_active
    ctrl.toggle_hd()


def test_galaxies_are_named_by_their_galaxy_index():
    """Only SAGE's GalaxyIndex names a galaxy; a typed or Console number
    is a GalaxyIndex too (rows are internal)."""
    from visage.utils.group_info import galaxy_label, row_for_galaxy_index

    g = _snap()
    g.galaxy_id = np.array([501, 502, 503, 504, 505, 506], np.int64)
    assert galaxy_label(g, 2) == "503"
    assert row_for_galaxy_index(g, 505) == 4
    assert row_for_galaxy_index(g, 7) is None
    # Without GalaxyIndex the row is all there is, and says so.
    g.galaxy_id = np.zeros(6, np.int64)
    assert galaxy_label(g, 2) == "row 2"
    assert row_for_galaxy_index(g, 3) == 3


def test_a_groups_mass_from_its_velocities():
    from visage.utils.group_info import gapper, group_summary, sigma_mass

    rng = np.random.default_rng(0)
    assert abs(gapper(rng.normal(0, 500, 4000)) - 500) < 20
    # Munari et al. (2013): 1177 km/s is a 1e15 Msun halo at h(z) = 1.
    assert abs(sigma_mass(1177.0, 1.0, 0.0, 0.3) / 1e15 - 1) < 1e-6
    assert sigma_mass(600.0, 0.7, 1.0, 0.3) < sigma_mass(600.0, 0.7, 0.0, 0.3)
    g = _snap()
    assert "Dynamical mass (σ)" not in dict(
        group_summary(g, np.arange(6), 0.7)
    )
    g.extra["Velz"] = g.extra["Velx"]  # seen moving along the line of sight
    rows = dict(group_summary(g, np.arange(6), 0.7))
    assert rows["Dynamical mass (σ)"].endswith("× Mvir")


def test_jellyfish_are_disks_stripped_on_first_infall():
    from visage.hd.group import satellite_context, stripped_fraction

    host = _disk(stellar_mass=3e11, hot_gas=5e13, rvir_kpc=1500.0)
    sat = _disk(
        galaxy_index=7, gtype=1, t_since_infall_gyr=0.5, vel=(1500.0, 0, 0)
    )
    # Fast through the core strips more than slow in the outskirts.
    assert stripped_fraction(sat, host, 200.0, 1500.0) > 0.25
    assert stripped_fraction(sat, host, 1400.0, 200.0) < 0.25

    def ctx(g):
        entries = [
            {"gal": host, "center": (0.0, 0.0, 0.0), "quality": "full"},
            {
                "gal": g,
                "center": (0.15, 0.0, 0.0),
                "quality": "full",
                "role": "member",
            },
        ]
        return satellite_context(entries, 0.73).get(1, {})

    assert "ram" in ctx(sat)
    # Its radio jets trail its motion, pushed by the host's hot gas.
    tail, ram = ctx(sat)["wind"]
    assert np.allclose(tail, (-1.0, 0.0, 0.0)) and ram > 0
    old = _disk(
        galaxy_index=8, gtype=1, t_since_infall_gyr=4.0, vel=(1500.0, 0, 0)
    )
    assert "ram" not in ctx(old)  # long since stripped
    ell = _disk(
        galaxy_index=9,
        gtype=1,
        t_since_infall_gyr=0.5,
        vel=(1500.0, 0, 0),
        bulge_mass=4.5e10,
    )
    assert "ram" not in ctx(ell)  # an elliptical
