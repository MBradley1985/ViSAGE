"""HD's dust is SAGE26's (its Mentari SED's TauV_ISM), box and lightcone:
a disc in annuli has its dust map scaled to it; SAGE26's SED without dust
means none; without SAGE26's SED, HD's own estimate (visage.hd.own_dust)."""

from __future__ import annotations

import types

import numpy as np

EDGES = np.geomspace(0.05, 40.0, 31)  # kpc
R = 0.5 * (EDGES[1:] + EDGES[:-1])


def _prof(dust=True, scale=3.0):
    p = {
        "edges": [EDGES],
        "r": [R],
        "stars": [500.0 * np.exp(-R / scale)],  # Msun / pc^2
        "gas": [20.0 * np.exp(-R / (1.5 * scale))],
    }
    if dust:
        p["dust"] = [0.2 * np.exp(-R / (1.5 * scale))]
    return p


def _gal(**kw):
    base = dict(
        cold_gas=1e10,
        metals_cold_gas=1.5e8,
        h2_gas=3e9,
        sfr_disk=2.0,
        sfr_bulge=0.0,
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def _disc_galaxy(tau_disc):
    from visage.hd.layer import _warm_galaxy

    p = _prof()
    radial = (
        tuple(R),
        tuple(p["stars"][0]),
        tuple(10.0 * np.exp(-R / 4.5)),
        tuple(10.0 * np.exp(-R / 3.0)),
        tuple(0.01 * np.exp(-R / 3.0)),
        tuple(p["dust"][0]),
        (),
    )
    return _warm_galaxy(
        stellar_mass=4e10,
        bulge_mass=4e9,
        merger_bulge_mass=4e9,
        instability_bulge_mass=0.0,
        disk_radius_kpc=3.0,
        bulge_radius_kpc=1.0,
        vmax=220.0,
        radial=radial,
        tau_disc=tau_disc,
        tau_v_ism=tau_disc,
    )


def _map_screen(rc, maps):
    n = maps.old.shape[0]
    ax = np.linspace(-maps.half, maps.half, n)
    x, y = np.meshgrid(ax, ax)
    r = np.hypot(x, y) + 1e-3
    w = (1 - rc.dust_wb) * maps.old / maps.old.sum()
    b = np.exp(-r / rc.dust_rb)
    w = w + rc.dust_wb * b / b.sum()
    lanes = maps.lanes if maps.lanes is not None else 0.0
    return float(-np.log(np.sum(w * np.exp(-(maps.dust + lanes)))))


def test_hd_dust_map_is_scaled_to_the_annuli_screen():
    from visage.hd.model import TAU_MAX, build_disk_maps, recipe_from_sage

    for target in (0.05, 0.4):
        rc = recipe_from_sage(_disc_galaxy(target))
        assert rc.tau_star == target
        maps = build_disk_maps(rc, n=256)
        assert np.isclose(_map_screen(rc, maps), target, rtol=1e-3)
    # Deeper than the map can hold under TAU_MAX: short of it, not piled up.
    rc = recipe_from_sage(_disc_galaxy(1.5))
    maps = build_disk_maps(rc, n=256)
    d = maps.dust[maps.dust > 0]
    assert np.percentile(d, 99) <= TAU_MAX * 1.001
    assert 1.0 < _map_screen(rc, maps) <= 1.5


def test_no_dust_draws_none_and_no_annuli_falls_back():
    from visage.hd.model import build_disk_maps, recipe_from_sage

    rc = recipe_from_sage(_disc_galaxy(0.0))
    assert build_disk_maps(rc, n=128).dust.max() == 0.0
    # Without annuli the screen is ignored: tau0 sets the map as before.
    import dataclasses

    g = dataclasses.replace(_disc_galaxy(0.7), radial=())
    rc = recipe_from_sage(g)
    assert rc.tau_star < 0


def test_dust_is_sage26s_or_none():
    from visage.hd.adapter import _sed_tau

    class Cone:
        snap_nums = np.array([5])
        extra = {"TauV_ISM": np.array([0.42]), "ColdDust": np.array([1e-3])}

    assert _sed_tau(Cone(), 0, 0.7) == np.float32(0.42)
    # No SAGE26 SED: HD's own, from DustySAGE's mass.
    cone = Cone()
    cone.extra = {"ColdDust": np.array([1e-3])}
    cone.disk_radius = np.array([0.004])
    assert _sed_tau(cone, 0, 0.7) > 0

    class Box:
        extra = {"ColdDust": np.array([1e-3, 1e-3])}
        sage_sed = {"TauV_ISM": np.array([0.1, 0.3], np.float32)}

    assert _sed_tau(Box(), 1, 0.7) == np.float32(0.3)


def test_sage26s_light_without_dust_draws_none_else_hds_own():
    import dataclasses

    from visage.hd.model import build_disk_maps, recipe_from_sage

    g = dataclasses.replace(_disc_galaxy(0.4), tau_v_ism=-1.0, tau_disc=-1.0)
    # SAGE26's SED, run without dust: none drawn.
    lit = recipe_from_sage(dataclasses.replace(g, sage_light=True))
    assert lit.tau0 == 0 and lit.lane == 0
    assert build_disk_maps(lit, n=128).dust.max() == 0.0
    # No SAGE26 SED: HD's own dust (from its gas), its usual look.
    own = recipe_from_sage(g)
    assert own.tau0 > 0
    assert build_disk_maps(own, n=128).dust.max() > 0.0


def test_hds_own_disc_screen_without_sage26s_sed():
    from visage.hd.adapter import disc_screen

    p = _prof()
    with_dust = disc_screen(p, 1e10, 1.0, _gal())
    from_gas = disc_screen(_prof(dust=False), 1e10, 1.0, _gal())
    assert with_dust > 0 and from_gas > 0 and with_dust != from_gas


def test_young_and_old_colours_are_sage26s():
    import dataclasses

    from visage.hd.model import YOUNG_RGB, recipe_from_sage, sed_rgb

    g = dataclasses.replace(_disc_galaxy(0.4), sage_light=True)
    plain = recipe_from_sage(g)
    blue, red = (0.6, 1.6), (1.5, 0.5)  # (f_I/f_V, f_B/f_V)
    rc = recipe_from_sage(dataclasses.replace(g, sed_young=blue, sed_old=red))
    assert np.allclose(rc.young_rgb, sed_rgb(blue))
    assert np.allclose(rc.old_rgb, sed_rgb(red))
    # HD's contrast between disc and bulge is kept.
    assert np.allclose(
        np.asarray(rc.bulge_rgb) / rc.old_rgb,
        np.asarray(plain.bulge_rgb) / plain.old_rgb,
    )
    assert tuple(plain.young_rgb) == tuple(YOUNG_RGB)
    assert sed_rgb(red)[0] > sed_rgb(red)[2]  # old: redder than blue
