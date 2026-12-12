"""Environments as Van Kempen et al. (2024) define them: groups, close
pairs and the field (visage.utils.environment)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from visage.utils.environment import Environment, membership_bin


def _cat(pos, ms, cid, host=None, vel=None, box=100.0, z=0.0, cone=False):
    n = len(ms)
    ex = {}
    if vel is not None:
        vel = np.asarray(vel, float)
        ex = {f"Vel{c}": vel[:, k] for k, c in enumerate("xyz")}
    return SimpleNamespace(
        count=n,
        positions=np.asarray(pos, float),
        stellar_mass=np.asarray(ms, float),
        central_id=np.asarray(cid),
        central_mvir=np.full(n, 1e12) if host is None else np.asarray(host),
        extra=ex,
        box_size=None if cone else box,
        redshift=z,
        omega_m=0.3,
        is_cone=cone,
        redshifts=np.full(n, z) if cone else None,
    )


def test_a_lone_pair_within_50_kpc_and_500_kms_is_a_close_pair():
    g = _cat(
        [[10, 10, 10], [10.03, 10, 10], [50, 50, 50]],
        [1e10, 5e9, 1e10],
        [1, 2, 3],
    )
    env = Environment(g)
    assert env.partner.tolist() == [1, 0, -1]
    assert env.pair.tolist() == [True, True, False]
    assert env.major[0]  # 5e9 / 1e10 >= 1/4
    assert env.field.tolist() == [False, False, True]


def test_minor_pair_below_a_quarter_of_the_primary():
    g = _cat([[10, 10, 10], [10.03, 10, 10]], [1e11, 2e9], [1, 2])
    env = Environment(g)
    assert env.pair.all() and not env.major.any()
    assert env.label(0) == "Close pair (minor)"


def test_separation_is_projected_and_velocity_includes_hubble_flow():
    # 3 h^-1 Mpc apart along z: 300 km/s of Hubble flow at z = 0.
    near = _cat([[10, 10, 10], [10.02, 10, 13]], [1e10, 1e10], [1, 2])
    assert Environment(near).pair.all()
    # 6 h^-1 Mpc along z: 600 km/s, too far ...
    far = _cat([[10, 10, 10], [10.02, 10, 16]], [1e10, 1e10], [1, 2])
    assert not Environment(far).pair.any()
    # ... unless the galaxies' own motions close the gap.
    vel = [[0, 0, 0], [0, 0, -200]]
    moving = _cat([[10, 10, 10], [10.02, 10, 16]], [1e10] * 2, [1, 2], vel=vel)
    assert Environment(moving).pair.all()
    # 60 h^-1 kpc on the sky is too far, whatever the depth.
    wide = _cat([[10, 10, 10], [10.06, 10, 10]], [1e10, 1e10], [1, 2])
    assert not Environment(wide).pair.any()


def test_pairs_wrap_around_the_box():
    g = _cat([[0.01, 5, 5], [99.99, 5, 5]], [1e10, 1e10], [1, 2])
    assert Environment(g).pair.all()


def test_a_third_close_galaxy_spoils_the_pair():
    g = _cat(
        [[10, 10, 10], [10.03, 10, 10], [10.0, 10.03, 10]],
        [1e10] * 3,
        [1, 2, 3],
    )
    assert not Environment(g).pair.any()


def test_faint_galaxies_neither_pair_nor_count_as_members():
    g = _cat(
        [[10, 10, 10], [10.03, 10, 10], [10, 10.03, 10]],
        [1e10, 1e10, 5e8],
        [1, 1, 1],
    )
    env = Environment(g)
    assert env.pair[:2].all()  # the 5e8 galaxy does not spoil it
    assert env.members.tolist() == [2, 2, 2]
    assert not env.group.any()


def test_groups_from_three_members_and_clusters_by_halo_mass():
    pos = np.column_stack([np.arange(5) * 5.0, np.zeros(5), np.zeros(5)])
    g = _cat(pos, [1e10] * 5, [1, 1, 1, 2, 3], host=[1e13] * 3 + [2e14, 1e11])
    env = Environment(g)
    assert env.group.tolist() == [True, True, True, False, False]
    assert env.cluster.tolist() == [False, False, False, True, False]
    assert env.field.tolist() == [False, False, False, False, True]
    assert env.label(0) == "Group (3–5 members)"
    assert env.label(3) == "Cluster"
    assert env.mask(field=False, pair=False, group=False).tolist() == [
        False,
        False,
        False,
        True,
        False,
    ]


def test_a_pair_inside_a_group_is_both():
    pos = [[10, 10, 10], [10.03, 10, 10], [12, 10, 10], [14, 10, 10]]
    g = _cat(pos, [1e10] * 4, [1] * 4, host=[1e13] * 4)
    env = Environment(g)
    assert env.group.all() and env.pair[:2].all()
    assert env.label(0) == "Close pair (major) in a group (3–5 members)"
    assert env.mask(field=False, group=False, cluster=False).sum() == 2


def test_lightcone_pairs_are_projected_on_the_sky():
    # Two galaxies 100 h^-1 Mpc out, 30 h^-1 kpc apart across the line of
    # sight; a third at the same angle but 10 h^-1 Mpc further.
    g = _cat(
        [[100, 0, 0], [100, 0.03, 0], [110, 0.0, 0.0]],
        [1e10] * 3,
        [1, 2, 3],
        cone=True,
    )
    env = Environment(g)
    assert env.partner.tolist() == [1, 0, -1]


def test_membership_bins():
    assert [membership_bin(n) for n in (3, 5, 6, 12, 25, 40, 90)] == [
        "3–5",
        "3–5",
        "6–9",
        "10–19",
        "20–39",
        "40+",
        "40+",
    ]


def test_lightcone_copies_of_one_group_are_counted_apart():
    # The cone repeats the box: the same group (central 7) twice, 60 h^-1
    # Mpc apart, two members each -- neither copy is a group of four.
    pos = [[100, 0, 0], [100, 1, 0], [160, 0, 0], [160, 1, 0], [100, 0, 1]]
    g = _cat(pos, [1e10] * 5, [7, 7, 7, 7, 7], host=[1e13] * 5, cone=True)
    g.galaxy_id = np.array([7, 8, 7, 8, 9])
    env = Environment(g)
    assert env.members.tolist() == [3, 3, 2, 2, 3]
    assert env.group.tolist() == [True, True, False, False, True]
