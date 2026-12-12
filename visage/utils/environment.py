"""Each galaxy's environment, as Van Kempen et al. (2024, PASA; arXiv:
2410.15548) classify galaxies in 2dFGRS and GAMA.

- **Group:** a FOF group with at least three members (as their group
  catalogue and Robotham et al. 2011), in membership bins of 3-5, 6-9,
  10-19, 20-39 and 40+.
- **Cluster:** a group whose host halo has Mvir >= 1e14 Msun (Kravtsov &
  Borgani 2012), kept apart from groups as SAGE26 papers use it.
- **Close pair:** two galaxies within 50 h^-1 kpc of each other projected on
  the sky and 500 km/s along the line of sight, with no third galaxy that
  close to either (their Section 2.6, after Robotham et al. 2014).  Pairs
  can sit inside groups, as theirs do.  Major when the secondary has at
  least a quarter of the primary's stellar mass, minor otherwise.
- **Field:** in neither a group nor a close pair.

Members and pair galaxies are those of at least MEMBER_MSTAR, a fixed mass
so a galaxy's class does not change with the viewer's resolution cut.  A
box is seen along its z axis, as a redshift survey would see it; a
lightcone from its observer.
"""

from __future__ import annotations

import numpy as np

MEMBER_MSTAR = 1e9  # Msun
GROUP_MIN = 3
CLUSTER_MVIR = 1e14  # Msun
PAIR_RSEP = 0.05  # h^-1 Mpc, projected, physical
PAIR_VSEP = 500.0  # km/s
MAJOR_RATIO = 0.25
MEMBERSHIP_BINS = ((3, 5), (6, 9), (10, 19), (20, 39), (40, None))
# Lightcones: nearer than this (h^-1 Mpc) a pair is searched as if it were
# this far, so the search cone around the observer stays narrow.
_CONE_MIN_DIST = 5.0

FIELD, PAIR, GROUP, CLUSTER = "field", "pair", "group", "cluster"


def membership_bin(n: int) -> str:
    """'3-5', '6-9', ... '40+' for a group of `n` members."""
    for lo, hi in MEMBERSHIP_BINS:
        if n >= lo and (hi is None or n <= hi):
            return f"{lo}+" if hi is None else f"{lo}–{hi}"
    return str(n)


def _hubble(z: float, omega_m: float) -> float:
    """H(z) in km/s per h^-1 Mpc (flat LCDM)."""
    return 100.0 * np.sqrt(omega_m * (1 + z) ** 3 + 1 - omega_m)


def _omega_m(galaxies) -> float:
    return float(getattr(galaxies, "omega_m", 0.3) or 0.3)


def _los_velocity(galaxies, rows, los) -> np.ndarray:
    """Peculiar velocity along the line of sight (km/s) of `rows`; zeros if
    the catalogue has no velocities."""
    ex = getattr(galaxies, "extra", None) or {}
    vel = [ex.get(f"Vel{c}") for c in "xyz"]
    if any(v is None for v in vel):
        return np.zeros(len(rows))
    v = np.column_stack([np.asarray(c, float)[rows] for c in vel])
    return np.sum(v * los, axis=1)


def _keep_pairs(i, j, rp, dchi, vlos_i, vlos_j, z, omega_m, n):
    """Partner of every galaxy (-1 for none) from candidate pairs (i, j)
    with comoving projected separation `rp` and line-of-sight separation
    `dchi` (h^-1 Mpc) at redshift `z` (one value, or one per pair): close
    if within PAIR_RSEP and PAIR_VSEP, and kept only if neither galaxy has
    another close neighbour."""
    a = 1.0 / (1.0 + z)
    dv = np.abs(vlos_j - vlos_i + _hubble(z, omega_m) * a * dchi)
    close = (rp * a < PAIR_RSEP) & (dv < PAIR_VSEP)
    i, j = i[close], j[close]
    count = np.bincount(np.concatenate([i, j]), minlength=n)
    alone = (count[i] == 1) & (count[j] == 1)
    partner = np.full(n, -1, np.int64)
    partner[i[alone]] = j[alone]
    partner[j[alone]] = i[alone]
    return partner


def _box_pairs(galaxies, rows) -> np.ndarray:
    from scipy.spatial import cKDTree

    n = len(rows)
    pos = np.asarray(galaxies.positions, float)[rows]
    box = getattr(galaxies, "box_size", None)
    z = float(getattr(galaxies, "redshift", 0.0) or 0.0)
    r_max = PAIR_RSEP * (1 + z)  # comoving
    if box:
        xy = np.mod(pos[:, :2], box)
        tree = cKDTree(xy, boxsize=box)
    else:
        tree = cKDTree(pos[:, :2])
    ij = tree.query_pairs(r_max, output_type="ndarray")
    if len(ij) == 0:
        return np.full(n, -1, np.int64)
    i, j = ij[:, 0], ij[:, 1]
    d = pos[j] - pos[i]
    if box:
        d -= box * np.round(d / box)
    rp = np.hypot(d[:, 0], d[:, 1])
    los = np.array([0.0, 0.0, 1.0])
    vlos = _los_velocity(galaxies, rows, los)
    return _keep_pairs(
        i, j, rp, d[:, 2], vlos[i], vlos[j], z, _omega_m(galaxies), n
    )


def _cone_pairs(galaxies, rows) -> np.ndarray:
    from scipy.spatial import cKDTree

    n = len(rows)
    pos = np.asarray(galaxies.positions, float)[rows]
    dist = np.linalg.norm(pos, axis=1)
    ok = dist > 0
    u = np.zeros_like(pos)
    u[ok] = pos[ok] / dist[ok, None]
    zs = getattr(galaxies, "redshifts", None)
    zgal = (
        np.asarray(zs, float)[rows]
        if zs is not None and len(zs) == galaxies.count
        else np.zeros(n)
    )
    # Search each galaxy's neighbours within the angle the pair separation
    # subtends at its own distance; the nearer of a pair finds the other.
    theta = PAIR_RSEP * (1 + zgal) / np.maximum(dist, _CONE_MIN_DIST)
    chord = 2 * np.sin(np.minimum(theta, np.pi) / 2)
    tree = cKDTree(u)
    hits = tree.query_ball_point(u, chord)
    lens = np.fromiter((len(h) for h in hits), int, n)
    i = np.repeat(np.arange(n), lens)
    j = np.concatenate([np.asarray(h, np.int64) for h in hits]) if n else i
    keep = i < j
    i, j = i[keep], j[keep]
    if len(i) == 0:
        return np.full(n, -1, np.int64)
    cosang = np.clip(np.sum(u[i] * u[j], axis=1), -1, 1)
    mean_d = 0.5 * (dist[i] + dist[j])
    rp = np.arccos(cosang) * mean_d
    los = u[i] + u[j]
    los /= np.maximum(np.linalg.norm(los, axis=1), 1e-12)[:, None]
    ex = getattr(galaxies, "extra", None) or {}
    vel = [ex.get(f"Vel{c}") for c in "xyz"]
    if any(v is None for v in vel):
        vi = vj = np.zeros(len(i))
    else:
        v = np.column_stack([np.asarray(c, float)[rows] for c in vel])
        vi = np.sum(v[i] * los, axis=1)
        vj = np.sum(v[j] * los, axis=1)
    z = 0.5 * (zgal[i] + zgal[j])
    return _keep_pairs(
        i, j, rp, dist[j] - dist[i], vi, vj, z, _omega_m(galaxies), n
    )


def close_pair_partners(galaxies) -> np.ndarray:
    """For every galaxy, its close-pair partner's row, or -1."""
    out = np.full(galaxies.count, -1, np.int64)
    if galaxies.count < 2 or getattr(galaxies, "positions", None) is None:
        return out
    ms = np.asarray(galaxies.stellar_mass, float)
    rows = np.flatnonzero(ms >= MEMBER_MSTAR)
    if len(rows) < 2:
        return out
    part = (
        _cone_pairs(galaxies, rows)
        if getattr(galaxies, "is_cone", False)
        else _box_pairs(galaxies, rows)
    )
    has = part >= 0
    out[rows[has]] = rows[part[has]]
    return out


def _cone_group_keys(galaxies, cid: np.ndarray) -> np.ndarray:
    """A lightcone repeats the box, so one CentralGalaxyIndex can name
    several copies of a group: key each galaxy by the row of the nearest
    central carrying its CentralGalaxyIndex (or by its own row, negated,
    when none of the nearby centrals does)."""
    from scipy.spatial import cKDTree

    n = len(cid)
    own = -np.arange(1, n + 1, dtype=np.int64)
    gid = np.asarray(getattr(galaxies, "galaxy_id", np.zeros(n)))
    cen = np.flatnonzero(gid == cid)
    if len(cen) == 0:
        return own
    pos = np.asarray(galaxies.positions, float)
    k = min(16, len(cen))
    _, near = cKDTree(pos[cen]).query(pos, k=k)
    near = cen[np.asarray(near).reshape(n, k)]
    hit = gid[near] == cid[:, None]
    first = np.argmax(hit, axis=1)
    found = hit[np.arange(n), first]
    return np.where(found, near[np.arange(n), first], own)


def member_counts(galaxies) -> np.ndarray:
    """For every galaxy, the members of at least MEMBER_MSTAR in its FOF
    group (1 for a catalogue without CentralGalaxyIndex)."""
    n = np.ones(galaxies.count, np.int64)
    cid = getattr(galaxies, "central_id", None)
    if galaxies.count == 0 or cid is None or not np.any(cid):
        return n
    bright = np.asarray(galaxies.stellar_mass, float) >= MEMBER_MSTAR
    if getattr(galaxies, "is_cone", False):
        cid = _cone_group_keys(galaxies, np.asarray(cid))
    ids, inv = np.unique(cid, return_inverse=True)
    counts = np.bincount(inv.ravel(), weights=bright, minlength=len(ids))
    return counts[inv.ravel()].astype(np.int64)


class Environment:
    """Every galaxy's environment in one catalogue: `members` (bright members
    of its FOF group), `partner` (close-pair partner or -1), and the masks
    `cluster`, `group`, `pair` and `field` (pair overlaps group and
    cluster)."""

    def __init__(self, galaxies):
        self.members = member_counts(galaxies)
        self.partner = close_pair_partners(galaxies)
        host = np.asarray(galaxies.central_mvir, float)
        self.cluster = host >= CLUSTER_MVIR
        self.group = ~self.cluster & (self.members >= GROUP_MIN)
        self.pair = self.partner >= 0
        self.field = ~(self.cluster | self.group | self.pair)
        ms = np.asarray(galaxies.stellar_mass, float)
        p = np.maximum(self.partner, 0)
        lo = np.minimum(ms, ms[p])
        hi = np.maximum(np.maximum(ms, ms[p]), 1.0)
        self.major = self.pair & (lo / hi >= MAJOR_RATIO)

    def mask(self, field=True, pair=True, group=True, cluster=True):
        """Galaxies in any of the ticked environments."""
        m = np.zeros(len(self.members), bool)
        if field:
            m |= self.field
        if pair:
            m |= self.pair
        if group:
            m |= self.group
        if cluster:
            m |= self.cluster
        return m

    def label(self, i: int) -> str:
        """One galaxy's environment, e.g. 'Group (6–9 members)' or 'Close
        pair (major) in a cluster'."""
        i = int(i)
        if self.cluster[i]:
            where = "Cluster"
        elif self.group[i]:
            where = f"Group ({membership_bin(int(self.members[i]))} members)"
        else:
            where = ""
        if self.pair[i]:
            kind = "major" if self.major[i] else "minor"
            pair = f"Close pair ({kind})"
            return (
                f"{pair} in a {where[0].lower()}{where[1:]}" if where else pair
            )
        return where or "Field"


def environment(galaxies) -> Environment:
    """The catalogue's Environment, worked out once and kept with it."""
    env = galaxies.__dict__.get("_environment")
    if env is None or len(env.members) != galaxies.count:
        env = Environment(galaxies)
        galaxies.__dict__["_environment"] = env
    return env
