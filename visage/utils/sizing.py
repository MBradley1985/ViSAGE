from __future__ import annotations

import os

import numpy as np

from visage.utils.colormap import HALO_MASS_RANGE, STELLAR_MASS_RANGE

# Point size bounds in screen pixels
HALO_SIZE_BINS = [25.0, 30.0, 35.0, 40.0, 60.0]
GALAXY_SIZE_SCALE = 0.17


def halo_point_sizes(
    masses: np.ndarray,
    size_min: float = HALO_SIZE_BINS[0],
    size_max: float = HALO_SIZE_BINS[-1],
    mass_range: tuple[float, float] = HALO_MASS_RANGE,
) -> np.ndarray:
    """Scale halo point sizes by Mvir (Msun) using a fixed log10 range.

    Fixed range prevents flickering when the mass distribution changes
    between snapshots.
    """
    if len(masses) == 0:
        return np.array([], dtype=np.float32)
    log_m = np.log10(np.maximum(masses, 1.0))
    vmin, vmax = mass_range
    norm = np.clip((log_m - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
    return (size_min + norm * (size_max - size_min)).astype(np.float32)


def galaxy_point_sizes(
    stellar_mass: np.ndarray,
    size_min: float = HALO_SIZE_BINS[0] * GALAXY_SIZE_SCALE,
    size_max: float = HALO_SIZE_BINS[-1] * GALAXY_SIZE_SCALE,
    mass_range: tuple[float, float] = STELLAR_MASS_RANGE,
) -> np.ndarray:
    """Scale galaxy point sizes by stellar mass (Msun) using a fixed log10 range."""
    if len(stellar_mass) == 0:
        return np.array([], dtype=np.float32)
    log_m = np.log10(np.maximum(stellar_mass, 1.0))
    vmin, vmax = mass_range
    norm = np.clip((log_m - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
    return (size_min + norm * (size_max - size_min)).astype(np.float32)


def galaxy_world_radii(
    stellar_mass: np.ndarray,
    r_min: float = 0.025,  # Mpc/h  (low-mass end)
    r_max: float = 0.35,  # Mpc/h  (high-mass end)
    mass_range: tuple[float, float] = STELLAR_MASS_RANGE,
) -> np.ndarray:
    """Per-galaxy world-space gaussian radius (Mpc/h), scaling with stellar mass."""
    if len(stellar_mass) == 0:
        return np.array([], dtype=np.float32)
    log_m = np.log10(np.maximum(stellar_mass, 1.0))
    vmin, vmax = mass_range
    norm = np.clip((log_m - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
    return (r_min + norm * (r_max - r_min)).astype(np.float32)


def galaxy_world_radii_rvir(
    rvir: np.ndarray,
    mvir_raw: np.ndarray | None = None,
    scale: float = 1.0,
    r_min: float = 0.02,  # Mpc/h visibility floor
) -> np.ndarray:
    """Per-galaxy world-space gaussian radius (Mpc/h): the subhalo Rvir.

    The whole layered galaxy composition (outer CGM/Hot envelope, cold-gas
    envelope, focus-only disk/bulge) is keyed off this radius, so a galaxy's
    rendered extent is its subhalo's virial radius rather than a fixed
    stellar-mass mapping.

    Where Rvir is missing (<= 0), falls back to the analytic virial radius
    of ``mvir_raw`` (raw SAGE units, 10^10 Msun/h; Δ=200 × ρ_crit), then to
    the ``r_min`` visibility floor.
    """
    if len(rvir) == 0:
        return np.array([], dtype=np.float32)
    r = np.asarray(rvir, dtype=np.float64).copy()
    bad = ~(r > 0)
    if mvir_raw is not None and np.any(bad):
        m = np.maximum(  # Msun/h
            np.asarray(mvir_raw, dtype=np.float64)[bad] * 1.0e10, 1.0
        )
        rho_crit = 2.775e11  # h^2 Msun / Mpc^3
        r[bad] = (3.0 * m / (4.0 * np.pi * 200.0 * rho_crit)) ** (1.0 / 3.0)
    return np.maximum(r * scale, r_min).astype(np.float32)


# Neighbours further away than this many of their own splat radii are
# ignored by `glow_crowding` (their share of the pile-up is under 1%).
_CROWD_REACH = 8.0


# The crowding search, bounded in memory however big the box: the box is
# worked through in slabs of about _CROWD_SLAB galaxies (a KD-tree over the
# slab, searched from every galaxy whose glow can reach it), each slab's
# galaxies in chunks of about _CROWD_PAIRS expected pairs (~100 MB of
# working arrays).  Slabs are shared out to worker processes, each sent
# just its own galaxies, as many at once as the cores and the free memory
# allow; a slab's chunks run on threads.  Every pair is
# counted once, as in one search over the whole box, and each galaxy's sum
# is added up in the same order however many workers there are.
_CROWD_SLAB = 500_000
_CROWD_PAIRS = 1_000_000
_CROWD_THREAD_BYTES = 128 * 1024**2
# A chunk is at most this fraction of a band's galaxies (enough chunks to
# share out; fixed, so the result doesn't depend on the core count).
_CROWD_SPLIT = 64


def _crowd_bands(sig_all: np.ndarray):
    """Bands of splat size, and each band's search reach."""
    lo, hi = np.log(sig_all.min()), np.log(sig_all.max())
    edges = np.exp(np.linspace(lo, hi, max(2, int((hi - lo) / 0.4) + 2)))
    edges[-1] = np.inf
    band = (np.searchsorted(edges, sig_all, side="right") - 1).astype(np.int16)
    bands = np.unique(band)
    reach_of = {
        int(b): _CROWD_REACH * float(sig_all[band == b].max()) for b in bands
    }
    return band, bands, reach_of


def _slab_sums(
    pos, sig_in, band, targets, sources, bands, reach_of, density, threads
):
    """One slab: 1 plus every neighbour's share at each of `targets`
    (sorted), added up chunk by chunk in a fixed order."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    from scipy.spatial import cKDTree
    from scipy.special import dawsn

    def sig_of(rows):
        return np.maximum(np.asarray(sig_in[rows], dtype=np.float64), 1e-6)

    out = np.ones(len(targets))
    if len(targets) == 0:
        return out
    tree = cKDTree(np.asarray(pos[targets], dtype=np.float64))
    jobs = []
    sb = band[sources]
    for b in bands:
        src = sources[sb == b]
        if len(src) == 0:
            continue
        reach = reach_of[int(b)]
        per = 1.0 + density * (4.0 / 3.0) * np.pi * reach**3
        size = max(64, int(_CROWD_PAIRS / per))
        # The mean density understates clustered galaxies' pairs: a band
        # holding most of them as one chunk left one thread doing the work.
        size = min(size, max(2048, -(-len(src) // _CROWD_SPLIT)))
        jobs += [
            (src[i0 : i0 + size], reach) for i0 in range(0, len(src), size)
        ]

    def pairs(job):
        src, reach = job
        found = cKDTree(
            np.asarray(pos[src], dtype=np.float64)
        ).sparse_distance_matrix(tree, reach, output_type="ndarray")
        j, li, d = src[found["i"]], found["j"], found["v"]
        sj = sig_of(j)
        keep = (targets[li] != j) & (d < _CROWD_REACH * sj)
        li, d, sj = li[keep], d[keep], sj[keep]
        x = np.maximum(d / (np.sqrt(2.0) * sj), 1e-6)
        return li, dawsn(x) / x

    # In order; at most one finished chunk waiting per thread.
    with ThreadPoolExecutor(max(1, threads)) as ex:
        todo = iter(jobs)
        running = [ex.submit(pairs, job) for job in islice(todo, threads)]
        while running:
            li, w = running.pop(0).result()
            nxt = next(todo, None)
            if nxt is not None:
                running.append(ex.submit(pairs, nxt))
            np.add.at(out, li, w)
            del li, w
    return out


def _slab_bounds(coord, cuts, s_, margin):
    """Slab s_'s own galaxies and those whose glow can reach it (indices,
    ascending), by scanning every galaxy: see _Slabs for many slabs."""
    lo_, hi_ = cuts[s_], cuts[s_ + 1]
    last = s_ == len(cuts) - 2
    inside = (coord >= lo_) & ((coord <= hi_) if last else (coord < hi_))
    near = (coord >= lo_ - margin) & (coord <= hi_ + margin)
    return np.flatnonzero(inside), np.flatnonzero(near)


class _Slabs:
    """_slab_bounds for every slab from one sort of the coordinate, not a
    scan of every galaxy per slab (21 scans of 20 M galaxies were seconds
    on one core): the same indices, in the same order.  Compared in
    float64, as the scan compares them."""

    def __init__(self, coord, cuts, margin) -> None:
        self.order = np.argsort(coord, kind="stable")
        self.sorted = np.asarray(coord[self.order], dtype=np.float64)
        self.cuts, self.margin = cuts, margin

    def __call__(self, s_):
        lo_, hi_ = float(self.cuts[s_]), float(self.cuts[s_ + 1])
        last = s_ == len(self.cuts) - 2
        cs = self.sorted
        a = np.searchsorted(cs, lo_, side="left")
        b = np.searchsorted(cs, hi_, side="right" if last else "left")
        a2 = np.searchsorted(cs, lo_ - self.margin, side="left")
        b2 = np.searchsorted(cs, hi_ + self.margin, side="right")
        return np.sort(self.order[a:b]), np.sort(self.order[a2:b2])


def _slab_task(pos, sig_in, band, targets, bands, reach_of, density, threads):
    """Worker process: one slab's sums from its own galaxies (those whose
    glow can reach it), indexed locally; `targets` are the slab's own,
    as positions in these arrays."""
    return _slab_sums(
        pos,
        sig_in,
        band,
        targets,
        np.arange(len(pos)),
        bands,
        reach_of,
        density,
        threads,
    )


def _crowd_parallel() -> int:
    """How many slabs at once: the cores (all but the view's on a desktop),
    as many as the memory still free under the cap holds."""
    from visage import system
    from visage.utils import budget

    cores = system.cpu_count()
    most = cores if budget.hpc_mode() else max(1, cores - 1)
    used = budget.used_bytes()
    if used:
        free = max(0, budget.cap_bytes() - used)
        most = min(most, max(1, free // _CROWD_THREAD_BYTES))
    return max(1, most)


def glow_crowding(positions: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """How many galaxy glows overlap at each galaxy, on average over
    viewing directions (1 = only its own).

    A splat is a gaussian of width ``sigma``.  Seen from a random direction,
    a neighbour at 3D distance d adds, on average, D(x) / x of its peak
    brightness at this galaxy's position on screen, where x = d / (sigma *
    sqrt(2)) and D is Dawson's integral (the isotropic average of the
    projected gaussian).  Averaging over directions keeps the estimate the
    same however the camera turns, so it is computed once per snapshot.
    """
    pos = np.asarray(positions)
    # Sizes kept as given; widened to float64 (and floored) per chunk, the
    # same values as widening them all up front, in a fraction of the memory.
    sig_in = np.asarray(sigma)
    n = len(pos)
    out = np.ones(n)
    if n < 2:
        return out
    # Neighbours are found per band of splat size, each band searched out
    # to the reach of its largest splat: one search at the reach of the
    # largest splat overall (a cluster's) would test every pair in the box.
    band, bands, reach_of = _crowd_bands(
        np.maximum(np.asarray(sig_in, dtype=np.float64), 1e-6)
    )
    margin = max(reach_of.values())

    # Slabs along the longest side, of about equal galaxy counts.
    axis = int(np.argmax(np.ptp(pos, axis=0)))
    coord = np.ascontiguousarray(pos[:, axis])
    k = max(1, -(-n // _CROWD_SLAB))
    cuts = np.quantile(coord, np.linspace(0.0, 1.0, k + 1)) if k > 1 else None
    span = np.ptp(pos, axis=0).astype(np.float64)
    density = n / max(float(np.prod(np.maximum(span, 1e-6))), 1e-12)
    parallel = _crowd_parallel()

    if cuts is None:
        return _slab_sums(
            pos,
            sig_in,
            band,
            np.arange(n),
            np.arange(n),
            bands,
            reach_of,
            density,
            parallel,
        )

    from visage.io import rank_reads

    slabs = _Slabs(coord, cuts, margin)

    def here():  # in this process, slab by slab
        for s_ in range(k):
            targets, sources = slabs(s_)
            out[targets] = _slab_sums(
                pos,
                sig_in,
                band,
                targets,
                sources,
                bands,
                reach_of,
                density,
                parallel,
            )
        return out

    pool = rank_reads.pool() if parallel > 1 else None
    if pool is None:
        return here()

    # Slabs in worker processes, as SAGE's MPI ranks share a box: each is
    # sent its own galaxies (the slab's and those whose glow reaches it)
    # and works through them on its own.  Local indices keep the order of
    # the global ones, so each sum is added up exactly as here.
    from itertools import islice

    at_once = min(parallel, rank_reads.pool_size())
    threads = max(1, parallel // max(1, min(k, at_once)))

    def submit(s_):
        targets, sources = slabs(s_)
        local = np.searchsorted(sources, targets)
        return targets, pool.submit(
            _slab_task,
            np.ascontiguousarray(pos[sources]),
            np.ascontiguousarray(sig_in[sources]),
            band[sources],
            local,
            bands,
            reach_of,
            density,
            threads,
        )

    todo = iter(range(k))
    running = [submit(s_) for s_ in islice(todo, at_once)]
    while running:
        targets, fut = running.pop(0)
        sums = fut.result()
        nxt = next(todo, None)
        if nxt is not None:
            running.append(submit(nxt))
        out[targets] = sums
    return out


def halo_world_radii(
    masses: np.ndarray,
    r_min: float = 0.15,  # Mpc/h  (low-mass end)
    r_max: float = 1.5,  # Mpc/h  (high-mass end)
    mass_range: tuple[float, float] = HALO_MASS_RANGE,
) -> np.ndarray:
    """Per-halo world-space gaussian radius (Mpc/h), scaling with Mvir."""
    if len(masses) == 0:
        return np.array([], dtype=np.float32)
    log_m = np.log10(np.maximum(masses, 1.0))
    vmin, vmax = mass_range
    norm = np.clip((log_m - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
    return (r_min + norm * (r_max - r_min)).astype(np.float32)


def size_bin_mask(
    sizes: np.ndarray, bin_edges: list[float]
) -> list[np.ndarray]:
    """Return a boolean mask per size bin for split-bin rendering."""
    masks = []
    for i, edge in enumerate(bin_edges):
        lo = bin_edges[i - 1] if i > 0 else 0.0
        if i < len(bin_edges) - 1:
            masks.append((sizes >= lo) & (sizes < edge))
        else:
            masks.append(sizes >= lo)
    return masks
