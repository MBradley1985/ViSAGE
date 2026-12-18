"""Geometry for resolved discs and the HI line: a galaxy's inclination to
the line of sight, and how a disc's light is shared out over its annuli.
(The dust itself is SAGE26's, from its Mentari post-processing.)"""

from __future__ import annotations

import numpy as np


def cos_inclination(spin, los) -> np.ndarray:
    """|cos i| between each galaxy's spin axis and the line of sight (for
    a zero spin, a random orientation taken from the galaxy's position,
    so that it doesn't depend on which rows are being computed)."""
    s = np.asarray(spin, float)
    los = np.asarray(los, float)
    ns = np.linalg.norm(s, axis=1)
    nl = np.linalg.norm(los, axis=1)
    c = np.abs(np.sum(s * los, axis=1)) / np.maximum(ns * nl, 1e-30)
    rnd = np.modf(np.abs(los).sum(axis=1) * 1e3)[0]
    return np.where(ns > 0, c, rnd)


def annulus_shares(disc, bulge, bulge_r_kpc, edges_kpc) -> np.ndarray:
    """(n, 30) share of some light in each annulus: `disc` there, `bulge`
    falling off exponentially from the centre over `bulge_r_kpc`. Anything
    without either is shared evenly."""
    edges = np.asarray(edges_kpc, float)
    area = np.diff(edges**2, axis=1)
    mid = 0.5 * (edges[:, 1:] + edges[:, :-1])
    rb = np.maximum(np.asarray(bulge_r_kpc, float), 0.05)[:, None]
    shape = area * np.exp(-mid / rb)
    shape = shape / np.maximum(shape.sum(axis=1, keepdims=True), 1e-30)
    light = np.asarray(disc, float) + np.asarray(bulge, float)[:, None] * shape
    total = light.sum(axis=1, keepdims=True)
    return np.where(
        total > 0, light / np.maximum(total, 1e-30), 1.0 / light.shape[1]
    )


def light_within(radius_kpc, edges_kpc, shares) -> np.ndarray:
    """Share of each galaxy's light inside `radius_kpc`, from its `shares`
    of the annuli (even over each annulus's area)."""
    edges = np.asarray(edges_kpc, float)
    inner, outer = edges[:, :-1], edges[:, 1:]
    r = np.asarray(radius_kpc, float)[:, None]
    part = np.clip(
        (r**2 - inner**2) / np.maximum(outer**2 - inner**2, 1e-12), 0, 1
    )
    return (shares * part).sum(axis=1) / np.maximum(shares.sum(axis=1), 1e-30)
