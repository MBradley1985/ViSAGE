from __future__ import annotations

import numpy as np

# Reuse the exact same flat-LCDM age formula already validated for the
# "mean stellar age" colour-by mode, so SED ages are consistent with it.
from visage.io.galaxy_reader import _age_lcdm

MPC_TO_CM = 3.0856775814913673e24


def age_at_scale_factor(
    a: np.ndarray | float, h: float, om: float, ol: float
) -> np.ndarray:
    """Cosmic age (Gyr) at scale factor a, flat LCDM."""
    return _age_lcdm(a, h, om, ol)


def comoving_mpc(z, hubble_h: float, omega_m: float, omega_l: float):
    """Comoving distance to redshift `z`, in Mpc (Mpc/h with hubble_h=1),
    flat LCDM, by the trapezium rule: numpy only, no astropy needed."""
    grid = np.linspace(0.0, max(float(np.max(z)), 1e-6), 4000)
    e = np.sqrt(omega_m * (1 + grid) ** 3 + omega_l)
    chi = np.concatenate(
        ([0.0], np.cumsum(0.5 * (1 / e[1:] + 1 / e[:-1]) * np.diff(grid)))
    )
    return np.interp(z, grid, chi) * 2997.92458 / hubble_h


def luminosity_distance_mpc(
    z: np.ndarray, h: float, om: float, ol: float
) -> np.ndarray:
    """Luminosity distance (Mpc) at redshift z, using the simulation's own
    cosmology (NOT an assumed/hardcoded one, unlike FSPS's built-in
    redshift-to-magnitude helper)."""
    from astropy.cosmology import FlatLambdaCDM

    cosmo = FlatLambdaCDM(H0=100.0 * h, Om0=om)
    return cosmo.luminosity_distance(np.asarray(z, dtype=np.float64)).value
