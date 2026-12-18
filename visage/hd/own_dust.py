"""HD's own estimate of a galaxy's dust, for runs without SAGE26's SED
(MentariSEDOn off): with SAGE26's SED, HD draws SAGE26's own dust
(TauV_ISM, EtaISM) instead.

Dust mass (cold ISM), where a run has no ColdDust, from Dusty-SAGE (Triani
et al. 2020, MNRAS 493, 2490), whose dust model -- production by stars,
growth in molecular clouds, destruction by supernovae -- is solved for its
steady state from each galaxy's SAGE26 properties: the dust-to-metal ratio
mu = M_dust / M_Z (cold gas) from

    0 = Y (d_c - mu) - eta m_swept(Z) N_SN Z mu
          + t_dep Z (f_H2 / tau_acc) mu (1 - 2 mu) / (1 - mu)

(stars condensing d_c = 0.2 of new metals, Popping et al. 2017; supernova
destruction, eta = 0.1 and m_swept(Z) of Asano et al. 2013 with N_SN from
the Chabrier 2003 IMF; growth in molecular clouds, tau_acc = 20 Myr
(0.02 / Z_gas), Asano et al. 2013).

How dusty it looks: a dust surface density Sigma_dust = M_dust / (2 pi r l)
inside the gas half-mass radius r = 1.68 R_d, l = cos i (r - r / 7.3) +
r / 7.3 the projected minor axis, and the V-band depth and slope of the
diffuse ISM from it by the radiative-transfer results of Trayford et al.
(2020, MNRAS 491, 3937), medians as Lagos et al. (2019) digitised them; per
annulus with DarkSAGEMode's DiscDust (an extrapolation of a whole-galaxy
relation).
"""

from __future__ import annotations

import numpy as np

COND_EFFICIENCY = 0.2  # Popping et al. 2017; Dusty-SAGE delta_SN, delta_AGB
ETA_SN = 0.1  # Asano et al. 2013; Dusty-SAGE
TAU_ACC_MYR = 20.0  # Asano et al. 2013; Dusty-SAGE
EDGE_ON_RATIO = 7.3  # disk length / height (Kregel et al. 2002)

LOG_SIGMA_TAU = np.array(
    (
        4.10304,
        4.35135,
        4.58446,
        4.82264,
        5.06081,
        5.28885,
        5.52703,
        5.76520,
        6.00338,
        6.23649,
        6.46959,
        6.70270,
        6.94595,
        7.17905,
        7.41723,
    )
)  # log Msun/kpc^2
TAU_ISM = np.array(
    (
        0.03606,
        0.05048,
        0.06490,
        0.10096,
        0.15144,
        0.21635,
        0.33894,
        0.46875,
        0.66346,
        0.85096,
        1.03125,
        1.18269,
        1.34856,
        1.51442,
        1.58654,
    )
)
LOG_SIGMA_ETA = np.array(
    (
        4.58953,
        4.82264,
        5.05574,
        5.29392,
        5.53209,
        5.76520,
        6.00338,
        6.23649,
        6.46959,
        6.70270,
        6.94088,
        7.17905,
        7.42230,
        7.64527,
    )
)
ETA_ISM = np.array(
    (
        -1.35463,
        -1.34361,
        -1.27753,
        -1.18392,
        -1.04075,
        -0.87555,
        -0.74339,
        -0.61674,
        -0.52313,
        -0.44053,
        -0.39648,
        -0.33590,
        -0.26982,
        -0.30837,
    )
)
DISK_A = 1.68  # gas disk half-mass radius / scale length (De Lucia & Blaizot)


def sn_per_mass_formed(m_lo=8.0, m_hi=40.0) -> float:
    """Core-collapse supernovae per Msun formed, Chabrier (2003) IMF over
    0.1-100 Msun, progenitors m_lo..m_hi (as Dusty-SAGE)."""
    m = np.logspace(-1, 2, 20000)
    lm = np.log10(m)
    # Chabrier 2003 (system IMF, eq. 18 / Table 1): dN/dlog m.
    xi = np.where(
        m < 1.0,
        0.158 * np.exp(-((lm - np.log10(0.079)) ** 2) / (2 * 0.69**2)),
        0.0443 * m**-1.3,
    )
    dn_dm = xi / (m * np.log(10))
    mass = np.trapezoid(m * dn_dm, m)
    sel = (m >= m_lo) & (m <= m_hi)
    return float(np.trapezoid(dn_dm[sel], m[sel]) / mass)


def cold_dust_ratio(
    cold, metals_cold, h2, sfr, recycle=0.43, yield_=0.025
) -> np.ndarray:
    """Dust-to-gas ratio of each galaxy's cold ISM, delta = mu Z (see the
    module docstring). Arrays in Msun and Msun/yr; 0 without cold gas.
    (``recycle`` cancels from the dust-to-metal balance; kept for the
    call signature.)"""
    cold = np.asarray(cold, float)
    z = np.where(
        cold > 0, np.asarray(metals_cold, float) / np.maximum(cold, 1e-30), 0.0
    )
    f_h2 = np.clip(
        np.where(
            cold > 0, np.asarray(h2, float) / np.maximum(cold, 1e-30), 0.0
        ),
        0,
        1,
    )
    sfr = np.asarray(sfr, float)
    t_dep = np.where(sfr > 0, cold / np.maximum(sfr, 1e-30), np.inf)  # yr
    n_sn = sn_per_mass_formed()

    def f(mu):
        zg = np.maximum(z * (1 - mu), 1e-8)  # gas-phase metals
        tau_acc = TAU_ACC_MYR * 1e6 * 0.02 / zg
        grow = np.where(
            mu < 0.5,
            (f_h2 / tau_acc) * mu * (1 - 2 * mu) / np.maximum(1 - mu, 1e-12),
            0.0,
        )
        m_sw = 1535.0 * (zg / 0.02 + 0.039) ** -0.289
        stars = yield_ * (COND_EFFICIENCY - mu) - ETA_SN * m_sw * n_sn * z * mu
        with np.errstate(invalid="ignore", over="ignore"):
            # Not forming stars: only growth acts (toward mu = 1/2).
            return np.where(np.isfinite(t_dep), stars + t_dep * z * grow, grow)

    # Bisection on mu in (0, 1): f(0) > 0 where stars form.
    lo = np.zeros_like(z)
    hi = np.ones_like(z)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    mu = 0.5 * (lo + hi)
    # No star formation and no H2: nothing processes the dust; it keeps
    # the share stars condense.
    quiet = ~np.isfinite(t_dep) & (f_h2 <= 0)
    mu = np.where(quiet, COND_EFFICIENCY, mu)
    return np.where(cold > 0, mu * z, 0.0)


def _gas_radius_kpc(disk_radius_kpc):
    return DISK_A * np.maximum(np.asarray(disk_radius_kpc, float), 0.05)


def sigma_dust(m_dust, disk_radius_kpc, cos_i) -> np.ndarray:
    """Dust surface density (Msun/kpc^2) seen at inclination `cos_i` (1 is
    face-on; see the module docstring)."""
    r = _gas_radius_kpc(disk_radius_kpc)
    edge = r / EDGE_ON_RATIO
    return np.asarray(m_dust, float) / (
        2 * np.pi * r * (np.asarray(cos_i, float) * (r - edge) + edge)
    )


def tau_eta_ism(sig_dust) -> tuple[np.ndarray, np.ndarray]:
    """V-band optical depth and slope of the ISM screen for dust surface
    density `sig_dust` (Msun/kpc^2), proportional to it below the table."""
    lg = np.log10(np.maximum(np.asarray(sig_dust, float), 1e-30))
    tau = np.interp(lg, LOG_SIGMA_TAU, TAU_ISM)
    tau = tau * 10.0 ** np.minimum(lg - LOG_SIGMA_TAU[0], 0.0)
    return tau, np.interp(lg, LOG_SIGMA_ETA, ETA_ISM)


def annulus_tau(disc_dust, edges_kpc, cos_i) -> tuple:
    """(n, 30) V-band depths and slopes of each annulus's screen, for its
    dust (Msun) and (n, 31) edges, seen at `cos_i`."""
    area = np.maximum(
        np.pi * np.diff(np.asarray(edges_kpc) ** 2, axis=1), 1e-12
    )
    edge = 1.0 / EDGE_ON_RATIO
    tilt = np.asarray(cos_i, float)[:, None] * (1 - edge) + edge
    return tau_eta_ism(np.asarray(disc_dust, float) / area / tilt)
