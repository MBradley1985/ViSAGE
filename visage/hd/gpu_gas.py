"""Gas overlay for the GPU galaxy: the offline 2D formulas, per pixel.

The offline renderer draws the halo gas as image-plane overlays (hot
intracluster medium, CGM / cold streams, wind, radio jets; see
`raymarch.gas_halo`).  Here each pixel's image-plane position is the point
where its ray passes closest to the galaxy centre, measured in a screen
basis tied to the galaxy's own axes, so the same formulas give the same
look and turn with the galaxy as the camera orbits.  The random fields of
the 2D version become 3D value-noise sampled at that point, so the texture
changes smoothly with viewing angle instead of being painted on the screen.
"""

from __future__ import annotations

import numpy as np

from visage.hd.model import (
    CGM_RGB,
    RADIO_LOUD,
    HOT_GAS_RGB,
    WIND_RGB,
    GalaxyRecipe,
    jet_power_log,
)
from visage.hd.raymarch import HOT_MAX_OPACITY

# ----------------------------------------------------------------------
# numpy mirror of the shader's noise (for normalisation constants)
# ----------------------------------------------------------------------


def _hash3(p):
    p = np.modf(p * 0.3183099 + np.array([0.11, 0.17, 0.13]))[0] % 1.0
    p = p * 17.0
    return (p[..., 0] * p[..., 1] * p[..., 2] * p.sum(axis=-1)) % 1.0


def _vnoise(x):
    """numpy mirror of the shader's vnoise: the baked texture, or (with
    gpu.BAKED_NOISE off) the hashed lattice."""
    from visage.hd import gpu

    if gpu.BAKED_NOISE:
        return gpu.vnoise_baked(x)
    return _vnoise_hashed(x)


def _vnoise_hashed(x):
    i = np.floor(x)
    f = x - i
    f = f * f * (3.0 - 2.0 * f)

    def h(dx, dy, dz):
        return _hash3(i + np.array([dx, dy, dz], float))

    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    x00 = h(0, 0, 0) + (h(1, 0, 0) - h(0, 0, 0)) * fx
    x10 = h(0, 1, 0) + (h(1, 1, 0) - h(0, 1, 0)) * fx
    x01 = h(0, 0, 1) + (h(1, 0, 1) - h(0, 0, 1)) * fx
    x11 = h(0, 1, 1) + (h(1, 1, 1) - h(0, 1, 1)) * fx
    y0 = x00 + (x10 - x00) * fy
    y1 = x01 + (x11 - x01) * fy
    return (y0 + (y1 - y0) * fz) * 2.0 - 1.0


def fbm(p):
    a, s = 0.5, 0.0
    for _ in range(4):
        s = s + a * _vnoise(p)
        p = p * 2.03
        a *= 0.5
    return s


def fbm6(p):
    """Six-octave noise: cloudy clumping down to small scales."""
    a, s = 0.5, 0.0
    for _ in range(6):
        s = s + a * _vnoise(p)
        p = p * 2.03
        a *= 0.55
    return s


def fbm2(p):
    """Two-octave noise: smooth, for soft filament ridges."""
    return 0.5 * _vnoise(p) + 0.25 * _vnoise(p * 2.03)


def noise_std(kind="fbm"):
    """Standard deviation of each noise over 200k random points (slow: the
    values are stored in `_STDS`, which a test checks against this)."""
    pts = np.random.default_rng(0).uniform(-50, 50, (200_000, 3))
    return float(np.std({"fbm": fbm, "fbm2": fbm2, "fbm6": fbm6}[kind](pts)))


# Cool-core brightening of the hot atmosphere from SAGE's Cooling (0: off).
COOL_CORE = 0.0

# Radio jets: their strength just above RADIO_LOUD (floor), full at
# `full` (log10 erg/s), brightness (gain), and colours: patches running
# orange (cool) to pale gold (hot), as radio is drawn in composites such as
# Centaurus A's and Hercules A's (radio gold against blue X-ray gas), the
# hot share growing with jet power across `fire`.  Their shape runs from FR I plumes to FR II lobes
# with hotspots across the FR break, near 10^44 erg/s of jet power
# (Fanaroff & Riley 1974, MNRAS 167, 31P; Rawlings & Saunders 1991,
# Nature 349, 138).
JET = dict(
    floor=0.3,
    full=44.5,
    gain=4.0,
    cool=(0.95, 0.55, 0.25),
    mid=(1.00, 0.62, 0.28),
    red=(1.00, 0.72, 0.36),
    hot=(1.00, 0.88, 0.60),
    fire=(42.0, 44.3),
    fr=(43.5, 44.5),
    # Jet speeds (v/c) for the beaming that makes jets one-sided: FR I
    # jets decelerate from ~0.8 to ~0.2 within a few kpc (Laing & Bridle
    # 2002, MNRAS 336, 328), FR II jets stay at ~0.6 (Wardle & Aaron 1997,
    # MNRAS 286, 425); radio spectral index alpha.
    beta_fr1=(0.8, 0.2),
    beta_fr2=0.6,
    alpha=0.6,
    # Hotspots advance at ~0.1 c, so the approaching lobe looks longer
    # (Longair & Riley 1979, MNRAS 188, 625; Arshakian & Longair 2000,
    # MNRAS 311, 846).
    beta_head=0.1,
)

# Extended HI disk (Gas on), from H1gas: its colour, brightness, size
# (times the HI size-mass relation), thickness (fraction of its scale
# length), warp, and clumpiness.
HI = dict(
    on=True,
    rgb=(0.70, 0.85, 1.00),
    gain=0.6,
    size=1.0,
    h=0.06,
    warp=0.15,
    clump=0.5,
)
# Cold streams: at "random" angles, or aimed at the massive haloes around
# the galaxy: "neighbours" (the three strongest), "weighted" (brighter
# toward the strongest), "filament" (both ways along the strongest
# direction, and toward the next).
WEB_STREAMS = "filament"
# Hot-halo colour by virial temperature: None, or stops of (log10 Mvir,
# rgb), interpolated, then tinted by metallicity.  T_vir ~ Mvir^(2/3)
# (1+z): a halo of given mass is hotter at high z, so it is looked up at
# log Mvir + 1.5 log(1+z).
HOT_TEMP = [
    (12.0, (0.90, 0.40, 0.95)),
    (13.3, (0.60, 0.45, 1.00)),
    (14.8, (0.70, 0.92, 1.00)),
]


def hot_luminosity(gal) -> float:
    """log10 X-ray (bremsstrahlung) luminosity of the hot atmosphere, erg/s:
    1.4e-27 T^0.5 n^2 V, with T = 35.9 Vvir^2 K and SAGE26's HotGas at its
    mean density within Rvir."""
    if gal.hot_gas <= 0 or gal.rvir_kpc <= 0:
        return 0.0
    v = 4.0 / 3.0 * np.pi * (gal.rvir_kpc * 3.086e21) ** 3  # cm^3
    n = gal.hot_gas * 1.989e33 / (0.6 * 1.6726e-24) / v  # cm^-3
    t = 35.9 * max(gal.vvir or gal.vmax, 1.0) ** 2
    return float(np.log10(1.4e-27 * np.sqrt(t) * n * n * v))


def hot_opacity(gal) -> float:
    """Opacity of the hot atmosphere, from its X-ray luminosity: 10^39
    (faint galaxy haloes) to 10^44.5 erg/s (rich clusters), the ~4 dex
    observed from galaxies to clusters (e.g. Anderson et al. 2015);
    capped so it never hides the galaxy."""
    if gal.hot_gas <= 0:
        return 0.0
    f = np.clip((hot_luminosity(gal) - 39.0) / 5.5, 0.0, 1.0)
    return float(HOT_MAX_OPACITY * (0.15 + 0.85 * f))


_STDS = {"fbm": 0.183221, "fbm2": 0.177726, "fbm6": 0.190337}


def _std(kind="fbm"):
    """Standard deviation of each noise, to give it unit variance like the
    2D version's Gaussian random fields."""
    return _STDS[kind]


# ----------------------------------------------------------------------
# GLSL
# ----------------------------------------------------------------------

GLSL_IMPL = """
  if (uGasOn > 0.5) {
    // Image-plane position of this pixel relative to the centre (kpc), in
    // a screen basis tied to the galaxy's x axis.
    vec3 cpk = cp * uUnitKpc;
    float R = length(cpk) + 1e-3;
    vec3 ex = vec3(1.0, 0.0, 0.0) - rd.x * rd;
    if (length(ex) < 1e-3) ex = vec3(0.0, 1.0, 0.0) - rd.y * rd;
    ex = normalize(ex);
    vec3 ey = cross(rd, ex);
    float X = dot(cpk, ex);
    float Y = dot(cpk, ey);
    float th = atan(Y, X);
    float rvir = uRvirKpc;
    vec3 gas = vec3(0.0);

    // Spin axis (galaxy +z) projected on the image plane.
    vec3 ax = vec3(0.0, 0.0, 1.0) - rd.z * rd;
    float proj = length(ax);
    vec3 axd = proj > 1e-3 ? ax / proj : ex;
    float along = dot(cpk, axd);
    float perp = length(cpk - along * axd);

    if (uHotOpacity > 0.0) {
      float sb = pow(1.0 + pow(R / (uHotCore * rvir), 2.0), -0.5) * exp(-pow(R / rvir, 8.0));
      if (uHotLog > 0.5) sb = log(1.0 + sb / 0.02) / log(1.0 + 1.0 / 0.02);
      float wob = exp(0.3 * fbm(cpk / (0.25 * rvir) + vec3(11.0)) / uFbmStd);
      sb *= 1.0 - 0.85 * exp(-pow(R / (1.6 * uRinKpc * wob), 2.0));
      sb /= (uHotLog > 0.5 ? uHotNormLog : uHotNormLin);
      if (uCoolCore > 0.0) {
        // Cool core: the radiative cooling (SAGE's Cooling) brightens the
        // centre of the hot atmosphere, as in cool-core clusters' X-rays.
        sb += uCoolCore * exp(-pow(R / (0.07 * rvir), 2.0))
            * (1.0 - 0.85 * exp(-pow(R / (1.6 * uRinKpc * wob), 2.0)));
      }
      if (uCavAmp > 0.0) {
        // X-ray cavities: bubbles the radio jets inflate at the AGN heating
        // radius, along the jet axis, with slightly brighter rims.
        for (int k = 0; k < 2; k++) {
          float sgn = k == 0 ? 1.0 : -1.0;
          vec3 c = sgn * uCavR * max(proj, 0.3) * axd;
          float d = length(cpk - c) / (0.55 * uCavR);
          sb *= 1.0 - 0.8 * uCavAmp * exp(-pow(d, 4.0));
          sb *= 1.0 + 0.35 * uCavAmp * exp(-pow((d - 1.0) / 0.18, 2.0));
        }
      }
      float tex = exp(0.15 * fbm(cpk / (0.06 * rvir) + vec3(23.0)) / uFbmStd);
      gas += uHotOpacity * sb * tex * uHotRGB;
    }

    if (uStreamAmp > 0.0) {
      float env = pow(1.0 + pow(R / (0.12 * rvir), 2.0), -0.5) * exp(-pow(R / rvir, 8.0));
      float lnr = log(max(R / rvir, 0.04));
      float w = uStreamW * (0.12 + 0.3 * clamp(R / rvir, 0.0, 1.0));
      float st = 0.0;
      for (int k = 0; k < 3; k++) {
        float t0 = k == 0 ? uStreamT0.x : (k == 1 ? uStreamT0.y : uStreamT0.z);
        // Aimed at a neighbouring halo, where there is one: its direction
        // on screen; fading as it points toward or away from the camera.
        vec3 D = k == 0 ? uWeb0 : (k == 1 ? uWeb1 : uWeb2);
        float wk = 1.0;
        if (dot(D, D) > 0.0) {
          vec2 q = vec2(dot(D, ex), dot(D, ey));
          t0 = atan(q.y, q.x);
          wk = (k == 0 ? uWebW.x : (k == 1 ? uWebW.y : uWebW.z))
             * smoothstep(0.05, 0.4, length(q));
        }
        float d = th - t0 - 0.25 * lnr;
        d = atan(sin(d), cos(d));
        st += wk * exp(-pow(d / w, 2.0));
      }
      st *= 1.0 - exp(-pow(R / (0.04 * uStreamW * rvir), 2.0));
      float fil = exp(-pow(fbm2(cpk / (0.5 * rvir) + vec3(37.0)) / uFbm2Std / 0.35, 2.0));
      // Lognormal clumping, with the bright tail soft-capped so one rare
      // clump on a stream near the core can't outshine the whole halo.
      float zc = fbm6(cpk / (0.08 * rvir) + vec3(51.0)) / uFbm6Std;
      if (zc > 0.0) zc = 1.2 * (1.0 - 2.0 / (exp(2.0 * zc / 1.2) + 1.0));
      float clump = exp(0.55 * zc);
      float cgm = env * (0.12 + 0.8 * uStreamFrac * st + 0.35 * fil) * clump;
      cgm *= exp(-pow(R / (0.95 * rvir), 8.0));
      // Thinned over the galaxy, as the hot halo is, so it doesn't hide it.
      cgm *= 1.0 - 0.85 * exp(-pow(R / (1.6 * uRinKpc), 2.0));
      gas += uStreamAmp * (cgm / uStreamNorm) * uCgmRGB;
    }

    if (uJetAmp > 0.0) {
      float pj = max(proj, 0.25);
      float sgn = along >= 0.0 ? 1.0 : -1.0;
      // This side's jet against the line of sight (cos), toward us > 0.
      float cs = -sgn * rd.z;
      // The approaching lobe looks longer: its hotspot is seen later in
      // its advance (light-travel time).
      float len = uJetLen * pj * sqrt((1.0 + uJetBetaHead * cs) / (1.0 - uJetBetaHead * cs));
      float a = abs(along);
      float t = a / len;
      // Swept back along the satellite's tail (its part across the jet,
      // in the image plane), both sides the same way.
      vec3 pd = normalize(cross(rd, axd));
      vec3 tl = uJetTail - dot(uJetTail, rd) * rd;
      float q = abs(dot(cpk, pd) - uJetBend * dot(tl, pd) * len * t * t);
      // The jet: thin and knotty, brightest near the core in FR I,
      // carrying its light to the end in FR II; Doppler boosted toward us
      // and dimmed away (ratio ((1 + b cos) / (1 - b cos))^(2 + alpha)),
      // the total kept.
      float w = 0.5 + 0.04 * a;
      float knots = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(2.4 * a / sqrt(len)), 3.0);
      float fade = mix(exp(-t / 0.35), exp(-t / 1.2), uJetFR);
      float beta = mix(mix(uJetBeta1, uJetBeta1Out, smoothstep(0.0, 0.3, t)), uJetBeta2, uJetFR);
      float dn = pow(1.0 - beta * cs, -(2.0 + uJetAlpha));
      float dc = pow(1.0 + beta * cs, -(2.0 + uJetAlpha));
      float beam = 2.0 * dn / (dn + dc);
      float jet = exp(-pow(q / w, 2.0)) * knots * fade * beam * exp(-pow(t / 0.95, 8.0));
      // The lobe, not beamed: a soft plume in FR I; in FR II a cocoon
      // flowing back from the hotspot at its tip (Scheuer 1974, MNRAS 166,
      // 513), brighter at its edge and ending there.  Off the core: the
      // jet comes first.
      float lc = mix(0.68, 0.7, uJetFR);
      float la = mix(0.42, 0.3, uJetFR) * len * uJetShape.y;
      float lp = mix(0.33, 0.16, uJetFR) * len * uJetShape.x;
      // Each plume's outline its own: warped by slow noise.
      float warp = uJetShape.z * (1.0 - 0.6 * uJetFR);
      vec3 wp = cpk / (0.5 * len) + uJetSeed;
      float aw = a + warp * la * fbm(wp) / uFbmStd;
      float qw = q + warp * lp * fbm(wp + vec3(17.0)) / uFbmStd;
      float e = pow((aw - lc * len) / la, 2.0) + pow(qw / lp, 2.0);
      float tex = exp(0.35 * fbm(cpk / (0.25 * len) + uJetSeed + vec3(71.0)) / uFbmStd);
      float rid = pow(clamp(1.0 - 0.5 * abs(fbm(cpk / (0.1 * len) + uJetSeed + vec3(13.0)) / uFbmStd), 0.0, 1.0), 6.0);
      float lobe = exp(-e) * tex * (0.75 + 0.6 * rid) * (1.0 + 0.5 * uJetFR * e * exp(1.0 - e));
      lobe *= smoothstep(0.15, 0.35, t) * exp(-pow(max(t - 1.0, 0.0) / mix(0.15, 0.05, uJetFR), 2.0));
      // FR II: brightest toward the hotspots, fading back to the core
      // (edge-brightened, Fanaroff & Riley 1974).
      lobe *= mix(1.0, 0.25 + 0.75 * smoothstep(0.35, 0.95, t), uJetFR);
      float hs = uJetFR * exp(-(pow(a - 0.97 * len, 2.0) + q * q) / pow(0.035 * len, 2.0));
      // Orange to pale gold patches, more of them pale gold the
      // stronger the jet.
      float m = clamp(uJetFire + 0.5 * fbm(cpk / (0.2 * len) + uJetSeed + vec3(29.0)) / uFbmStd, 0.0, 1.0);
      vec3 col = mix(uJetCool, uJetMid, smoothstep(0.0, 0.33, m));
      col = mix(col, uJetRed, smoothstep(0.33, 0.67, m));
      col = mix(col, uJetHot, smoothstep(0.67, 1.0, m));
      vec3 white = vec3(0.92, 0.95, 1.0);
      // (Compressed, so the brightest jets don't burn out to flat colour.)
      vec3 jl = 0.4 * uJetAmp * (1.0 * jet * mix(white, col, 0.5)
                                 + 0.5 * lobe * col
                                 + 0.8 * hs * mix(white, col, 0.4));
      gas += vec3(1.0) - exp(-jl);
    }

    if (uWindAmp > 0.0) {
      // Galactic wind: a hollow bipolar cone along the spin axis,
      // integrated through 3D along the ray (so it looks right from every
      // angle), faded to nothing by 3 wind lengths.  A few thin streamers
      // run outward through it (noise stretched radially), with clumps.
      float L = uWindLen;
      float reach = min(3.0 * L, 0.9 * rvir);
      float b = length(cpk);
      // Its brightness per unit density along the ray: a wind too faint to
      // reach 1/255 anywhere (the most its noise can make of it) is
      // skipped, and so is the noise of samples too faint to show.
      float kW = 0.22 * uWindAmp / (1.77 * (0.25 * uDiskRKpc + 0.5 * L * tan(uWindOpen)));
      if (b < reach && kW * 2.0 * reach * 4.3 > 2e-3) {
        float hs = sqrt(reach * reach - b * b);
        const int NW = 18;
        float ds = 2.0 * hs / float(NW);
        float tw = tan(uWindOpen);
        float w0 = 0.25 * uDiskRKpc;
        float acc = 0.0;
        // Per-pixel offset of the samples: grain, not banding.
        float jit = hash3(floor(gl_FragCoord.xyy) + vec3(0.0, 0.0, 17.0));
        for (int k = 0; k < NW; k++) {
          vec3 p = cpk + (-hs + (float(k) + jit) * ds) * rd;
          float z = abs(p.z);
          float r = length(p) + 1e-3;
          float q = length(p.xy) / (w0 + z * tw);
          float dens = exp(-z / L)
                     * (1.0 - exp(-pow(z / (0.3 * w0 + 0.3), 2.0)))
                     * exp(-pow(r / reach, 6.0))
                     * (exp(-pow((q - 0.7) / 0.35, 2.0)) + 0.25 * exp(-q * q));
          if (dens * ds * kW > 2e-5) {
            float s = fbm2((p / r) * 3.0 + vec3(0.0, 0.0, 0.12 * r / L)
                           + vec3(73.0)) / uFbm2Std;
            float zc = fbm2(p / (0.45 * L) + vec3(51.0)) / uFbm2Std;
            dens *= (0.5 + 0.7 * exp(-pow(s / 0.3, 2.0))) * exp(0.35 * zc);
          }
          acc += dens * ds;
        }
        gas += kW * acc * uWindRGB;
      }
    }
    if (uHiAmp > 0.0) {
      // Extended HI disk: an exponential gas disk past the stars, with a
      // shallow centre (the gas there is molecular), its thickness
      // integrated exactly along the ray; warped beyond 1.5 scale lengths.
      float reach = 4.0 * uHiRs;
      float b = length(cpk);
      if (b < reach) {
        float hs = sqrt(reach * reach - b * b);
        const int NH = 16;
        float ds = 2.0 * hs / float(NH);
        float acc = 0.0;
        for (int k = 0; k < NH; k++) {
          vec3 p0 = cpk + (-hs + float(k) * ds) * rd;
          vec3 p1 = p0 + ds * rd;
          vec3 pm = 0.5 * (p0 + p1);
          float R = length(pm.xy);
          float zw = uHiWarp * uHiRs * pow(max(R / uHiRs - 1.5, 0.0), 2.0)
                   * pm.y / max(R, 1e-3);
          float sig = exp(-R / uHiRs)
                    * (1.0 - 0.9 * exp(-pow(R / uHiRs, 2.0)))
                    * exp(-pow(R / reach, 6.0));
          // (The clumping noise only where the gas can show.)
          float pz = pint(p0.z - zw, p1.z - zw, uHiH, ds);
          if (uHiClump > 0.0 && uHiAmp * sig * pz > 2e-5)
            sig *= exp(uHiClump * fbm2(pm / (0.4 * uHiRs) + vec3(91.0)) / uFbm2Std);
          acc += sig * pz;
        }
        gas += uHiAmp * (1.0 - exp(-0.5 * acc)) * uHiRGB;
      }
    }
    outc = screenB(outc, clamp(gas, 0.0, 1.0));
  } else if (uJetAmp > 0.0) {
    // Gas off: only what shows optically, the inner jet's blue-white
    // synchrotron light (as M87's and 3C 273's); no radio lobes.
    vec3 cpk = cp * uUnitKpc;
    vec3 ax = vec3(0.0, 0.0, 1.0) - rd.z * rd;
    float proj = length(ax);
    if (proj > 1e-3) {
      vec3 axd = ax / proj;
      float along = dot(cpk, axd);
      float sgn = along >= 0.0 ? 1.0 : -1.0;
      float cs = -sgn * rd.z;
      float a = abs(along);
      float len = uJetLen * max(proj, 0.25) * sqrt((1.0 + uJetBetaHead * cs) / (1.0 - uJetBetaHead * cs));
      float t = a / len;
      vec3 pd = normalize(cross(rd, axd));
      vec3 tl = uJetTail - dot(uJetTail, rd) * rd;
      float q = abs(dot(cpk, pd) - uJetBend * dot(tl, pd) * len * t * t);
      float beta = mix(mix(uJetBeta1, uJetBeta1Out, smoothstep(0.0, 0.3, t)), uJetBeta2, uJetFR);
      float dn = pow(1.0 - beta * cs, -(2.0 + uJetAlpha));
      float dc = pow(1.0 + beta * cs, -(2.0 + uJetAlpha));
      float knots = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(2.4 * a / sqrt(len)), 3.0);
      float jet = exp(-pow(q / (0.25 + 0.02 * a), 2.0)) * knots * exp(-t / 0.2) * 2.0 * dn / (dn + dc);
      outc = screenB(outc, clamp(0.25 * uJetAmp * jet * vec3(0.75, 0.85, 1.0), 0.0, 1.0));
    }
  }
"""


class GasSpec:
    """Uniform values for the gas overlay of one galaxy."""

    glsl_impl = GLSL_IMPL

    def __init__(self, gal, rc: GalaxyRecipe):
        self.gal, self.rc = gal, rc
        self.rvir = max(gal.rvir_kpc, 20.0)
        self.half = 1.05 * self.rvir / rc.unit_kpc  # model units
        self.r_in = 1.2 * rc.extent * rc.unit_kpc
        self.hot = hot_opacity(gal)
        # Hot gas follows the dark matter: its core is ~1.5 NFW scale radii
        # (Rvir / c), so concentrated haloes are peakier.
        conc = gal.concentration if gal.concentration > 0 else 8.0
        self.hot_core = float(np.clip(1.5 / conc, 0.08, 0.3))

        # The CGM (SAGE26's CGMgas) glows smooth and filamentary; cold
        # streams run through it only where SAGE26 has inflow (mdot_stream,
        # Msun/yr: 1 to 1000; ~100 into 1e12 Msun haloes at z ~ 2.5, Dekel
        # et al. 2009).
        self.stream_amp = 0.0
        if gal.cgm_gas > 0:
            self.stream_amp = 0.8 * float(
                np.clip((np.log10(gal.cgm_gas) - 8.5) / 3.0, 0.05, 1.0)
            )
        self.stream_frac = 0.0
        if gal.mdot_stream > 0 and (gal.cgm_gas > 0 or gal.hot_gas > 0):
            self.stream_frac = float(
                np.clip(np.log10(gal.mdot_stream) / 3.0, 0.0, 1.0)
            )
            self.stream_amp = max(self.stream_amp, 0.8 * self.stream_frac)
        # Cold streams are narrower and reach deeper at high z (Dekel &
        # Birnboim): thinner and brighter, and right in to the galaxy.
        z = max(gal.redshift, 0.0)
        self.stream_w = float(np.clip(1.0 / (1.0 + 0.35 * z), 0.5, 1.0))
        rng = np.random.default_rng(rc.seed + 7)
        self.t0 = (
            rng.uniform(0, 2 * np.pi)
            + np.arange(3) * 2 * np.pi / 3
            + rng.normal(0, 0.4, 3)
        )

        # Radio jets in radio-loud AGN (model.jet_power_log, from
        # RADIO_LOUD), full at JET["full"].
        self.jet = 0.0
        power = jet_power_log(gal)
        if power >= RADIO_LOUD:
            self.jet = float(
                np.clip(
                    (power - RADIO_LOUD) / (JET["full"] - RADIO_LOUD),
                    JET["floor"],
                    1.0,
                )
            )
        lo, hi = JET["fire"]
        self.jet_fire = float(np.clip((power - lo) / (hi - lo), 0.0, 1.0))
        # FR I (0) to FR II (1), and each galaxy's own plume shape
        # (width, length, how irregular).  Straight until set_jet_wind
        # bends them.
        self.jet_power = power
        lo, hi = JET["fr"]
        self.jet_fr = float(np.clip((power - lo) / (hi - lo), 0.0, 1.0))
        jr = np.random.default_rng(rc.seed + 11)
        self.jet_shape = (
            float(jr.uniform(0.75, 1.35)),
            float(jr.uniform(0.8, 1.25)),
            float(jr.uniform(0.15, 0.45)),
        )
        self.jet_seed = [float(v) for v in jr.uniform(0.0, 100.0, 3)]
        self.jet_tail = (0.0, 0.0, 0.0)
        self.jet_bend = 0.0
        # Jets reach about the radius the AGN heats (r_heat), in proportion
        # to the halo.
        reach = max(gal.r_heat_kpc, 0.08 * self.rvir)
        self.jet_len = float(
            np.clip(0.6 * reach, 12.0, 150.0)
            * (0.6 + 0.4 * min(self.jet, 1.0))
        )
        self.disk_r = rc.extent * rc.unit_kpc * 0.5
        self.wind = 0.0
        if gal.outflow_rate > 0:
            # SAGE26's OutflowRate (Msun/yr, 1 to 1000), where star
            # formation is concentrated enough to drive a wind out: SFR
            # surface density above ~0.1 Msun/yr/kpc^2 (Heckman 2002), over
            # the star-forming half-light radius (1.68 Rd).
            self.wind = float(
                np.clip(np.log10(gal.outflow_rate) / 3.0, 0.1, 1.0)
            )
            re = 1.68 * max(gal.disk_radius_kpc, 0.3)
            sig = (gal.sfr_disk + gal.sfr_bulge) / (np.pi * re**2)
            self.wind *= float(
                1.0 / (1.0 + np.exp(-np.log10(max(sig, 1e-9) / 0.1) / 0.15))
            )
        # Faster in deeper potentials (v ~ 2 Vmax), so further out.
        self.wind_len = (
            float(
                np.clip(
                    4 * gal.outflow_rate**0.35 + 0.08 * max(gal.vmax, 0.0),
                    4,
                    60,
                )
            )
            + self.disk_r * 0.5
        )
        # Winds reach further the more gas has been blown right out of the
        # halo (SAGE's ejected reservoir).
        halo_gas = gal.hot_gas + gal.cgm_gas + gal.ejected
        if gal.ejected > 0 and halo_gas > 0:
            self.wind_len *= 1.0 + 1.5 * float(gal.ejected / halo_gas)

        # Cool core: brighter with SAGE's cooling luminosity (log erg/s,
        # ~10^39.5-10^41 among hot centrals), scaled by COOL_CORE.
        self.cool_core = 0.0
        if COOL_CORE > 0 and gal.regime == 1 and gal.hot_gas > 0:
            self.cool_core = COOL_CORE * float(
                np.clip((gal.cooling_log - 39.5) / 1.5, 0.0, 1.0)
            )

        # Cavities where radio-mode heating reaches (hot haloes).
        self.cav_r = 0.0
        self.cav = 0.0
        if (
            gal.regime == 1
            and gal.hot_gas > 0
            and self.jet > 0
            and 0 < gal.r_heat_kpc < 0.5 * self.rvir
        ):
            self.cav_r = float(max(gal.r_heat_kpc, 10.0))
            self.cav = float(np.clip(0.4 + 0.6 * self.jet, 0.0, 1.0))

        # Gas colours tinted by their metallicity.
        self.hot_rgb = np.asarray(HOT_GAS_RGB, float)
        if HOT_TEMP and gal.mvir > 0:
            lm = np.log10(gal.mvir) + 1.5 * np.log10(1 + max(gal.redshift, 0))
            xs = [x for x, _ in HOT_TEMP]
            cs = np.array([c for _, c in HOT_TEMP], float)
            self.hot_rgb = np.array(
                [np.interp(lm, xs, cs[:, j]) for j in range(3)]
            )
        if gal.hot_gas > 0 and gal.metals_hot > 0:
            zh = np.clip(
                np.log10(gal.metals_hot / gal.hot_gas / 0.02), -1.0, 0.3
            )
            self.hot_rgb = self.hot_rgb * np.array(
                [1 + 0.12 * zh, 1.0, 1 - 0.08 * zh]
            )
        self.cgm_rgb = np.asarray(CGM_RGB, float)
        if gal.cgm_gas > 0 and gal.metals_cgm > 0:
            zc = np.clip(
                np.log10(gal.metals_cgm / gal.cgm_gas / 0.02), -1.5, 0.3
            )
            self.cgm_rgb = self.cgm_rgb * np.array(
                [1.0, 1 + 0.1 * zc, 1 - 0.1 * zc]
            )
        # DustySAGE's dust in the hot halo and CGM reddens their light: its
        # mean column over the halo (pi Rvir^2), at the Milky Way's opacity
        # per unit dust (tau_V = 6.1 per Msun/pc^2; Draine 2011).
        from visage.hd.model import DUST_K

        area = np.pi * (self.rvir * 1e3) ** 2  # pc^2
        for dust, attr in (
            (gal.hot_dust, "hot_rgb"),
            (gal.cgm_dust, "cgm_rgb"),
        ):
            if dust > 0:
                tau = 6.1 * dust / area
                setattr(
                    self,
                    attr,
                    getattr(self, attr) * np.exp(-tau * np.asarray(DUST_K)),
                )
        # Heavier mass loading opens the cone wider (log, so the high
        # loadings of dwarfs don't all hit the same angle).
        self.wind_open = float(
            np.deg2rad(
                np.clip(
                    25 + 12 * np.log10(1 + max(gal.mass_loading, 0.0)), 20, 60
                )
            )
        )

        # Extended HI disk: the HI size-mass relation (Wang et al. 2016)
        # gives the diameter where it falls to 1 Msun/pc^2, about three
        # exponential scale lengths out.
        self.hi_amp, self.hi_rs, self.hi_warp, self.hi_clump = (
            0.0,
            1.0,
            0.0,
            0.0,
        )
        if HI["on"] and gal.h1_gas > 1e7:
            d_hi = 10 ** (0.506 * np.log10(gal.h1_gas) - 3.293)
            self.hi_rs = float(HI["size"] * 0.5 * d_hi / 3.0)
            self.hi_amp = float(
                HI["gain"]
                * np.clip((np.log10(gal.h1_gas) - 7.0) / 3.5, 0.05, 1)
            )
            # Satellites warp more the longer they have felt the host's
            # tides; centrals a little.
            tide = 0.3
            if gal.gtype > 0 and gal.t_since_infall_gyr >= 0:
                tide = 0.3 + 0.7 * min(gal.t_since_infall_gyr / 3.0, 1.0)
            self.hi_warp = float(HI["warp"] * tide)
            # Clumpier where more of the cold gas is molecular.
            mol = gal.h2_gas / max(gal.h1_gas + gal.h2_gas, 1.0)
            self.hi_clump = float(HI["clump"] * (0.5 + 1.5 * mol))

        # Directions the cold streams come from (set by set_web).
        self.web = np.zeros((3, 3))
        self.web_w = np.ones(3)

        self.norm_lin, self.norm_log = self._hot_norms()
        self._stream_norm_v = None

    def _hot_norms(self):
        """Peak of the (cavity-thinned) hot profile, linear and log-stretched,
        so its brightest point sits at the chosen opacity (as in 2D)."""
        R = np.linspace(0.0, 1.05 * self.rvir, 4000) + 1e-3
        sb = (1 + (R / (self.hot_core * self.rvir)) ** 2) ** -0.5 * np.exp(
            -((R / self.rvir) ** 8)
        )
        cav = 1 - 0.85 * np.exp(-((R / (1.6 * self.r_in)) ** 2))
        lin = float((sb * cav).max())
        lg = np.log1p(sb / 0.02) / np.log1p(1 / 0.02)
        return max(lin, 1e-9), max(float((lg * cav).max()), 1e-9)

    def stream_norm(self) -> float:
        """Normalisation of the stream image: its 99.9th percentile over the
        whole halo, so zooming in doesn't stretch the CGM over the galaxy to
        full brightness (the 2D overlay normalises to the frame drawn)."""
        if self.stream_amp <= 0:
            return 1.0
        if self._stream_norm_v is None:
            self._stream_norm_v = self._stream_norm(1.05 * self.rvir)
        return self._stream_norm_v

    def _stream_norm(self, half_kpc, n=160):
        """99.9th percentile of the stream image (as `cold_streams`), from
        the numpy mirror of the shader's formula, face-on."""
        rv = self.rvir
        h = min(half_kpc, 1.05 * rv)
        ax = np.linspace(-h, h, n)
        X, Y = np.meshgrid(ax, ax)
        P = np.stack([X, Y, np.zeros_like(X)], axis=-1)
        R = np.hypot(X, Y) + 1e-3
        th = np.arctan2(Y, X)
        env = (1 + (R / (0.12 * rv)) ** 2) ** -0.5 * np.exp(-((R / rv) ** 8))
        lnr = np.log(np.clip(R / rv, 0.04, None))
        w = self.stream_w * (0.12 + 0.3 * np.clip(R / rv, 0, 1))
        st = sum(
            np.exp(-((np.angle(np.exp(1j * (th - t0 - 0.25 * lnr))) / w) ** 2))
            for t0 in self.t0
        )
        st *= 1 - np.exp(-((R / (0.04 * self.stream_w * rv)) ** 2))
        fil = np.exp(
            -((fbm2(P / (0.5 * rv) + 37.0) / _std("fbm2") / 0.35) ** 2)
        )
        zc = fbm6(P / (0.08 * rv) + 51.0) / _std("fbm6")
        zc = np.where(zc > 0, 1.2 * np.tanh(zc / 1.2), zc)
        clump = np.exp(0.55 * zc)
        cgm = (
            env
            * (0.12 + 0.8 * self.stream_frac * st + 0.35 * fil)
            * clump
            * np.exp(-((R / (0.95 * rv)) ** 8))
            * (1 - 0.85 * np.exp(-((R / (1.6 * self.r_in)) ** 2)))
        )
        return max(float(np.percentile(cgm, 99.9)), 1e-9)

    def set_uniforms(self, u, on: bool = True) -> None:
        f = u.SetUniformf
        f("uGasOn", 1.0 if on else 0.0)
        f("uUnitKpc", float(self.rc.unit_kpc))
        f("uRvirKpc", float(self.rvir))
        f("uRinKpc", float(self.r_in))
        f("uFbmStd", float(_std()))
        f("uFbm2Std", float(_std("fbm2")))
        f("uFbm6Std", float(_std("fbm6")))
        f("uHotOpacity", float(self.hot))
        f("uHotLog", 0.0)
        f("uHotNormLin", float(self.norm_lin))
        f("uHotNormLog", float(self.norm_log))
        f("uStreamAmp", float(self.stream_amp))
        f("uStreamFrac", float(self.stream_frac))
        f("uStreamNorm", float(self.stream_norm()))
        u.SetUniform3f("uStreamT0", [float(v) for v in self.t0])
        f("uJetAmp", float(JET["gain"] * self.jet))
        f("uJetLen", float(self.jet_len))
        f("uHotCore", float(self.hot_core))
        f("uStreamW", float(self.stream_w))
        f("uWindAmp", float(self.wind))
        f("uWindLen", float(self.wind_len))
        f("uWindOpen", float(self.wind_open))
        f("uDiskRKpc", float(self.disk_r))
        u.SetUniform3f("uHotRGB", [float(v) for v in self.hot_rgb])
        u.SetUniform3f("uCgmRGB", [float(v) for v in self.cgm_rgb])
        f("uCavR", float(self.cav_r))
        f("uCoolCore", float(self.cool_core))
        f("uCavAmp", float(self.cav))
        u.SetUniform3f("uJetCool", [float(v) for v in JET["cool"]])
        u.SetUniform3f("uJetMid", [float(v) for v in JET["mid"]])
        u.SetUniform3f("uJetRed", [float(v) for v in JET["red"]])
        u.SetUniform3f("uJetHot", [float(v) for v in JET["hot"]])
        u.SetUniform3f("uJetShape", list(self.jet_shape))
        u.SetUniform3f("uJetSeed", self.jet_seed)
        f("uJetFire", float(self.jet_fire))
        f("uJetFR", float(self.jet_fr))
        f("uJetBend", float(self.jet_bend))
        u.SetUniform3f("uJetTail", [float(v) for v in self.jet_tail])
        f("uJetBeta1", float(JET["beta_fr1"][0]))
        f("uJetBeta1Out", float(JET["beta_fr1"][1]))
        f("uJetBeta2", float(JET["beta_fr2"]))
        f("uJetAlpha", float(JET["alpha"]))
        f("uJetBetaHead", float(JET["beta_head"]))
        u.SetUniform3f("uWindRGB", [float(v) for v in WIND_RGB])
        f("uHiAmp", float(self.hi_amp))
        f("uHiRs", float(self.hi_rs))
        f("uHiH", float(HI["h"] * self.hi_rs))
        f("uHiWarp", float(self.hi_warp))
        f("uHiClump", float(self.hi_clump))
        u.SetUniform3f("uHiRGB", [float(v) for v in HI["rgb"]])
        self._web_uniforms(u)

    def set_jet_wind(self, tail, ram: float) -> None:
        """Bend a satellite's jets back along `tail` (galaxy frame), by the
        ram pressure `ram` (rho v^2, Msun/kpc^3 (km/s)^2) of its host's hot
        gas: they curve with radius R = Pi / (rho v^2 2 r_j) for momentum
        flux Pi = P_jet / c and jet radius r_j (Begelman, Rees & Blandford
        1979, Nature 279, 770; Jones & Owen 1979, ApJ 234, 818), so the
        tail stands L / 2R aside at length L, into the narrow-angle tails
        of cluster satellites (Owen & Rudnick 1976, ApJ 205, L1)."""
        kpc, c = 3.086e21, 2.998e10
        p_cgs = 6.77e-22 * ram  # dyn/cm^2
        momentum = 10.0**self.jet_power / c
        r_j = 0.5 * kpc
        radius = momentum / max(p_cgs * 2.0 * r_j, 1e-300)
        self.jet_bend = float(
            np.clip(self.jet_len * kpc / (2.0 * radius), 0.0, 1.0)
        )
        t = np.asarray(tail, float)
        self.jet_tail = tuple(t / max(np.linalg.norm(t), 1e-12))

    def set_web(self, basis, u) -> None:
        """Aim the cold streams at the haloes around the galaxy (its
        `web`, in the simulation frame; `basis` columns: galaxy frame ->
        simulation frame)."""
        web = getattr(self.gal, "web", ())
        self.web = np.zeros((3, 3))
        self.web_w = np.ones(3)
        if WEB_STREAMS != "random" and web:
            dirs = [np.asarray(basis).T @ np.array(o[:3]) for o in web]
            ws = [o[3] for o in web]
            if WEB_STREAMS == "filament":
                dirs = [dirs[0], -dirs[0]] + dirs[1:2]
                ws = [ws[0], ws[0]] + ws[1:2]
            for k, (d, w) in enumerate(zip(dirs[:3], ws[:3], strict=False)):
                self.web[k] = d
                if WEB_STREAMS != "neighbours":
                    self.web_w[k] = max(0.35, float(w) ** 0.5)
        self._web_uniforms(u)

    def _web_uniforms(self, u) -> None:
        for k in range(3):
            u.SetUniform3f(f"uWeb{k}", [float(v) for v in self.web[k]])
        u.SetUniform3f("uWebW", [float(v) for v in self.web_w])
