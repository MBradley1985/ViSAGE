"""GPU ray-marcher for the HD galaxy: the offline renderer's look, every frame.

The galaxy is drawn as the inside faces of a box placed in the galaxy's own
frame (spin axis = +z, model length units).  Each fragment casts the ray
from the camera through that point and integrates, front to back and in
floating point, exactly what `raymarch.render` integrates on the CPU:

* the disk-plane maps (old disk, young disk, dust) as float textures, with
  the analytic sech^2 vertical profiles, bulge (Hernquist) and bar;
* the elliptical body (two triaxial Hernquist components) and its dust lane;
* clusters, HII regions and field stars, baked into thin emissive disk-plane
  textures; merger debris, globulars and other 3D point light baked into a
  3D emissivity volume (stored as a 2D atlas of slices);
* the nucleus and the AGN glow as analytic point-spread functions;
* per-channel dust absorption (reddening), then the asinh tone map;
* the ICL envelope and the halo gas as screen-blended overlays.

Nothing is accumulated in the 8-bit framebuffer: the shader writes the
finished, tone-mapped colour of each pixel once.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter

from visage.hd.model import (
    BULGE_RGB,
    BULGE_SOFT,
    HII_LOOK,
    YOUNG_RGB,
    OLD_CORE,
    OLD_SMOOTH,
    YOUNG_SMOOTH,
    GalaxyRecipe,
    PlaneMaps,
)

# ----------------------------------------------------------------------
# Textures
# ----------------------------------------------------------------------


# The exposure, as deep imaging stretches it: the asinh tone map's softening
# (q) and the diffuse light's white level against the base exposure
# (white), so faint light -- satellites beside a bright central, merger
# debris, streams, intracluster light -- shows at its true brightness
# (chosen from options on a cluster: "Light"; was q 40, white 1).
DEEP = dict(q=100.0, white=0.7)
# Highlights roll off toward white above this display level instead of
# clipping there (a clipped bulge is a flat plateau with a hard rim).
# 0: clip.  (0.6: the user's option E, 2026-11-29.)
SHOULDER = 0.6


def float_texture(
    rgb: np.ndarray, interpolate: bool = True, mipmap: bool = False
):
    """(H, W, 3 or 4) float array -> VTK float texture (row 0 = y minimum)."""
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    h, w, nc = rgb.shape
    img = vtk.vtkImageData()
    img.SetDimensions(w, h, 1)
    arr = numpy_to_vtk(
        np.ascontiguousarray(rgb.reshape(-1, nc), np.float32), deep=True
    )
    arr.SetName("rgb")
    img.GetPointData().SetScalars(arr)
    tex = vtk.vtkTexture()
    tex.SetInputData(img)
    tex.SetColorModeToDirectScalars()
    tex.SetInterpolate(bool(interpolate))
    # Mipmaps: the shader picks the level from the pixel footprint
    # (textureLod), so maps seen from afar are filtered, not aliased.
    tex.SetMipmap(bool(mipmap))
    tex.RepeatOff()
    tex.EdgeClampOn()
    return tex


def bank_texture(s: int, fine: bool):
    """A shared star bank as a texture (tiled, mipmapped), made once and
    given to every galaxy."""
    key = ("tex", s, fine)
    if key not in _BANK:
        t = float_texture(star_bank(s, fine), True, True)
        t.EdgeClampOff()
        t.RepeatOn()
        _BANK[key] = t
    return _BANK[key]


def _splat_plane(pts, half, n, px_proto):
    """Deposit disk-plane point populations into an emissivity-per-area map
    (RGB, n x n over [-half, half]^2), blurred by each population's PSF."""
    cell = 2 * half / n
    # Each point's place and PSF class (a factor of 2 apart: one blur per
    # class); the classes in the order they first appear.
    where, order = [], []
    for p in pts:
        fx = (p.pos[:, 0] + half) / cell - 0.5
        fy = (p.pos[:, 1] + half) / cell - 0.5
        ok = (fx >= 0) & (fx < n - 1) & (fy >= 0) & (fy < n - 1)
        # (HII regions can be splatted at the size the shader draws them
        # exactly, HII_LOOK["sharp"], so near and far ones match.)
        k = (
            _POINT_SIZE.get(p.name, 1.0)
            if p.name in ("hii", "ring_hii") and HII_LOOK.get("sharp")
            else 1.0
        )
        sig = np.maximum(k * p.sigma * px_proto / cell, 0.6)
        cls = 2.0 ** np.round(np.log2(sig))
        where.append((fx, fy, ok, cls))
        for c in np.unique(cls[ok]):
            if float(c) not in order:
                order.append(float(c))
    # One class's layer at a time, blurred and added as soon as it is
    # whole: a 2048^2 map holds one layer, not one per class at once.
    img = np.zeros((n, n, 3), np.float64)
    for s in order:
        layer = np.zeros((3, n * n))
        for p, (fx, fy, ok, cls) in zip(pts, where, strict=True):
            m = ok & (cls == s)
            if not m.any():
                continue
            x0, y0 = fx[m].astype(int), fy[m].astype(int)
            wx, wy = fx[m] - x0, fy[m] - y0
            val = p.lum[m, None] * p.rgb[m] / (cell * cell)
            for dx, dy, w in (
                (0, 0, (1 - wx) * (1 - wy)),
                (1, 0, wx * (1 - wy)),
                (0, 1, (1 - wx) * wy),
                (1, 1, wx * wy),
            ):
                flat = (y0 + dy) * n + (x0 + dx)
                for c in range(3):
                    layer[c] += np.bincount(
                        flat, weights=val[:, c] * w, minlength=n * n
                    )
        img += gaussian_filter(
            layer.reshape(3, n, n).astype(np.float32), (0, s, s), truncate=3.0
        ).transpose(1, 2, 0)
        del layer
    return img.astype(np.float32)


def _splat_volume(pts, half, n, px_proto):
    """3D point light -> emissivity-per-volume grid (n^3 over [-half, half]^3),
    returned as a 2D atlas of z slices plus its tile layout, and the box
    (lo, hi) outside which it is zero."""
    vol = np.zeros((n, n, n, 3), np.float64)
    cell = 2 * half / n
    for p in pts:
        f = (p.pos + half) / cell - 0.5
        ok = np.all((f >= 0) & (f < n - 1), axis=1)
        i = np.floor(f[ok]).astype(int)
        w = f[ok] - i
        val = p.lum[ok, None] * p.rgb[ok] / cell**3
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ww = (
                        (w[:, 0] if dx else 1 - w[:, 0])
                        * (w[:, 1] if dy else 1 - w[:, 1])
                        * (w[:, 2] if dz else 1 - w[:, 2])
                    )
                    for c in range(3):
                        np.add.at(
                            vol[..., c],
                            (i[:, 2] + dz, i[:, 1] + dy, i[:, 0] + dx),
                            val[:, c] * ww,
                        )
    vol = gaussian_filter(vol, (0.8, 0.8, 0.8, 0))
    # (Its lit voxels, and one more each side for the interpolation.)
    lit = np.argwhere(vol.max(axis=3) > 0)[:, ::-1]
    lo = np.maximum(lit.min(axis=0) - 1, 0) * cell - half
    hi = np.minimum(lit.max(axis=0) + 2, n) * cell - half
    nx = int(math.ceil(math.sqrt(n)))
    ny = int(math.ceil(n / nx))
    atlas = np.zeros((ny * n, nx * n, 3), np.float32)
    for k in range(n):
        tx, ty = k % nx, k // nx
        atlas[ty * n : (ty + 1) * n, tx * n : (tx + 1) * n] = vol[k]
    return atlas, nx, ny, (lo, hi)


# Point sources drawn exactly by the shader: each one's own PSF, sized to
# the screen pixel, so clusters, HII regions and field stars stay sharp at
# any zoom.  Intrinsic sizes (fraction of the offline PSF, `Points.sigma`).
_POINT_SIZE = {
    "clusters": 0.2,
    "midclusters": 0.2,
    "ring": 0.2,
    "field": 0.0,  # stars are points: always one pixel across
    "hii": 0.35,
    "ring_hii": 0.35,
}
# Beyond this pixel footprint (model units) the stars are sub-pixel and the
# splatted textures take over (0.005, chosen from options 2026-11-07: whole
# galaxies smooth rather than glittery, stars sharp once zoomed in; was
# 0.02).
FP_MAX = 0.005
GRID_CELL = 0.1
PER_CELL = 8
Z_EXACT = 0.25
_ENT_W = 4096
_IDX_W = 2048


# Point populations drawn as diffuse light in the 3D emissivity volume.
VOLUME_POPS = (
    "shells",
    "tails",
    "stream",
    "tidal",
    "iclstream",
    "halpha",
    "strip",
)
# Brightness of an elliptical's field stars and globulars, drawn as points
# over its light: they are not dimmed by its dust.
SPRINKLE = 0.2
# Diffuse 3D gas, drawn only with Gas: a jellyfish's stripped gas.
GAS_POPS = ("jelly",)
# Point-like gas, drawn only with Gas: the thin strands of a jellyfish's
# plumes.
GAS_SPRINKLE = ("jellystrands",)


def _rows(a: np.ndarray, width: int) -> np.ndarray:
    """(N, C) -> (ceil(N / width), width, C), zero padded."""
    n, c = a.shape
    h = max(1, -(-n // width))
    out = np.zeros((h * width, c), np.float32)
    out[:n] = a
    return out.reshape(h, width, c)


# Levels of detail for the exact stars: level L has cells 2^L times larger
# and is drawn exactly while a pixel is up to 2^L * FP_MAX across, each
# keeping the brightest PER_CELL stars per cell of the level below, so the
# stars on screen stay pinpoints at any distance.
N_LEVELS = 4


def _subset(sel, mask):
    from visage.hd.model import Points

    out, i = [], 0
    for p in sel:
        m = mask[i : i + len(p.lum)]
        i += len(p.lum)
        if m.any():
            out.append(
                Points(p.pos[m], p.lum[m], p.rgb[m], p.sigma[m], p.name)
            )
    return out


def _brightest_per_cell(pos, lum, cand, cell, per_cell):
    """Mask: among `cand`, the `per_cell` brightest in each cell."""
    keep = np.zeros(len(lum), bool)
    idx = np.flatnonzero(cand)
    if len(idx) == 0:
        return keep
    _, home = np.unique(
        np.floor(pos[idx] / cell).astype(np.int64), axis=0, return_inverse=True
    )
    home = home.ravel()
    order = np.lexsort((-lum[idx], home))
    first = np.r_[0, np.flatnonzero(np.diff(home[order])) + 1]
    start = np.repeat(first, np.diff(np.r_[first, len(order)]))
    sel = np.empty(len(idx), bool)
    sel[order] = (np.arange(len(order)) - start) < per_cell
    keep[idx[sel]] = True
    return keep


def split_levels(pts, n_levels: int = N_LEVELS, per_cell: int = PER_CELL):
    """(exact, rest): exact[L] are the stars level L draws exactly (nested:
    each level a subset of the one below); rest[L] are all the others, drawn
    from splats while level L is in use (rest[n_levels] = every star)."""
    sel = [p for p in pts if p.name in _POINT_SIZE and len(p.lum)]
    if not sel:
        return [[] for _ in range(n_levels)], [[] for _ in range(n_levels + 1)]
    pos = np.vstack([p.pos for p in sel])
    lum = np.concatenate([p.lum for p in sel])
    # The few stars far off the plane stay splatted: a thin grid is a short
    # walk for every ray.
    cand = np.abs(pos[:, 2]) < Z_EXACT
    exact, rest = [], []
    for L in range(n_levels):
        cand = _brightest_per_cell(pos, lum, cand, GRID_CELL * 2**L, per_cell)
        exact.append(_subset(sel, cand))
        rest.append(_subset(sel, ~cand))
    rest.append(sel)
    return exact, rest


def split_exact(pts, cell: float = GRID_CELL, per_cell: int = PER_CELL):
    """Level 0 of `split_levels`: (exact stars, the rest)."""
    exact, rest = split_levels(pts, 1, per_cell)
    return exact[0], rest[0]


def point_grid(
    pts, px_proto: float, cell: float = GRID_CELL, fp_max: float = FP_MAX
):
    """Bin point sources into a uniform 3D grid for the shader's walk.

    Each point is listed in every cell its 3-sigma sphere (at the largest
    footprint drawn exactly) touches; the shader counts a point only in the
    cell holding the ray's closest approach to it, so nothing is counted
    twice.  Returns None if there are no points.
    """
    pos, sig, col = [], [], []
    for p in pts:
        k = _POINT_SIZE.get(p.name)
        if k is None or len(p.lum) == 0:
            continue
        pos.append(p.pos)
        sig.append(k * p.sigma * px_proto)
        # Light, plus the offline PSF width (sets each one's brightness).
        col.append(
            np.column_stack([p.lum[:, None] * p.rgb, p.sigma * px_proto])
        )
    if not pos:
        return None
    pos = np.vstack(pos).astype(np.float64)
    sig = np.concatenate(sig)
    col = np.vstack(col)
    r = 3.0 * np.sqrt(sig**2 + (0.6 * fp_max) ** 2)
    rmax = float(r.max())
    lo = pos.min(axis=0) - rmax - 1e-3
    hi = pos.max(axis=0) + rmax + 1e-3
    n = np.maximum(np.ceil((hi - lo) / cell).astype(int), 1)
    hi = lo + n * cell
    i0 = np.floor((pos - r[:, None] - lo) / cell).astype(int)
    i1 = np.floor((pos + r[:, None] - lo) / cell).astype(int)
    span = int((i1 - i0).max()) + 1
    vox, src = [], []
    for dx in range(span):
        for dy in range(span):
            for dz in range(span):
                c = i0 + (dx, dy, dz)
                ok = np.all(c <= i1, axis=1)
                c = np.clip(c[ok], 0, n - 1)
                vox.append(c[:, 0] + n[0] * (c[:, 1] + n[1] * c[:, 2]))
                src.append(np.flatnonzero(ok))
    vox = np.concatenate(vox)
    src = np.concatenate(src)
    order = np.argsort(vox, kind="stable")
    vox, src = vox[order], src[order]
    nvox = int(np.prod(n))
    count = np.bincount(vox, minlength=nvox)
    offset = np.concatenate([[0], np.cumsum(count)[:-1]])
    idx = np.zeros((nvox, 3), np.float32)
    idx[:, 0] = offset
    idx[:, 1] = count
    a = np.column_stack([pos[src], sig[src]]).astype(np.float32)
    return {
        "lo": lo,
        "n": n,
        "cell": cell,
        "idx": idx,
        "pos": a,
        "col": col[src].astype(np.float32),
    }


# ----------------------------------------------------------------------
# Noise, baked once into a texture
# ----------------------------------------------------------------------

# The gas and ICL noise read a periodic value-noise volume baked into a
# texture (made once, behind the build card) instead of hashing it out
# every frame: one texture read per octave.  NOISE_P lattice cells per
# period, NOISE_TPU texels per cell, slices tiled NOISE_COLS across.
# Star fields from shared banks (prototype): every galaxy keeps only its own
# smooth light and star count per star population and level (SHARED_DC_N
# square tiles, one texture); the stars themselves come from one tileable
# star field per population and resolution, built once (`star_bank`) and
# faded in by the galaxy's local star density.
SHARED_STARS = False
SHARED_DC_N = 256
# Levels splatted at once: two are as fast as five (2.8 s a full build)
# and a worker holds ~0.5 GB less (a 2048^2 level takes ~300 MB).
SPLAT_THREADS = 2

BANK_N = 1024
# Per population (as build_points makes them): its point sets, stars per
# coarse texel, brightness law (as drawn there), blur (offline PSF units)
# and complexes (members, size in Rd) or None.  The bank's texels are the
# star textures' (a 16 Rd map: 1 Rd = 128 fine / 64 coarse texels; one PSF
# unit = 2 fine / 1 coarse texels).
SPECIES = (
    ("field", ("field", "midclusters"), 2.0, ("exp2", 80.0), (0.6, 0.6), None),
    (
        "clusters",
        ("clusters", "ring"),
        0.5,
        ("pareto", 1.3, 25.0),
        (0.45, 0.9),
        (2, 10, 0.015, 0.06),
    ),
    (
        "hii",
        ("hii", "ring_hii"),
        0.5,
        ("pareto", 1.5, 12.0),
        (0.175, 0.35),
        (2, 10, 0.02, 0.05),
    ),
)
# Rank ranges of a bank's four layers: a galaxy's local star density fades
# them in, rarest first (whole complexes at a time).
BANK_EDGES = (0.0, 1 / 64, 1 / 16, 1 / 4, 1.0)
_BANK: dict = {}


def star_bank(s: int, fine: bool) -> np.ndarray:
    """Population `s`'s tileable star field (BANK_N square) in four layers
    by rank (RGBA), in units of one mean star per texel."""
    key = (s, fine)
    if key in _BANK:
        return _BANK[key]
    name, _, per_texel, law, sig, cx = SPECIES[s]
    n = BANK_N
    scale = 2.0 if fine else 1.0  # texels per PSF unit
    rd = 64.0 * scale  # texels per Rd
    rng = np.random.default_rng(101 + 7 * s + int(fine))
    ns = int(per_texel / (4.0 if fine else 1.0) * n * n)
    if cx is None:
        x, y = rng.uniform(0, n, ns), rng.uniform(0, n, ns)
        rank = rng.uniform(0, 1, ns)
    else:
        lo, hi, s0, s1 = cx
        k = rng.integers(lo, hi + 1, int(ns / ((lo + hi) / 2)))
        size = np.repeat(rng.uniform(s0, s1, len(k)) * rd, k)
        x = (
            np.repeat(rng.uniform(0, n, len(k)), k)
            + rng.normal(0, 1, k.sum()) * size
        )
        y = (
            np.repeat(rng.uniform(0, n, len(k)), k)
            + rng.normal(0, 1, k.sum()) * size
        )
        rank = np.repeat(rng.uniform(0, 1, len(k)), k)
        ns = len(x)
    if law[0] == "exp2":
        lum = rng.exponential(1.0, ns) ** 2
    else:
        lum = np.minimum(rng.pareto(law[1], ns) + 1, law[2])
    for _ in range(4):
        lum = np.minimum(
            lum / lum.mean(), law[-1] if law[0] == "exp2" else 1e9
        )
    lum /= lum.mean()
    sigma = np.maximum(rng.uniform(sig[0], sig[1], ns) * scale, 0.6)
    layer = np.searchsorted(BANK_EDGES, rank, side="right") - 1
    x, y = np.mod(x, n), np.mod(y, n)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    wx, wy = x - x0, y - y0
    cls = 2.0 ** np.round(np.log2(sigma))
    out = np.zeros((n, n, 4), np.float32)
    for kk in range(4):
        for c in np.unique(cls):
            m = (layer == kk) & (cls == c)
            if not m.any():
                continue
            light = np.zeros(n * n)
            for dx, dy, w in (
                (0, 0, (1 - wx) * (1 - wy)),
                (1, 0, wx * (1 - wy)),
                (0, 1, (1 - wx) * wy),
                (1, 1, wx * wy),
            ):
                flat = ((y0[m] + dy) % n) * n + (x0[m] + dx) % n
                light += np.bincount(
                    flat, weights=lum[m] * w[m], minlength=n * n
                )
            out[..., kk] += gaussian_filter(
                light.reshape(n, n), c, mode="wrap", truncate=3.0
            )
    _BANK[key] = out
    return out


def _count_plane(pts, half, n):
    """Stars per unit area (n x n over [-half, half]^2)."""
    cell = 2 * half / n
    cnt = np.zeros(n * n)
    for p in pts:
        ix = np.floor((p.pos[:, 0] + half) / cell).astype(int)
        iy = np.floor((p.pos[:, 1] + half) / cell).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        cnt += np.bincount(iy[ok] * n + ix[ok], minlength=n * n)
    return cnt.reshape(n, n) / (cell * cell)


def _bank_glsl() -> str:
    """restShared(): level K's splatted stars from the banks."""
    n = len(SPECIES)
    rows = []
    for s, (_, _, per_texel, *_r) in enumerate(SPECIES):
        rows.append(
            f"""  {{
    vec2 tl = (vec2({s}.0, float(K)) * uDcN + clamp(mapUV(pm, uMapHalf, uDcN) * uDcN, 0.5, uDcN - 0.5))
              / vec2({n}.0 * uDcN, {N_LEVELS + 1}.0 * uDcN);
    vec4 dc = texture(rest0Tex, tl);
    // (None of this population here: nothing to fetch.  Its stars far
    // below a pixel: their smooth light, which the bank's mips equal.)
    if (dc.a > 0.0) {{
      if (lod > 4.0) out_ += dc.rgb;
      else {{
        float nb = fine ? {per_texel / 4.0} : {per_texel};
        vec2 ub = base + uBankOff{s};
        vec4 L = fine ? textureLod(bank{s}ATex, ub, lod) : textureLod(bank{s}BTex, ub, lod);
        float p = dc.a * cell * cell / nb;
        float sl = dot(L, clamp((p - lo) / (hi - lo), 0.0, 1.0));
        out_ += dc.rgb * sl / (nb * clamp(p, 1e-6, 1.0));
      }}
    }}
  }}"""
        )
    return (
        """
// Level K's splatted stars: per population, the bank's stars faded in by
// the local star density (rarest layer first), at the galaxy's local light
// per star.
vec3 restShared(int K, vec2 pm, float lA, float lB) {
  bool fine = K < 2;
  float res = fine ? uPtsN : 0.5 * uPtsN;
  float lod = fine ? lA : lB;
  float cell = 2.0 * uMapHalf / res;
  vec2 base = (pm + uMapHalf) / (2.0 * uMapHalf) * res / uBankN;
  const vec4 lo = vec4(0.0, 1.0 / 64.0, 1.0 / 16.0, 0.25);
  const vec4 hi = vec4(1.0 / 64.0, 1.0 / 16.0, 0.25, 1.0);
  vec3 out_ = vec3(0.0);
"""
        + "\n".join(rows)
        + "\n  return out_;\n}\n"
    )


BAKED_NOISE = True
NOISE_P = 32
NOISE_TPU = 2
NOISE_COLS = 8
_NOISE: dict = {}


def noise_volume() -> np.ndarray:
    """(M, M, M) periodic value noise in [0, 1] (smoothstep between random
    lattice values, period NOISE_P), indexed [z, y, x], M = P * TPU."""
    if "vol" not in _NOISE:
        P, T = NOISE_P, NOISE_TPU
        lat = np.random.default_rng(20261022).random((P, P, P))
        c = np.arange(P * T) / T
        i0 = np.floor(c).astype(int)
        f = c - i0
        f = f * f * (3 - 2 * f)
        i1 = (i0 + 1) % P
        v = lat[i0] * (1 - f)[:, None, None] + lat[i1] * f[:, None, None]
        v = v[:, i0] * (1 - f)[None, :, None] + v[:, i1] * f[None, :, None]
        v = (
            v[:, :, i0] * (1 - f)[None, None, :]
            + v[:, :, i1] * f[None, None, :]
        )
        _NOISE["vol"] = v.astype(np.float32)
    return _NOISE["vol"]


def noise_atlas() -> np.ndarray:
    """The noise volume as a 2D atlas of z slices (H, W, 3), each tile
    padded by one wrapped texel so bilinear filtering stays periodic."""
    if "atlas" not in _NOISE:
        v = noise_volume()
        M = v.shape[0]
        S = M + 2
        rows = int(np.ceil(M / NOISE_COLS))
        out = np.zeros((rows * S, NOISE_COLS * S), np.float32)
        pad = np.pad(v, ((0, 0), (1, 1), (1, 1)), mode="wrap")
        for z in range(M):
            r, c = divmod(z, NOISE_COLS)
            out[r * S : (r + 1) * S, c * S : (c + 1) * S] = pad[z]
        _NOISE["atlas"] = np.repeat(out[:, :, None], 3, axis=2)
    return _NOISE["atlas"]


def vnoise_baked(x: np.ndarray) -> np.ndarray:
    """numpy mirror of the shader's baked vnoise (for normalisations)."""
    v = noise_volume()
    M = v.shape[0]
    q = np.mod(np.asarray(x, float) * NOISE_TPU, M)
    i = np.floor(q).astype(int)
    f = q - i
    j = (i + 1) % M
    out = 0.0
    for dz, wz in ((i[..., 2], 1 - f[..., 2]), (j[..., 2], f[..., 2])):
        for dy, wy in ((i[..., 1], 1 - f[..., 1]), (j[..., 1], f[..., 1])):
            for dx, wx in ((i[..., 0], 1 - f[..., 0]), (j[..., 0], f[..., 0])):
                out = out + v[dz, dy, dx] * wz * wy * wx
    return out * 2.0 - 1.0


def _noise_glsl() -> str:
    """vnoise / fbm / fbm2 / fbm6, baked (texture) or procedural."""
    fbms = """float fbm(vec3 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 4; i++) { s += a * vnoise(p); p *= 2.03; a *= 0.5; }
  return s;
}
float fbm6(vec3 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 6; i++) { s += a * vnoise(p); p *= 2.03; a *= 0.55; }
  return s;
}
float fbm2(vec3 p) {
  return 0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03);
}
"""
    if not BAKED_NOISE:
        return _PROC_NOISE
    M = NOISE_P * NOISE_TPU
    S = M + 2
    rows = int(np.ceil(M / NOISE_COLS))
    return (
        f"""float vnoise(vec3 x) {{
  vec3 q = mod(x * {float(NOISE_TPU):.1f}, {float(M):.1f});
  float za = floor(q.z);
  float fz = q.z - za;
  float zb = mod(za + 1.0, {float(M):.1f});
  vec2 inT = q.xy + 1.5;
  vec2 a0 = vec2(mod(za, {float(NOISE_COLS):.1f}), floor(za / {float(NOISE_COLS):.1f})) * {float(S):.1f} + inT;
  vec2 a1 = vec2(mod(zb, {float(NOISE_COLS):.1f}), floor(zb / {float(NOISE_COLS):.1f})) * {float(S):.1f} + inT;
  vec2 sz = vec2({float(NOISE_COLS * S):.1f}, {float(rows * S):.1f});
  return mix(texture(noiseTex, a0 / sz).r, texture(noiseTex, a1 / sz).r, fz) * 2.0 - 1.0;
}}
"""
        + fbms
    )


# ----------------------------------------------------------------------
# Shader
# ----------------------------------------------------------------------

_PROC_NOISE = """float vnoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3(1, 0, 0)), f.x),
                 mix(hash3(i + vec3(0, 1, 0)), hash3(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash3(i + vec3(0, 0, 1)), hash3(i + vec3(1, 0, 1)), f.x),
                 mix(hash3(i + vec3(0, 1, 1)), hash3(i + vec3(1, 1, 1)), f.x), f.y), f.z) * 2.0 - 1.0;
}
float fbm(vec3 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 4; i++) { s += a * vnoise(p); p *= 2.03; a *= 0.5; }
  return s;
}
float fbm6(vec3 p) {
  float a = 0.5, s = 0.0;
  for (int i = 0; i < 6; i++) { s += a * vnoise(p); p *= 2.03; a *= 0.55; }
  return s;
}
float fbm2(vec3 p) {
  return 0.5 * vnoise(p) + 0.25 * vnoise(p * 2.03);
}
"""

_DEC = """//VTK::PositionVC::Dec
in vec3 posMC;
// Uniforms (u*) and samplers (*Tex) are declared by VTK from the
// shader property's custom uniforms and the actor's named textures.

float sech2(float z, float h) {
  float c = cosh(clamp(z / h, -30.0, 30.0));
  return 1.0 / (c * c) / (2.0 * h);
}
// A flattened 3D exponential (pseudo-bulges: Sersic n ~ 1), unit total.
float expo3(vec3 p, float h, float q) {
  float m = length(vec3(p.x, p.y, p.z / q));
  return exp(-m / h) / (25.1327412 * h * h * h * q);
}
float hernq(vec3 p, float a, float q, vec3 ax) {
  float m = length(vec3(p.x / ax.x, p.y / ax.y, p.z / (ax.z * q)));
  m = max(m, 0.004);
  return a / (6.2831853 * ax.x * ax.y * ax.z * q) / (m * pow(m + a, 3.0));
}
vec2 mapUV(vec2 xy, float half_, float n) {
  return (((xy + half_) / (2.0 * half_)) * (n - 1.0) + 0.5) / n;
}
float hash3(vec3 p) {
  p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.13));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
// Exact integral over one step of a sech^2 layer (z0 -> z1 along the ray),
// times dt / dz: no banding however coarse the step through a thin layer.
float pint(float z0, float z1, float h, float dt) {
  float dz = z1 - z0;
  if (abs(dz) < 0.05 * h) return sech2(0.5 * (z0 + z1), h) * dt;
  return 0.5 * (tanh(clamp(z1 / h, -15.0, 15.0)) - tanh(clamp(z0 / h, -15.0, 15.0)))
         * dt / dz;
}
vec2 rayBox(vec3 ro, vec3 inv, vec3 lo, vec3 hi) {
  vec3 a = (lo - ro) * inv;
  vec3 b = (hi - ro) * inv;
  return vec2(max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)),
              min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)));
}
vec2 raySphere(vec3 ro, vec3 rd, float r) {
  float b = dot(ro, rd);
  float d = b * b - (dot(ro, ro) - r * r);
  if (d <= 0.0) return vec2(1e30, -1e30);
  return vec2(-b - sqrt(d), -b + sqrt(d));
}
float gauss2(float b, float s) { return exp(-0.5 * b * b / (s * s)) / (6.2831853 * s * s); }
vec3 screenB(vec3 a, vec3 b) { return 1.0 - (1.0 - a) * (1.0 - b); }
//GAS::Dec
"""

_IMPL = """//VTK::Light::Impl
  vec3 ro = uCam;
  vec3 rd = normalize(posMC - uCam);
  vec3 inv = 1.0 / rd;
  vec2 tb = rayBox(ro, inv, uBoxLo, uBoxHi);
  float t0 = max(tb.x, 0.0);
  float t1 = tb.y;

  // Closest approach to the centre (nucleus, AGN, ICL, gas overlays).
  float tc = max(-dot(ro, rd), 0.0);
  vec3 cp = ro + tc * rd;
  float bimp = length(cp);

  // Level of detail for the stars, from the pixel size at the galaxy:
  // level LV is drawn exactly up to 2^LV * FP_MAX, crossfading into the
  // next level (LV = uNLevels: splats only, beyond the coarsest level).
  float fpC = max(length(ro) , 1e-3) * uPixAng;
  float lf = clamp(log2(max(2.0 * fpC / uFpMax, 1e-6)), 0.0, uNLevels);
  int LV = int(floor(lf));
  float wLV = smoothstep(0.55, 1.0, lf - float(LV));
  if (float(LV) >= uNLevels) { LV = int(uNLevels + 0.5); wLV = 0.0; }
  #define REST(K, UA, UB, LA, LB) ((K) == 0 ? textureLod(rest0Tex, UA, LA).rgb \
    : (K) == 1 ? textureLod(rest1Tex, UA, LA).rgb \
    : (K) == 2 ? textureLod(rest2Tex, UB, LB).rgb \
    : (K) == 3 ? textureLod(rest3Tex, UB, LB).rgb : textureLod(rest4Tex, UB, LB).rgb)

  // Only the regions that hold light are marched; the empty rest of the
  // box is jumped.  Disk slab, core sphere (the body for an elliptical),
  // debris cube, ICL sphere.
  vec2 rS = vec2(1e30, -1e30);
  if (uIsDisk > 0.5)
    rS = rayBox(ro, inv, vec3(-uMapHalf, -uMapHalf, -uZCut), vec3(uMapHalf, uMapHalf, uZCut));
  vec2 rC = raySphere(ro, rd, uRCore);
  vec2 rA = vec2(1e30, -1e30);
  if (uHasAtlas > 0.5) rA = rayBox(ro, inv, uAtlasLo, uAtlasHi);
  vec2 rI = vec2(1e30, -1e30);
  if (uLIcl > 0.0) rI = raySphere(ro, rd, uIclR);
  rS = vec2(max(rS.x, t0), min(rS.y, t1));
  rC = vec2(max(rC.x, t0), min(rC.y, t1));
  rA = vec2(max(rA.x, t0), min(rA.y, t1));
  rI = vec2(max(rI.x, t0), min(rI.y, t1));
  float rz = abs(rd.z);
  // (Four voxels a step: the debris is smooth on that scale; measured on
  // the strongest shells, tails and streams, no pixel changes by more than
  // 5 of 255, for a third to a half of these galaxies' frame time.)
  float dtAtlas = 8.0 * uAtlasHalf / uAtlasN;
  float dtIcl = max((rI.y - rI.x) / 40.0, 1e-3);
  float tEnd = max(max(rS.y, rC.y), max(rA.y, rI.y));

  // Dark arm lanes: a thin screen in the disk plane, dimming and
  // reddening what lies behind it (stars included), from where the ray
  // crosses it (tpL) on.
  // (A disturbed lenticular's sheet is tilted: uLaneN is its normal, uLaneE1
  // and uLaneE2 the axes it is mapped on; the disc plane for any other.)
  vec3 scrL = vec3(1.0);
  float tpL = 1e30;
  float rn = abs(dot(rd, uLaneN));
  if (uIsDisk > 0.5 && rn > 1e-4) {
    float tp = -dot(ro, uLaneN) / dot(rd, uLaneN);
    if (tp > 0.0) {
      vec3 q = ro + tp * rd;
      vec2 pp = vec2(dot(q, uLaneE1), dot(q, uLaneE2));
      if (abs(pp.x) < uMapHalf && abs(pp.y) < uMapHalf) {
        float lt = texture(mapTex, mapUV(pp, uMapHalf, uMapN)).a;
        if (lt > 0.0) {
          scrL = exp(-lt * min(1.0 / rn, 4.0) * uDustK);
          tpL = tp;
        }
      }
    }
  }

  vec3 col = vec3(0.0);
  vec3 tau = vec3(0.0);
  float tauC = 0.0;
  bool passedC = false;
  float t = min(min(rS.x, rC.x), min(rA.x, rI.x));
  for (int it = 0; it < 4096; it++) {
    if (t >= tEnd || float(it) >= uMaxSteps) break;
    bool inS = t >= rS.x && t < rS.y;
    bool inC = t >= rC.x && t < rC.y;
    bool inA = t >= rA.x && t < rA.y;
    bool inI = t >= rI.x && t < rI.y;
    if (!(inS || inC || inA || inI)) {
      float nx = 1e30;
      if (rS.x > t && rS.x < rS.y) nx = min(nx, rS.x);
      if (rC.x > t && rC.x < rC.y) nx = min(nx, rC.x);
      if (rA.x > t && rA.x < rA.y) nx = min(nx, rA.x);
      if (rI.x > t && rI.x < rI.y) nx = min(nx, rI.x);
      if (nx >= 1e29) break;
      if (!passedC && nx >= tc) { tauC = tau.g; passedC = true; }
      t = nx;
      continue;
    }
    float dt = 1e30;
    if (inS) {
      // Every layer is integrated exactly in z, so steps can grow away from
      // the midplane; near it they stay short enough to follow the maps.
      float zs = abs(ro.z + t * rd.z);
      dt = clamp((0.03 + 0.5 * zs) / max(rz, 1e-3), 0.004, zs < 0.15 ? 0.03 : 0.08);
    }
    if (inC) dt = min(dt, clamp(0.2 * length(ro + t * rd), uDtCore, 1.0));
    // Inside the body the step stays the body's own (finer steps there
    // would integrate the smooth light differently and outline the debris
    // cube); the debris volume is sub-sampled within the step instead.
    if (inA && !inC) dt = min(dt, dtAtlas);
    if (inI) dt = min(dt, dtIcl);
    // Never step over the start of a finer region.
    if (t < rS.x) dt = min(dt, rS.x - t);
    if (t < rC.x) dt = min(dt, rC.x - t);
    if (t < rA.x) dt = min(dt, rA.x - t);
    dt = max(min(dt, tEnd - t), 1e-4);
    vec3 p = ro + (t + 0.5 * dt) * rd;
    float z0 = ro.z + t * rd.z;
    float z1 = z0 + dt * rd.z;
    vec3 e = vec3(0.0);  // emission integrated over the step
    float kap = 0.0;     // dust optical depth over the step
    if (uIsDisk > 0.5) {
      // The layers' light sits at the midplane: sample the maps where the
      // ray is nearest it within this step, not at the step's midpoint.
      vec2 pm = (ro + clamp(-ro.z * inv.z, t, t + dt) * rd).xy;
      if (inS && abs(pm.x) < uMapHalf && abs(pm.y) < uMapHalf) {
        // Mip level from this point's pixel footprint.
        float fpS = (t + 0.5 * dt) * uPixAng;
        float lodM = max(log2(fpS * uMapN / (2.0 * uMapHalf)), 0.0);
        vec3 m = textureLod(mapTex, mapUV(pm, uMapHalf, uMapN), lodM).rgb;
        // Inside-out growth: older (redder) inside, younger outside.
        vec3 oldC = mix(uOldRGB, uOldOutRGB, smoothstep(0.0, uGradR, length(pm)));
        // (The old disc: thin, and a thick disc's share uThick.)
        float pOld = mix(pint(z0, z1, uHz, dt), pint(z0, z1, uHzThick, dt), uThick);
        e += m.r * pOld * oldC + m.g * pint(z0, z1, uHzYoung, dt) * uYoungRGB;
        kap = m.b * pint(z0, z1, uDustH, dt);
        // The disc's gas (Gas on): ionised gas glowing round the star
        // formation, and the molecular clouds' dust, darker.
        if (uDiscGas > 0.5) {
          vec4 gsx = textureLod(gasTex, mapUV(pm, uMapHalf, uMapN), lodM);
          e += gsx.r * pint(z0, z1, uIonH, dt) * uIonRGB;
          kap += gsx.g * pint(z0, z1, uDustH, dt);
        }
        {
          // Splatted stars: those the current level(s) don't draw exactly.
          // (They sit in a thin layer: steps well off it, where they add
          // next to nothing, skip them.)
          float wz = pint(z0, z1, 0.04, dt);
          if (wz > 1e-4) {
            vec2 uA = mapUV(pm, uMapHalf, uPtsN);
            vec2 uB = mapUV(pm, uMapHalf, 0.5 * uPtsN);
            float lA = max(log2(fpS * uPtsN / (2.0 * uMapHalf)), 0.0);
            float lB = max(lA - 1.0, 0.0);
            vec3 rs = (1.0 - wLV) * REST(LV, uA, uB, lA, lB);
            if (wLV > 0.0) rs += wLV * REST(LV + 1, uA, uB, lA, lB);
            e += uPtsGain * rs * wz;
          }
        }
      }
      if (inC) {
        float bul = uLBulge * (1.0 - uBulgeEnv) * hernq(p, uBulgeA, uBulgeQ, vec3(1.0)) * dt;
        // Part of it spread wider, so its shape fades into the disc's light
        // (faded to nothing at the core's edge, so no rim shows).
        if (uBulgeEnv > 0.0)
          bul += uLBulge * uBulgeEnv * hernq(p, uBulgeA * uBulgeEnvK, uBulgeQ, vec3(1.0))
                 * pow(max(1.0 - dot(p, p) / (uRCore * uRCore), 0.0), 2.0) * dt;
        // Pseudo-bulge: compact and flattened (instability-built).
        if (uLPseudo > 0.0) bul += uLPseudo * expo3(p, uPseudoA, uPseudoQ) * dt;
        if (uBarLen > 0.0) {
          float bx = uBarLen, by = uBarLen * uBarAxis;
          // An exponential ellipse: a boxier one reads as a lit rectangle.
          // It ends at its length (fading out by 1.25 of it, inside the core
          // it is drawn in), so no edge shows however deep the exposure.
          float mb = sqrt(pow((p.x - uBarOff.x) / bx, 2.0) + pow((p.y - uBarOff.y) / by, 2.0));
          float bar = exp(-1.6 * mb) * (1.0 - smoothstep(uBarFade, 1.25, mb));
          // A buckled bar is thickest half way out: boxy / peanut-shaped
          // seen edge-on.
          float hb = 0.12;
          if (uPeanut > 0.0)
            hb = 0.07 + 0.4 * uPeanut * exp(-pow((abs(p.x) / bx - 0.5) / 0.25, 2.0));
          bul += uLBar * bar * pint(z0, z1, hb, dt) / (2.4544 * bx * by);
        }
        e += bul * uBulgeRGB;
      }
    } else if (inC) {
      e += (uCoreFrac * hernq(p, 0.22, 1.0, uEllAxes) * uBulgeRGB
         + (1.0 - uCoreFrac) * hernq(p, uEnvA, 1.0, uEllAxes) * (uOldRGB * 0.95 + 0.05)) * dt;
      if (uDustLane > 0.0) {
        float rr = length(p.xz);
        float y0 = ro.y + t * rd.y;
        kap = uDustLane * 2.5 * exp(-rr / uLaneR) * (1.0 - exp(-pow(rr / (0.2 * uLaneR), 2.0)))
            * pint(y0, y0 + dt * rd.y, uLaneH, dt);
        // Irregular filaments through the core: the ridges of a noise.
        if (uDustFil > 0.0) {
          float fz = fbm2(p / uFilSize + vec3(17.0)) / uEllFbmStd;
          kap += uDustLane * uDustFil * exp(-pow(fz / 0.3, 2.0)) * exp(-length(p) / uFilR) * dt;
        }
      }
    }
    // (Faded to nothing at its sphere's edge, so no rim shows.)
    if (inI) e += uLIcl * hernq(p, uIclA, 0.85, vec3(1.0))
                  * pow(max(1.0 - dot(p, p) / (uIclR * uIclR), 0.0), 2.0)
                  * (uOldRGB * 0.9 + 0.08) * dt;
    if (inA) {
      // 3D emissivity volume stored as a 2D atlas of z slices (inlined:
      // samplers are declared after the PositionVC::Dec block).
      int ns = int(clamp(ceil(dt / dtAtlas), 1.0, 8.0));
      vec3 acc = vec3(0.0);
      for (int k = 0; k < 8; k++) {
        if (k >= ns) break;
        vec3 pa = ro + (t + (float(k) + 0.5) / float(ns) * dt) * rd;
        vec3 q = (pa + uAtlasHalf) / (2.0 * uAtlasHalf);
        if (all(greaterThanEqual(q, vec3(0.0))) && all(lessThanEqual(q, vec3(1.0)))) {
          float zf = q.z * uAtlasN - 0.5;
          float za = clamp(floor(zf), 0.0, uAtlasN - 1.0);
          float zb = min(za + 1.0, uAtlasN - 1.0);
          float fz = clamp(zf - za, 0.0, 1.0);
          vec2 inT = clamp(q.xy * uAtlasN, 0.5, uAtlasN - 0.5);
          vec2 a0 = vec2(mod(za, uAtlasNx), floor(za / uAtlasNx)) * uAtlasN + inT;
          vec2 a1 = vec2(mod(zb, uAtlasNx), floor(zb / uAtlasNx)) * uAtlasN + inT;
          // (Either volume may be empty: a jellyfish tail is all gas, and
          // only a galaxy with one has gas in it.)
          if (uStarAtlas > 0.5)
            acc += mix(texture(atlasTex, a0 / uAtlasSize).rgb,
                       texture(atlasTex, a1 / uAtlasSize).rgb, fz);
          if (uDiscGas > 0.5 && uGasAtlas > 0.5)
            acc += mix(texture(gasAtlasTex, a0 / uAtlasSize).rgb,
                       texture(gasAtlasTex, a1 / uAtlasSize).rgb, fz);
        }
      }
      e += acc * dt / float(ns);
    }
    vec3 att = exp(-(tau + 0.5 * kap * uDustK));
    col += e * att * (t + 0.5 * dt > tpL ? scrL : vec3(1.0));
    tau += kap * uDustK;
    if (!passedC && t + dt >= tc) { tauC = tau.g; passedC = true; }
    t += dt;
  }
  if (!passedC) tauC = tau.g;

  // Point sources, exactly: walk the grid cells the ray crosses (3D DDA);
  // each star counts in the cell holding the ray's closest approach to it.
  // Stars are drawn in display space: each gets the tone-mapped brightness
  // of its own peak at the offline renders' scale (dimmed and reddened by
  // the dust in front of it) and a profile about a pixel across, so a
  // bright star is a brighter point, not a bigger, saturated disc.
  vec3 starD = vec3(0.0);
  for (int pass = 0; pass < 2; pass++) {
    int lv = LV + pass;
    float wp = pass == 0 ? 1.0 - wLV : wLV;
    if (wp <= 0.0 || float(lv) >= uNLevels) continue;
    vec3 gLo = uGridLo0; vec3 gNf = uGridN0; float gCell = uGridCell0; float gBase = uIdxBase0;
    if (lv == 1) { gLo = uGridLo1; gNf = uGridN1; gCell = uGridCell1; gBase = uIdxBase1; }
    else if (lv == 2) { gLo = uGridLo2; gNf = uGridN2; gCell = uGridCell2; gBase = uIdxBase2; }
    else if (lv == 3) { gLo = uGridLo3; gNf = uGridN3; gCell = uGridCell3; gBase = uIdxBase3; }
    float fpMaxL = uFpMax * exp2(float(lv));
    vec2 g = rayBox(ro, inv, gLo, gLo + gNf * gCell);
    float g0 = max(g.x, 0.0);
    if (g.y > g0) {
      ivec3 N = ivec3(gNf + 0.5);
      int base = int(gBase + 0.5);
      vec3 q = ro + g0 * rd;
      ivec3 c = clamp(ivec3(floor((q - gLo) / gCell)), ivec3(0), N - ivec3(1));
      ivec3 st = ivec3(rd.x > 0.0 ? 1 : -1, rd.y > 0.0 ? 1 : -1, rd.z > 0.0 ? 1 : -1);
      vec3 tDel = abs(gCell * inv);
      vec3 tMx = (gLo + (vec3(c) + step(vec3(0.0), rd)) * gCell - ro) * inv;
      float tIn = g0;
      for (int k = 0; k < 1024; k++) {
        float tOut = min(min(tMx.x, tMx.y), tMx.z);
        int id = base + c.x + N.x * (c.y + N.y * c.z);
        vec3 oc = texelFetch(gIdxTex, ivec2(id % uIdxW, id / uIdxW), 0).rgb;
        int off = int(oc.r + 0.5);
        int cnt = int(oc.g + 0.5);
        for (int j = 0; j < cnt; j++) {
          int en = off + j;
          ivec2 ec = ivec2(en % uEntW, en / uEntW);
          vec4 A = texelFetch(gPosTex, ec, 0);
          float ts = dot(A.xyz - ro, rd);
          if (ts < tIn || ts >= tOut || ts <= 0.0) continue;
          vec3 dv = A.xyz - ro - ts * rd;
          float d2 = dot(dv, dv);
          float fp = min(ts * uPixAng, fpMaxL);
          float s2 = A.w * A.w + 0.25 * fp * fp;
          if (d2 > 9.0 * s2) continue;
          float tauP = 0.0;
          if (uIsDisk > 0.5 && abs(A.x) < uMapHalf && abs(A.y) < uMapHalf) {
            float k0 = texture(mapTex, mapUV(A.xy, uMapHalf, uMapN)).b;
            // (With Gas, the molecular clouds' dust too.)
            if (uDiscGas > 0.5)
              k0 += texture(gasTex, mapUV(A.xy, uMapHalf, uMapN)).g;
            tauP = k0 * 0.5 * (1.0 + sign(rd.z) * tanh(A.z / uDustH)) / max(rz, 0.01);
          }
          vec4 C = texelFetch(gColTex, ec, 0);
          vec3 L = C.rgb * exp(-tauP * uDustK) * (ts > tpL ? scrL : vec3(1.0));
          float Lm = max((L.r + L.g + L.b) / 3.0, 1e-30);
          // Peak at the offline PSF width (a little sharper), against the
          // galaxy's base exposure: the same brightness at any zoom.
          float sd2 = 0.5 * C.a * C.a;
          float pk = Lm / (6.2831853 * sd2) / uWhite0;
          float cpk = min(asinh(uQ * pk) / asinh(uQ), 1.0);
          starD += wp * cpk * (L / Lm) * exp(-0.5 * d2 / s2);
        }
        if (tOut >= g.y) break;
        if (tMx.x <= tMx.y && tMx.x <= tMx.z) { c.x += st.x; tMx.x += tDel.x; }
        else if (tMx.y <= tMx.z) { c.y += st.y; tMx.y += tDel.y; }
        else { c.z += st.z; tMx.z += tDel.z; }
        if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, N))) break;
        tIn = tOut;
      }
    }
  }

  // Nucleus and AGN glow (analytic PSFs, dimmed by the dust at the centre).
  vec3 tC = exp(-0.5 * tauC * uDustK);
  // Point-like cores are a pixel across at any zoom, not a fixed size.
  float fpN = min(fpC, uPixProto);
  if (uLNuc > 0.0)
    col += uLNuc * gauss2(bimp, max(uNucSig, 0.8 * fpN)) * vec3(1.0, 0.93, 0.85) * tC;
  if (uAgn > 0.0) {
    float L = 8.0 * uAgn;
    col += L * (gauss2(bimp, 0.9 * fpN) + 0.15 * gauss2(bimp, 4.0 * fpN)
              + 0.05 * gauss2(bimp, uFrameProto / 60.0)) * vec3(0.85, 0.92, 1.0) * tC;
  }

  // The galaxy's colour as its photometry has it (1 without).
  col *= uColGain;
  starD *= uColGain;

  // asinh tone map (as raymarch.tonemap).
  float lum = (col.r + col.g + col.b) / 3.0;
  float x = max(lum / uWhite, 1e-12);
  float f = asinh(uQ * x) / asinh(uQ) / x;
  vec3 outc = col / uWhite * f;
  float l2 = (outc.r + outc.g + outc.b) / 3.0;
  if (uShoulder > 0.0 && l2 > uShoulder) {
    float w = 1.0 - uShoulder;
    float l3 = uShoulder + w * (1.0 - exp(-(l2 - uShoulder) / w));
    outc *= l3 / l2;
    l2 = l3;
  }
  outc = clamp(vec3(l2) + uSat * (outc - vec3(l2)), 0.0, 1.0);
  outc = screenB(outc, clamp(uPtsGain * starD, 0.0, 1.0));

  // ICL envelope (display overlay, around the closest-approach point).
  if (uIclOpacity > 0.0) {
    vec2 rot = vec2(cos(uIclAng) * cp.x + sin(uIclAng) * cp.y,
                    (-sin(uIclAng) * cp.x + cos(uIclAng) * cp.y) / 0.8);
    float R = length(vec3(rot, cp.z / 0.8)) + 1e-3;
    float prof = pow(1.0 + pow(R / (0.5 * uIclRin), 2.0), -1.2)
               * (1.0 - exp(-pow(R / uIclHole, 2.0)))
               * exp(-pow(R / (2.2 * uIclRin), 2.0))
               * exp(0.2 * fbm(cp * 3.0 / uIclRin));
    vec3 icl = clamp(uIclOpacity * 0.8 * prof * uIclRGB, 0.0, 1.0);
    outc = screenB(outc, icl);
  }
  //GAS::Impl
  float a = max(max(outc.r, outc.g), outc.b);
  gl_FragData[0] = vec4(outc / max(a, 1e-6), a);
"""


def icl_extent(rc) -> float:
    """Scale of the ICL glow and stripped stars, model units: the galaxy's
    size, or (ICL_LOOK size > 0) that many envelope scales."""
    from visage.hd.model import ICL_LOOK

    r_in = 1.2 * rc.extent
    if ICL_LOOK["size"] > 0:
        r_in = max(r_in, ICL_LOOK["size"] * rc.icl_a)
    return float(r_in)


def _dots(pops, px_proto, white):
    """Point-like populations as (pos, radius, display colour) splats."""
    pos = np.vstack([p.pos for p in pops])
    sig = np.concatenate([np.maximum(p.sigma, 0.6) for p in pops]) * px_proto
    lum = np.concatenate(
        [
            p.lum * (SPRINKLE if p.name in ("field", "globulars") else 1)
            for p in pops
        ]
    )
    rgb = np.vstack([p.rgb for p in pops])
    # Each is a pixel-sized dot in the offline renders: give it the
    # tone-mapped brightness of its own peak.
    x = np.maximum(lum / (2 * np.pi * sig**2) / white, 1e-12)
    c = np.clip(np.arcsinh(40.0 * x) / np.arcsinh(40.0), 0.0, 1.0)
    return pos, 1.5 * sig, c[:, None] * rgb


def icl_stars(gal, rc, px_proto):
    """The ICL's stripped stars (as raymarch.icl_zone's sprinkle), in 3D:
    drawn from the same envelope profile, display brightness as there."""
    from visage.hd.model import ICL_LOOK

    rng = np.random.default_rng(rc.seed + 13)
    r_in = icl_extent(rc)

    def prof(r):
        p = (1 + (r / (0.5 * r_in)) ** 2) ** -1.2
        p *= 1 - np.exp(-((r / (0.35 * 1.2 * rc.extent)) ** 2))
        return p * np.exp(-((r / (2.2 * r_in)) ** 2))

    rr = np.linspace(0, 4 * r_in, 2000)
    cdf = np.cumsum(rr**2 * prof(rr))
    cdf /= cdf[-1]
    n = int(np.clip(ICL_LOOK["stars"] * gal.ics / 1e8, 200, 20000))
    r = np.interp(rng.uniform(0, 1, n), cdf, rr)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    pos = v * r[:, None] * np.array([1.0, 0.8, 0.8])
    f = float(np.clip((np.log10(gal.ics) - 9.0) / 3.0, 0.0, 1.0))
    opacity = 0.025 + 0.1 * f
    c = np.clip(opacity * 1.3 * rng.uniform(0.3, 1.0, n), 0.0, 1.0)
    colour = c[:, None] * np.asarray(rc.icl_rgb)
    return pos, np.full(n, 0.7 * px_proto * 1.5), colour


def _env_reach() -> float:
    """How much further than 8 bulge radii the core reaches, to hold the
    bulge's wider envelope (BULGE_SOFT)."""
    if BULGE_SOFT["envelope"] <= 0:
        return 1.0
    return max(1.0, 0.6 * float(BULGE_SOFT["env_scale"]))


def prepare(
    rc: GalaxyRecipe,
    maps: PlaneMaps | None,
    pts,
    npts: int = 2048,
    atlas_n: int = 112,
) -> dict:
    """The CPU side of a build (numpy only, safe off the main thread): the
    texture arrays, the exact-star grid and the layout numbers the shader
    needs.  `npts` / `atlas_n`: splat and debris-volume resolution."""
    disk = rc.kind == "disk"
    E = rc.extent * (1.3 if disk else 1.0)
    px_proto = 2 * E / 1024.0
    # Stars: per level of detail, the brightest in each cell drawn exactly,
    # the rest splatted.
    stars = [p for p in pts if disk and p.name in _POINT_SIZE]
    exact, rest = split_levels(stars)
    # Point-like 3D sources (an elliptical's field stars and globular
    # clusters) are tiny splats; only diffuse 3D light (merger shells,
    # tails, streams) goes into the emissivity volume.
    sprinkle = [
        p
        for p in pts
        if (not disk and p.name in ("field", "globulars"))
        or p.name == "jellyknots"  # star-forming knots in a jellyfish tail
    ]
    # Diffuse 3D light: merger debris, tidal features, ICL streams, cooling
    # filaments, ram-pressure tails.
    vol = [p for p in pts if p.name in VOLUME_POPS]
    gvol = [p for p in pts if p.name in GAS_POPS]
    gas_sprinkle = [p for p in pts if p.name in GAS_SPRINKLE]

    tex = {}
    dummy3 = np.zeros((2, 2, 3), np.float32)
    if disk:
        dA = (2 * maps.half / (maps.old.shape[0] - 1)) ** 2
        n_old = 1.0 / (maps.old.sum() * dA)
        n_young = 1.0 / (maps.young.sum() * dA)
        lanes = maps.lanes if maps.lanes is not None else 0 * maps.dust
        share = OLD_SMOOTH
        if OLD_CORE > 0 and rc.l_bulge + rc.l_pseudo > 0:
            ax = np.linspace(-maps.half, maps.half, maps.old.shape[0])
            r = np.hypot(*np.meshgrid(ax, ax)) / OLD_CORE
            share = OLD_SMOOTH + (1 - OLD_SMOOTH) * np.exp(-(r**2))
        m = np.dstack(
            [
                rc.l_disk * share * n_old * maps.old,
                rc.l_young * YOUNG_SMOOTH * n_young * maps.young,
                maps.dust,
                lanes,
            ]
        ).astype(np.float32)
        tex["mapTex"] = (m, "mip")
        # The disc's gas (Gas on): ionised gas (its light), and the
        # molecular clouds' dust (optical depth), fading to nothing before
        # the map's edge.
        from visage.hd.model import cloud_dust

        ion = maps.ion if maps.ion is not None else 0 * maps.dust
        n_ion = 1.0 / max(float(ion.sum()) * dA, 1e-30)
        ax = np.linspace(-1, 1, maps.old.shape[0])
        edge = np.clip((1 - np.hypot(*np.meshgrid(ax, ax))) / 0.2, 0, 1)
        tex["gasTex"] = (
            np.dstack(
                [
                    rc.l_ion * n_ion * ion * edge,
                    cloud_dust(rc, maps) * edge,
                    0 * ion,
                    0 * ion,
                ]
            ).astype(np.float32),
            "mip",
        )
        from concurrent.futures import ThreadPoolExecutor

        # Splats of what each level leaves out (the finest two at full
        # resolution; coarser levels are only used from further away).
        sizes = [npts, npts] + [npts // 2] * (len(rest) - 2)
        if SHARED_STARS:
            # Only each population's smooth light and star count per level,
            # as tiles of one texture (the stars come from the banks).
            nd = SHARED_DC_N

            def _dc(args):
                L, s = args
                a = [p for p in rest[L] if p.name in SPECIES[s][1]]
                d = gaussian_filter(
                    _splat_plane(a, maps.half, nd, px_proto), (1, 1, 0)
                )
                c = gaussian_filter(_count_plane(a, maps.half, nd), 1)
                return L, s, np.dstack([d, c])

            atlas = np.zeros(
                (len(rest) * nd, len(SPECIES) * nd, 4), np.float32
            )
            jobs = [
                (L, s) for L in range(len(rest)) for s in range(len(SPECIES))
            ]
            with ThreadPoolExecutor(8) as ex:
                for L, s, img in ex.map(_dc, jobs):
                    atlas[L * nd : (L + 1) * nd, s * nd : (s + 1) * nd] = img
            tex["rest0Tex"] = (atlas, "linear")
        else:
            with ThreadPoolExecutor(SPLAT_THREADS) as ex:
                splats = list(
                    ex.map(
                        lambda a: _splat_plane(
                            a[0], maps.half, a[1], px_proto
                        ),
                        zip(rest, sizes, strict=True),
                    )
                )
            for L, img in enumerate(splats):
                tex[f"rest{L}Tex"] = (img, "mip")
        map_info = (maps.half, maps.old.shape[0], npts)
    else:
        tex["mapTex"] = (dummy3, "mip")
        tex["gasTex"] = (np.zeros((2, 2, 4), np.float32), "mip")
        for L in range(N_LEVELS + 1):
            tex[f"rest{L}Tex"] = (dummy3, "mip")
        map_info = (1.0, 2, 2)

    # (The gas's volume has the same layout: one lookup serves both.)
    atlas_info = None
    tex["atlasTex"] = (dummy3, "linear")
    tex["gasAtlasTex"] = (dummy3, "linear")
    boxes = {}
    if vol or gvol:
        allpos = np.vstack([p.pos for p in vol + gvol])
        atlas_half = float(max(np.percentile(np.abs(allpos), 99.5), E))
        for name, ps in (("atlasTex", vol), ("gasAtlasTex", gvol)):
            if ps:
                atlas, nx, ny, boxes[name] = _splat_volume(
                    ps, atlas_half, atlas_n, px_proto
                )
                tex[name] = (atlas, "linear")
        atlas_info = (atlas_half, atlas_n, nx, (nx * atlas_n, ny * atlas_n))

    # One grid per level, packed into one set of textures.
    levels, idx, posl, coll = [], [], [], []
    n_vox = n_ent = 0
    for L, ex_L in enumerate(exact if disk else []):
        g = (
            point_grid(ex_L, px_proto, GRID_CELL * 2**L, FP_MAX * 2**L)
            if ex_L
            else None
        )
        if g is None:
            break
        i = g["idx"].copy()
        i[:, 0] += n_ent
        idx.append(i)
        posl.append(g["pos"])
        coll.append(g["col"])
        levels.append(
            {"lo": g["lo"], "n": g["n"], "cell": g["cell"], "base": n_vox}
        )
        n_vox += len(i)
        n_ent += len(g["pos"])
    grid = levels or None
    if grid is not None:
        tex["gIdxTex"] = (_rows(np.vstack(idx), _IDX_W), "nearest")
        tex["gPosTex"] = (_rows(np.vstack(posl), _ENT_W), "nearest")
        tex["gColTex"] = (_rows(np.vstack(coll), _ENT_W), "nearest")
    else:
        tex["gIdxTex"] = (dummy3, "nearest")
        tex["gPosTex"] = (np.zeros((2, 2, 4), np.float32), "nearest")
        tex["gColTex"] = (np.zeros((2, 2, 4), np.float32), "nearest")
    # The light maps are smooth values of order 1: half precision holds
    # them to ~0.1% and halves a build's memory (the cache of recent
    # builds, and the copy back from a worker).  Uploads are float32 as
    # before.  The exact-star tables (indices up to ~1e6, positions) stay
    # single precision.
    for k, (arr, mode) in list(tex.items()):
        if mode != "nearest":
            tex[k] = (np.asarray(arr, np.float16), mode)
    return {
        "tex": tex,
        "sprinkle": sprinkle,
        "gas_sprinkle": gas_sprinkle,
        "map": map_info,
        "atlas": atlas_info,
        "star_atlas": boxes.get("atlasTex"),
        "gas_atlas": boxes.get("gasAtlasTex"),
        "grid": grid,
        "shared": bool(disk and SHARED_STARS),
    }


class GPUGalaxy:
    """The GPU ray-marched galaxy as one VTK actor."""

    def __init__(self, plotter):
        self._pl = plotter
        self.actor = None
        self._uni = None

    def build(
        self,
        rc: GalaxyRecipe,
        maps: PlaneMaps | None,
        pts,
        white: float,
        user_matrix: np.ndarray,
        gal=None,
        gas=None,
        prep=None,
        icl: bool = True,
    ):
        """Create the actor.  `user_matrix` (4x4) maps galaxy-frame model
        units to world coordinates; `gas` is an optional GasSpec.  `prep` is
        `prepare(rc, maps, pts)`, if already made (e.g. on a worker
        thread)."""
        import pyvista as pv
        import vtk

        self.clear()
        self.rc = rc
        disk = rc.kind == "disk"
        E = rc.extent * (1.3 if disk else 1.0)
        self.frame_proto = 2 * E
        px_proto = 2 * E / 1024.0

        if prep is None:
            prep = prepare(rc, maps, pts)
        tex = {
            k: float_texture(arr, mode != "nearest", mode == "mip")
            for k, (arr, mode) in prep["tex"].items()
        }
        tex["noiseTex"] = float_texture(noise_atlas(), True, False)
        if prep.get("shared"):
            for s in range(len(SPECIES)):
                tex[f"bank{s}ATex"] = bank_texture(s, True)
                tex[f"bank{s}BTex"] = bank_texture(s, False)
        sprinkle = prep["sprinkle"]
        gas_sprinkle = prep.get("gas_sprinkle", [])
        map_half, map_n, npts = prep["map"]
        has_atlas = prep["atlas"] is not None
        atlas_half, atlas_n, atlas_nx, atlas_size = prep["atlas"] or (
            1.0,
            2,
            1,
            (2, 2),
        )
        grid = prep["grid"]

        # Bounding box of everything optical (gas extends it if on).
        if disk:
            hx = max(map_half, atlas_half if has_atlas else 0.0)
            hz = max(1.5, atlas_half if has_atlas else 0.0, 8 * rc.bulge_a)
        else:
            hx = hz = max(E * 1.5, atlas_half if has_atlas else 0.0)
        if gal is not None:
            # Room for the halo gas whether or not it is shown, so Gas can
            # be toggled without rebuilding: out to 1.35 Rvir, where its
            # fade at Rvir has reached zero (no box edge in view).
            hx = hz = max(hx, 1.35 * max(gal.rvir_kpc, 20.0) / rc.unit_kpc)
        lo, hi = np.array([-hx, -hx, -hz]), np.array([hx, hx, hz])
        box = pv.Box(
            bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        ).triangulate()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(box)
        mapper.ScalarVisibilityOff()
        # The shader needs vertexMC to be the true galaxy-frame coordinate;
        # VTK otherwise shifts/scales vertex data for precision on its own.
        mapper.SetVBOShiftScaleMethod(0)  # DISABLE_SHIFT_SCALE
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.PickableOff()
        self._pl.add_actor(actor, reset_camera=False, render=False)
        prop = actor.GetProperty()
        prop.LightingOff()
        prop.FrontfaceCullingOn()  # draw the far faces: works from inside too
        prop.SetOpacity(0.999)  # translucent pass: blend over the sky
        for name, t in tex.items():
            prop.SetTexture(name, t)
        m4 = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                m4.SetElement(i, j, float(user_matrix[i, j]))
        actor.SetUserMatrix(m4)

        sp = actor.GetShaderProperty()
        sp.AddVertexShaderReplacement(
            "//VTK::PositionVC::Dec",
            True,
            "//VTK::PositionVC::Dec\nout vec3 posMC;\n",
            False,
        )
        sp.AddVertexShaderReplacement(
            "//VTK::PositionVC::Impl",
            True,
            "//VTK::PositionVC::Impl\nposMC = vertexMC.xyz;\n",
            False,
        )
        from visage.hd.gpu_gas import GLSL_IMPL as gas_glsl

        # No halo (a group's satellites): no gas code, whose uniforms would
        # otherwise go undeclared.
        dec = _DEC
        impl = _IMPL.replace(
            "  //GAS::Impl", gas_glsl if gal is not None else ""
        )
        shared = bool(prep.get("shared"))
        if shared:
            impl = impl.replace(
                "vec3 rs = (1.0 - wLV) * REST(LV, uA, uB, lA, lB);",
                "vec3 rs = (1.0 - wLV) * restShared(LV, pm, lA, lB);",
            ).replace(
                "if (wLV > 0.0) rs += wLV * REST(LV + 1, uA, uB, lA, lB);",
                "if (wLV > 0.0) rs += wLV * restShared(LV + 1, pm, lA, lB);",
            )
        sp.AddFragmentShaderReplacement(
            "//VTK::PositionVC::Dec", True, dec, False
        )
        sp.AddFragmentShaderReplacement(
            "//VTK::Light::Impl", True, impl, False
        )
        # (after the samplers' declarations: the baked noise reads one)
        sp.AddFragmentShaderReplacement(
            "//VTK::Picking::Dec",
            True,
            "//VTK::Picking::Dec\n"
            + _noise_glsl()
            + (_bank_glsl() if shared else ""),
            False,
        )

        u = sp.GetFragmentCustomUniforms()
        f = u.SetUniformf
        f("uIsDisk", 1.0 if disk else 0.0)
        from visage.hd.model import GAS

        ion_rgb = (1 - GAS["ion_blue"]) * np.asarray(rc.hii_rgb) + GAS[
            "ion_blue"
        ] * np.asarray(rc.young_rgb)
        u.SetUniform3f("uIonRGB", [float(v) for v in ion_rgb])
        f("uIonH", float(GAS["ion_h"]))
        f("uDiscGas", 0.0)
        f("uMapHalf", float(map_half))
        f("uMapN", float(map_n))
        f("uPtsN", float(npts))
        if shared:
            f("uDcN", float(SHARED_DC_N))
            f("uBankN", float(BANK_N))
            off = np.random.default_rng(rc.seed).uniform(
                0, 1, (len(SPECIES), 2)
            )
            for s in range(len(SPECIES)):
                u.SetUniform2f(f"uBankOff{s}", [float(v) for v in off[s]])
        f("uHz", float(rc.hz))
        from visage.hd.model import THICK

        f("uThick", float(rc.thick_frac))
        f("uHzThick", float(THICK["height"] * rc.hz))
        from visage.hd.model import dust_height

        f("uDustH", dust_height(rc))
        # (Young stars: a thin layer in a spiral, the whole thick disc of a
        # dwarf irregular.)
        f(
            "uHzYoung",
            float(0.8 * rc.hz if rc.arm_class == "irregular" else 0.06),
        )
        f("uBulgeA", float(rc.bulge_a))
        f("uBulgeQ", float(rc.bulge_q))
        f("uLBulge", float(rc.l_bulge if disk else 0.0))
        f("uBarLen", float(rc.bar_len if disk else 0.0))
        f("uBarAxis", float(rc.bar_axis))
        u.SetUniform2f("uBarOff", [float(v) for v in rc.bar_off])
        # The dust lanes' sheet: the disc plane, tilted by lane_tilt about
        # an in-plane axis at lane_pa (a disturbed lenticular).
        t, a = np.deg2rad(rc.lane_tilt), np.deg2rad(rc.lane_pa)
        e1 = np.array([np.cos(a), np.sin(a), 0.0])
        nrm = np.array(
            [np.sin(a) * np.sin(t), -np.cos(a) * np.sin(t), np.cos(t)]
        )
        u.SetUniform3f("uLaneN", [float(v) for v in nrm])
        u.SetUniform3f("uLaneE1", [float(v) for v in e1])
        u.SetUniform3f("uLaneE2", [float(v) for v in np.cross(nrm, e1)])
        f("uLBar", float(rc.l_bar))
        f("uLPseudo", float(rc.l_pseudo if disk else 0.0))
        f("uPseudoA", float(rc.pseudo_a))
        f("uPseudoQ", float(rc.pseudo_q))
        f("uPeanut", float(rc.peanut if disk else 0.0))
        u.SetUniform3f("uIclRGB", [float(v) for v in rc.icl_rgb])
        u.SetUniform3f(
            "uOldRGB", [float(v) for v in rc.old_in_rgb or rc.old_rgb]
        )
        u.SetUniform3f(
            "uOldOutRGB", [float(v) for v in rc.old_out_rgb or rc.old_rgb]
        )
        f("uGradR", float(rc.grad_r))
        u.SetUniform3f("uBulgeRGB", [float(v) for v in rc.bulge_rgb])
        u.SetUniform3f("uYoungRGB", [float(v) for v in rc.young_rgb])
        u.SetUniform3f("uEllAxes", [float(v) for v in rc.axes])
        f("uEnvA", float(rc.env_a))
        f("uCoreFrac", float(rc.core_frac))
        f("uDustLane", float(0.0 if disk else rc.dust_lane))
        from visage.hd.gpu_gas import _std
        from visage.hd.model import ELL_DUST

        f("uLaneR", float(ELL_DUST["lane_r"]))
        f("uLaneH", float(ELL_DUST["lane_h"]))
        f("uDustFil", float(ELL_DUST["fil"]))
        f("uFilR", float(ELL_DUST["fil_r"]))
        f("uFilSize", float(ELL_DUST["fil_size"]))
        f("uEllFbmStd", float(_std("fbm2")))
        f("uLIcl", float(rc.l_icl))
        f("uIclA", float(rc.icl_a))
        f("uZCut", float(7 * max(rc.hz, 0.06)))
        f(
            "uRCore",
            float(
                max(
                    8 * rc.bulge_a * _env_reach(),
                    1.3 * rc.bar_len,
                    0.5,
                )
                if disk
                else 3.0 * E
            ),
        )
        f("uDtCore", 0.004 if disk else 0.01)
        f("uBulgeEnv", float(BULGE_SOFT["envelope"]))
        f("uBulgeEnvK", float(BULGE_SOFT["env_scale"]))
        f("uBarFade", float(BULGE_SOFT["bar_fade"]))
        f("uIclR", float(min(4.0 * rc.icl_a, 1.75 * max(hx, hz))))
        f("uNLevels", float(len(grid) if grid else 0))
        f("uFpMax", FP_MAX)
        f("uPixAng", 1e-3)
        for L in range(N_LEVELS):
            g = (grid or [])[L] if L < len(grid or []) else None
            g = g or {
                "lo": np.zeros(3),
                "n": np.ones(3),
                "cell": 1.0,
                "base": 0,
            }
            u.SetUniform3f(f"uGridLo{L}", [float(v) for v in g["lo"]])
            u.SetUniform3f(f"uGridN{L}", [float(v) for v in g["n"]])
            f(f"uGridCell{L}", float(g["cell"]))
            f(f"uIdxBase{L}", float(g["base"]))
        u.SetUniformi("uIdxW", _IDX_W)
        u.SetUniformi("uEntW", _ENT_W)
        # What the volume holds, and where: stars (debris), gas (a
        # jellyfish tail), or both.
        self._atlas = (prep.get("star_atlas"), prep.get("gas_atlas"))
        f("uStarAtlas", 1.0 if self._atlas[0] is not None else 0.0)
        f("uGasAtlas", 1.0 if self._atlas[1] is not None else 0.0)
        self._atlas_box(False, u)
        f("uAtlasHalf", float(atlas_half))
        f("uAtlasN", float(atlas_n))
        f("uAtlasNx", float(atlas_nx))
        u.SetUniform2f(
            "uAtlasSize", [float(atlas_size[0]), float(atlas_size[1])]
        )
        u.SetUniform3f("uDustK", [float(v) for v in rc.dust_k])
        u.SetUniform3f("uColGain", [float(v) for v in rc.col_gain])
        f("uWhite", float(white) * DEEP["white"])
        f("uWhite0", float(white))
        f("uPtsGain", 1.0)  # star sources on (component views switch it)
        f("uQ", DEEP["q"])
        f("uShoulder", float(SHOULDER))
        f("uSat", 1.05)
        f("uLNuc", float(rc.l_nucleus))
        f("uNucSig", float(rc.nucleus_sigma))
        f("uAgn", float(rc.agn))
        f("uPixProto", float(px_proto))
        f("uFrameProto", float(self.frame_proto))
        f("uMaxSteps", 1500.0)
        u.SetUniform3f("uBoxLo", [float(v) for v in lo])
        u.SetUniform3f("uBoxHi", [float(v) for v in hi])
        u.SetUniform3f("uCam", [0.0, 0.0, 10.0])
        self._icl_uniforms(u, rc, gal if icl else None)
        from visage.hd.gpu_gas import GasSpec

        self.gas = GasSpec(gal, rc) if gal is not None else None
        if self.gas is not None:
            self.gas.set_uniforms(u, on=gas is not None and gas is not False)
        else:
            u.SetUniformf("uGasOn", 0.0)
        self.actor, self._uni = actor, u
        self.box_half = (hx, hz)
        # Point-like stars: the elliptical's field stars and globulars, and
        # the ICL's stripped stars.
        parts = []
        if sprinkle:
            parts.append(_dots(sprinkle, px_proto, white))
        if gal is not None and gal.ics > 0:
            parts.append(icl_stars(gal, rc, px_proto))
        if parts:
            colour = np.vstack([p[2] for p in parts])
            self.sprinkle_actor = self._add_sprinkle(
                np.vstack([p[0] for p in parts]),
                np.concatenate([p[1] for p in parts]),
                colour,
                user_matrix,
            )
        # A jellyfish's thin gas strands: dots too, shown with Gas.
        if gas_sprinkle:
            self.gas_sprinkle_actor = self._add_sprinkle(
                *_dots(gas_sprinkle, px_proto, white), user_matrix
            )
            self.gas_sprinkle_actor.SetVisibility(
                gas is not None and gas is not False
            )
        return actor

    def _add_sprinkle(self, pos, radius, colour, user_matrix):
        """Point-like stars as additive gaussian splats (display colours)."""
        import pyvista as pv
        import vtk

        cloud = pv.PolyData(pos.astype(np.float64))
        cloud["rgb"] = np.clip(colour, 0.0, 1.0).astype(np.float32)
        cloud["radius"] = radius.astype(np.float32)
        a = self._pl.add_mesh(
            cloud,
            scalars="rgb",
            rgb=True,
            style="points_gaussian",
            emissive=True,
            show_scalar_bar=False,
            render=False,
            reset_camera=False,
            pickable=False,
        )
        a.mapper.SetScaleArray("radius")
        a.mapper.SetScaleFactor(1.0)
        m4 = vtk.vtkMatrix4x4()
        for i in range(4):
            for j in range(4):
                m4.SetElement(i, j, float(user_matrix[i, j]))
        a.SetUserMatrix(m4)
        return a

    def _icl_uniforms(self, u, rc, gal):
        ics = getattr(gal, "ics", 0.0) if gal is not None else 0.0
        if ics > 0:
            f = float(np.clip((np.log10(ics) - 9.0) / 3.0, 0.0, 1.0))
            opacity = 0.025 + 0.1 * f
        else:
            opacity = 0.0
        from visage.hd.model import ICL_LOOK

        opacity *= ICL_LOOK["glow"]
        if ICL_LOOK["mass"] > 0 and ics > 0:
            opacity *= float(
                np.clip((ics / 1e11) ** ICL_LOOK["mass"], 0.3, 3.0)
            )
        r_in = icl_extent(rc)  # model units (as unit_kpc cancels)
        rng = np.random.default_rng(rc.seed + 11)
        u.SetUniformf("uIclOpacity", float(opacity))
        u.SetUniformf("uIclRin", float(r_in))
        # The glow's central hole stays the galaxy's size (the galaxy fills
        # it), however far into the halo the glow reaches.
        u.SetUniformf("uIclHole", float(0.35 * 1.2 * rc.extent))
        u.SetUniformf("uIclAng", float(rng.uniform(0, np.pi)))

    def set_gas(self, on: bool) -> None:
        if self._uni is not None:
            # (The disc's own HI and H2 for any galaxy; the halo gas only
            # for one that draws it.)
            self._uni.SetUniformf("uDiscGas", 1.0 if on else 0.0)
            self._atlas_box(on)
        if self._uni is not None and self.gas is not None:
            self._uni.SetUniformf("uGasOn", 1.0 if on else 0.0)
        a = getattr(self, "gas_sprinkle_actor", None)
        if a is not None:
            a.SetVisibility(bool(on))

    def _atlas_box(self, gas_on: bool, u=None) -> None:
        """Rays march the volume only through the box its lit part fills
        (with Gas, the gas's too); none lit, not at all."""
        u = self._uni if u is None else u
        star, gas = getattr(self, "_atlas", (None, None))
        boxes = [b for b in (star, gas if gas_on else None) if b is not None]
        lo, hi = np.zeros(3), np.zeros(3)
        if boxes:
            lo = np.min([b[0] for b in boxes], axis=0)
            hi = np.max([b[1] for b in boxes], axis=0)
        u.SetUniformf("uHasAtlas", 1.0 if boxes else 0.0)
        u.SetUniform3f("uAtlasLo", [float(v) for v in lo])
        u.SetUniform3f("uAtlasHi", [float(v) for v in hi])

    def set_view_half(self, half_kpc: float) -> None:
        """How much of the halo is in view (kpc half-width): the hot gas
        switches to its log stretch on halo-wide views."""
        if self._uni is None or self.gas is None:
            return
        self._uni.SetUniformf(
            "uHotLog", 1.0 if half_kpc > 0.5 * self.gas.rvir else 0.0
        )

    def set_pixel(self, fp_model: float) -> None:
        """Keep the star splats about a pixel across (`fp_model`: one
        screen pixel at the galaxy, model units) rather than a fixed size
        that balloons as the camera closes in."""
        proto = self.frame_proto / 1024.0
        for a in (
            getattr(self, "sprinkle_actor", None),
            getattr(self, "gas_sprinkle_actor", None),
        ):
            if a is not None:
                a.mapper.SetScaleFactor(
                    float(min(1.0, 1.5 * fp_model / proto))
                )

    def set_white(self, white: float) -> None:
        """Tone-map white level (see `layer.Exposure`)."""
        if self._uni is not None:
            self._uni.SetUniformf("uWhite", float(white) * DEEP["white"])

    def set_camera(
        self, cam_model: np.ndarray, pix_ang: float | None = None
    ) -> None:
        """Camera position in the galaxy frame (model units) and the angle
        one screen pixel subtends (radians)."""
        if self._uni is not None:
            self._uni.SetUniform3f("uCam", [float(v) for v in cam_model])
            if pix_ang is not None:
                self._uni.SetUniformf("uPixAng", float(pix_ang))

    def clear(self) -> None:
        for a in (
            self.actor,
            getattr(self, "sprinkle_actor", None),
            getattr(self, "gas_sprinkle_actor", None),
        ):
            if a is not None:
                self._pl.remove_actor(a, render=False)
        self.actor = None
        self.sprinkle_actor = None
        self.gas_sprinkle_actor = None
        self._uni = None


__all__ = ["BULGE_RGB", "GPUGalaxy", "float_texture"]
