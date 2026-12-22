from __future__ import annotations

from typing import Literal

import numpy as np
import pyvista as pv

from visage.io.galaxy_reader import GalaxySnapshot
from visage.scene import disc_sprites
from visage.scene.redraw import Redraw, same_mask
from visage.utils.colormap import normalize_log, scalars_to_rgba
from visage.utils.sizing import galaxy_world_radii_rvir, glow_crowding

# Emissive galaxies: the splats add light instead of alpha-blending toward
# grey.  It is a property of the point-gaussian mapper, so it applies to
# the galaxy actors alone — the haloes are not touched by it.
#
# There is no renderer-wide tone-mapping pass to go with it (that would
# lift the haloes too).  The roll-off is done here instead: an asinh
# stretch of each galaxy's brightness, the same shaping the photometry
# stack uses, so faint galaxies lift and bright ones compress rather than
# clipping.  `_GLOW_KNEE` sets how hard that curve bends.
_GLOW_KNEE = 2.0

# Default glow level, in the units of the Structure panel's slider.
_DEFAULT_GLOW_STRENGTH = 1.4

# Splat profile for emissive galaxies: a flat-topped disc with a soft edge
# (about 0.7 of the splat radius across), on a faint glow of the full
# width.  VTK's default gaussian falls off from the centre outward, so every
# galaxy reads as a fuzzy blob and neighbours in a group run together; the
# disc gives each galaxy a defined edge at the same peak brightness, and the
# faint wing keeps a glow around it.  ``d2`` is the squared distance from
# the splat centre in units of its radius (the splat is drawn out to 3).
_SPLAT_SHADER = (
    "//VTK::Color::Impl\n"
    "  float d2 = dot(offsetVCVSOutput.xy, offsetVCVSOutput.xy);\n"
    "  opacity = opacity * (exp(-pow(2.0 * d2, 2.0)) + 0.12 * exp(-0.5 * d2));\n"
)

# Crowding.  A single galaxy's glow is already close to full brightness,
# so where several overlap on screen (a cluster core, seen through dozens
# of members) the sum clips to a flat white blob.  Each galaxy is dimmed by
# how many glows typically stack up on it (`glow_crowding`, worked out by
# the loader with the snapshot): a galaxy carrying N of them is scaled by
# (N / _CROWD_FREE) ** -_CROWD_POWER.  Up to _CROWD_FREE overlapping glows
# (isolated galaxies and pairs) are left as they are.  At a power of 1 the piled-up light would be held at
# that level; below 1 a dense region still reads brighter than a sparse
# one, without clipping.
GREYED = 0.22  # brightness of galaxies outside a greyed region
_CROWD_FREE = 1.5
_CROWD_POWER = 0.7

# Gas shares.  Each gas layer's brightness comes from its own mass range,
# so a trace component (a cluster central's CGM, a few 1e-5 of its hot
# gas) would glow as brightly as the main one, and red, green and blue
# together read as white.  Each gas layer is also scaled by its mass over
# the galaxy's largest gas component, to `_SHARE_POWER`, never below
# `_SHARE_FLOOR`: the main component keeps its brightness.
_SHARE_POWER = 0.15

# Level of detail (dilution following the camera): a galaxy drawn with
# chance p has its glow's radius times p^-_LOD_GROW, to cover the ones it
# stands for.
_LOD_GROW = 0.4

_SHARE_FLOOR = 0.65


def _gas_share(snap: GalaxySnapshot, mass: np.ndarray) -> np.ndarray:
    """Brightness factor of a gas layer of `mass`, per galaxy."""
    top = np.maximum(snap.cold_gas, snap.hot_gas)
    if snap.cgm_gas.size == snap.count:
        top = np.maximum(top, snap.cgm_gas)
    share = np.clip(np.maximum(mass, 1.0) / np.maximum(top, 1.0), 0.0, 1.0)
    return np.maximum(share**_SHARE_POWER, _SHARE_FLOOR)


ColorMode = Literal[
    "stellar_mass",
    "ssfr",
    "sfr",
    "cold_gas",
    "bulge_mass",
    "bt",
    "bh_mass",
    "ics_mass",
    "age",
    "type",
    "structure",
    # Gas / outflows
    "cgm_gas",
    "h1_gas",
    "h2_gas",
    "hot_gas",
    "ejected_mass",
    "outflow_rate",
    "mass_loading",
    "cooling",
    "heating",
    # Structural
    "disk_radius",
    "bulge_radius",
    "merger_bulge_mass",
    "merger_bulge_radius",
    "instability_bulge_mass",
    "instability_bulge_radius",
    # SFR components
    "sfr_bulge",
    "sfr_disk",
    "sfr_bulge_z",
    "sfr_disk_z",
    # Metals
    "metals_stellar_mass",
    "metals_bulge_mass",
    "metals_cold_gas",
    "metals_hot_gas",
    "metals_cgm_gas",
    "metals_ejected_mass",
    "metals_ics",
    # LightSAGE photometry: a false-colour stack of the filters in
    # self._sed_bands (see set_sed_bands / _render_sed_stack).
    "sedstack",
]

# Rest-frame colours (SAGE26's magnitudes): (blue band, red band).
COLOUR_INDICES = {
    "colour_gr": ("sdss_g", "sdss_r"),
    "colour_ur": ("sdss_u", "sdss_r"),
}

_RANGES = {
    "stellar_mass": (8.0, 12.5),  # log10(Msun)
    # Rest-frame colours, mag: the blue cloud to the red sequence
    # (Strateva et al. 2001; Baldry et al. 2004).
    "colour_gr": (0.0, 0.9),
    "colour_ur": (0.8, 2.8),
    "bulge_mass": (7.0, 12.0),  # log10(Msun)
    "cold_gas": (7.0, 11.5),  # log10(Msun)
    "sfr": (-3.0, 2.0),  # log10(Msun/yr)
    "ssfr": (-14.0, -8.0),  # log10(yr^-1)
    "bh_mass": (4.0, 10.0),  # log10(Msun)
    "ics_mass": (6.0, 12.0),  # log10(Msun)
    "bt": (0.0, 1.0),  # linear ratio
    "age": (0.0, 14.0),  # Gyr (linear)
    # Gas / outflows
    "cgm_gas": (7.0, 12.0),  # log10(Msun)
    "h1_gas": (7.0, 12.0),  # log10(Msun)
    "h2_gas": (6.0, 11.0),  # log10(Msun)
    "hot_gas": (7.0, 12.0),  # log10(Msun)
    "ejected_mass": (7.0, 12.0),  # log10(Msun)
    "outflow_rate": (-6.0, 3.0),  # log10(Msun/yr)
    "mass_loading": (-2.0, 3.0),  # log10(dimensionless)
    "cooling": (34.0, 44.0),  # log10 erg/s (stored as such)
    "heating": (34.0, 44.0),  # log10 erg/s (stored as such)
    # Structural
    "disk_radius": (-4.0, 0.0),  # log10(Mpc/h)
    "bulge_radius": (-4.0, 0.0),  # log10(Mpc/h)
    "merger_bulge_mass": (6.0, 12.0),  # log10(Msun)
    "merger_bulge_radius": (-4.0, 0.0),  # log10(Mpc/h)
    "instability_bulge_mass": (6.0, 12.0),  # log10(Msun)
    "instability_bulge_radius": (-4.0, 0.0),  # log10(Mpc/h)
    # SFR components
    "sfr_bulge": (-6.0, 3.0),  # log10(Msun/yr)
    "sfr_disk": (-6.0, 3.0),  # log10(Msun/yr)
    "sfr_bulge_z": (-6.0, 0.0),  # log10(dimensionless)
    "sfr_disk_z": (-6.0, 0.0),  # log10(dimensionless)
    # Metals
    "metals_stellar_mass": (-2.0, 10.0),  # log10(Msun)
    "metals_bulge_mass": (-2.0, 10.0),  # log10(Msun)
    "metals_cold_gas": (-2.0, 10.0),  # log10(Msun)
    "metals_hot_gas": (-2.0, 10.0),  # log10(Msun)
    "metals_cgm_gas": (-2.0, 10.0),  # log10(Msun)
    "metals_ejected_mass": (-2.0, 10.0),  # log10(Msun)
    "metals_ics": (-2.0, 10.0),  # log10(Msun)
}

# Simple log10-normalized fields: mode → (snap attr, floor before log10)
_LOG_FIELDS: dict[str, tuple[str, float]] = {
    "cgm_gas": ("cgm_gas", 1.0),
    "h1_gas": ("h1_gas", 1.0),
    "h2_gas": ("h2_mass", 1.0),
    "hot_gas": ("hot_gas", 1.0),
    "ejected_mass": ("ejected_mass", 1.0),
    "merger_bulge_mass": ("merger_bulge_mass", 1.0),
    "instability_bulge_mass": ("instability_bulge_mass", 1.0),
    "metals_stellar_mass": ("metals_stellar_mass", 1.0),
    "metals_bulge_mass": ("metals_bulge_mass", 1.0),
    "metals_cold_gas": ("metals_cold_gas", 1.0),
    "metals_hot_gas": ("metals_hot_gas", 1.0),
    "metals_cgm_gas": ("metals_cgm_gas", 1.0),
    "metals_ejected_mass": ("metals_ejected_mass", 1.0),
    "metals_ics": ("metals_ics", 1.0),
    "outflow_rate": ("outflow_rate", 1e-6),
    "mass_loading": ("mass_loading", 1e-6),
    "sfr_bulge": ("sfr_bulge", 1e-6),
    "sfr_disk": ("sfr_disk", 1e-6),
    "sfr_bulge_z": ("sfr_bulge_z", 1e-6),
    "sfr_disk_z": ("sfr_disk_z", 1e-6),
    "disk_radius": ("disk_radius", 1e-6),
    "bulge_radius": ("bulge_radius", 1e-6),
    "merger_bulge_radius": ("merger_bulge_radius", 1e-6),
    "instability_bulge_radius": ("instability_bulge_radius", 1e-6),
}

_CENTRAL_CMAP = "Blues"
_SATELLITE_CMAP = "Reds"

# Structure-mode component hues.  Each component keeps one hue and its mass
# drives brightness (and size), so more mass always means more light.  The
# matplotlib sequential maps run light→dark, which under additive emission
# made the most massive hot atmospheres the dimmest thing on screen.
_HOT_RGB = (255, 85, 55)
_CGM_RGB = (110, 220, 130)
_COLD_RGB = (70, 140, 255)
_BULGE_RGB = (255, 175, 60)

# log10(Msun) ranges for the structure layers.  Hot atmospheres in groups
# and clusters reach 1e13-1e14, so that range runs well past the others.
_HOT_RANGE = (7.0, 14.0)
_CGM_RANGE = (7.0, 11.5)
_COLD_RANGE = (7.0, 11.5)


class GalaxyLayer(Redraw):
    """Manages the galaxy point-cloud actor(s) inside a PyVista Plotter."""

    def __init__(
        self,
        plotter: pv.Plotter,
        color_mode: ColorMode = "structure",
        colormap: str = "plasma",
        opacity: float = 1.0,
        visible: bool = True,
    ) -> None:
        self._pl = plotter
        self._color_mode: ColorMode = color_mode
        self._colormap = colormap
        self._opacity = opacity
        self._visible = visible
        self._actors: list = []
        # (actor, floor, multiplier) for every actor whose opacity is an
        # actor property, so the opacity slider can change it in place
        # instead of rebuilding the geometry.
        self._opacity_terms: list[tuple] = []
        # The photometry stack bakes opacity into per-point alpha, so it
        # can only follow the slider through a redraw.
        self._opacity_baked = False
        # Emissive (additive) splats are the default look: overlapping
        # galaxies add light instead of alpha-blending toward grey.  The
        # haloes stay alpha-blended — they are a scaffold, not a source.
        self._emissive = True
        # Multiplies how much light the emissive layers put out.
        self._glow_strength = _DEFAULT_GLOW_STRENGTH
        self._cloud: pv.PolyData | None = None  # persistent geometry
        self._render_params: tuple = ()  # tracks need-to-rebuild
        # Per-galaxy glow dimming for the galaxies being drawn (see
        # `glow_crowding`), and the inputs it was computed from.
        self._dim: np.ndarray | None = None
        self._dim_snap: GalaxySnapshot | None = None
        self._dim_key: tuple | None = None
        self._dim_cached: np.ndarray | None = None
        self._snapshot: GalaxySnapshot | None = None
        self._thin: dict = {"frac": 1.0}  # dilution's cache
        # (key, drawn galaxies) worked out ahead by prepare_sample.
        self._prepared: tuple | None = None
        self._focus_mask: np.ndarray | None = None
        self._filter_mask: np.ndarray | None = None
        self._offset: np.ndarray = np.zeros(3, dtype=np.float32)
        # ── Lightcone extensions (both no-ops in normal box Explore mode) ──
        # World-radius multiplier: galaxies are Rvir-sized splats, sub-pixel
        # across a ~575 Mpc/h lightcone, so the lightcone layer scales them up.
        self._radius_scale: float = 1.0
        # Lightcone redshift/time cut: a keep-mask (True = shown).  The slider
        # sets it to remove part of the cone (e.g. a near-side redshift cut).
        # Composed (AND) with the focus/filter masks; None = no cut.
        self._slice_mask: np.ndarray | None = None
        # Always render the disk/bulge inner stellar layers (normally focus-only)
        # — the lightcone enables these so galaxies look more defined.
        self._show_inner_layers: bool = False
        # Disc shapes and dust glow, for runs that have them.
        self._outside: np.ndarray | None = None
        self._disc_shapes: bool = False
        self._dust_glow: bool = False
        self._spin_cache: dict = {}
        self._disc_actors: list = []
        self._view_tag = None
        # Synthetic-photometry stack (lightcone SED): the ordered list of
        # sed_mags keys the "sedstack" colour mode composites into a false-
        # colour image (each band tinted its representative colour, summed).
        self._sed_bands: list[str] = []

    # False-colour composite tuning (see _compute_sed_stack_rgb):
    #   _SED_GAMMA      — power applied to each band's median-balanced flux to
    #                     exaggerate the small real SED-shape ratios into
    #                     visible hue differences.
    #   _SED_SATURATION — how far to push the per-galaxy colour away from grey.
    #   _SED_FLOOR      — minimum brightness for any galaxy that has light, so
    #                     the faint end stays visible instead of being crushed
    #                     away (every galaxy with flux renders).
    _SED_GAMMA = 2.5
    _SED_SATURATION = 2.0
    _SED_FLOOR = 0.18

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def glow_strength(self) -> float:
        return self._glow_strength

    @glow_strength.setter
    def glow_strength(self, value: float) -> None:
        value = max(0.05, float(value))
        if value == self._glow_strength:
            return
        self._glow_strength = value
        # Emissive brightness lives in the colours, so this needs a rebuild.
        if self._snapshot is not None and self._emissive:
            self._redraw()

    @property
    def emissive(self) -> bool:
        return self._emissive

    @emissive.setter
    def emissive(self, value: bool) -> None:
        value = bool(value)
        if value == self._emissive:
            return
        self._emissive = value
        if self._snapshot is not None:
            self._redraw()

    @property
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = float(value)
        if self._snapshot is None:
            return
        if self._opacity_baked or self._emissive or not self._opacity_terms:
            self._redraw()
            return
        # Cheap path: opacity is just an actor property, so there is no
        # reason to rebuild point clouds while the slider is dragged.
        for actor, floor, mul in self._opacity_terms:
            actor.prop.opacity = max(floor, self._opacity * mul)

    @property
    def color_mode(self) -> ColorMode:
        return self._color_mode

    @color_mode.setter
    def color_mode(self, value: ColorMode) -> None:
        if value == self._color_mode:
            return
        self._color_mode = value
        if self._snapshot is not None:
            self._redraw()

    @property
    def colormap(self) -> str:
        return self._colormap

    @colormap.setter
    def colormap(self, value: str) -> None:
        if value == self._colormap:
            return
        self._colormap = value
        if self._snapshot is not None:
            self._redraw()

    def set_offset(self, offset: np.ndarray) -> None:
        self._offset = np.asarray(offset, dtype=np.float32)
        if self._snapshot is not None:
            self._redraw()

    def update(self, snapshot: GalaxySnapshot) -> None:
        self._snapshot = snapshot
        self._redraw()

    def set_radius_scale(self, scale: float) -> None:
        """Multiply per-galaxy world radii (lightcone visibility). 1.0 = box."""
        self._radius_scale = max(float(scale), 1e-6)
        if self._snapshot is not None:
            self._redraw()

    def set_slice_mask(self, mask: np.ndarray | None) -> None:
        """Lightcone redshift/time cut: keep only galaxies where mask is True
        (removes the rest from the render).  None disables the cut."""
        self._slice_mask = mask
        if self._snapshot is not None:
            self._redraw()

    def set_sed_bands(self, bands: list[str]) -> None:
        """Set the ordered sed_mags keys composited by the 'sedstack' colour
        mode (a false-colour stack of one or more filters)."""
        self._sed_bands = list(bands)
        if self._snapshot is not None:
            self._redraw()

    def set_disc_shapes(self, on: bool) -> None:
        """Draw galaxies by their shapes, where the run has spins."""
        if self._disc_shapes != bool(on):
            self._disc_shapes = bool(on)
            self._redraw()

    def set_dust_glow(self, on: bool) -> None:
        """Add a glow of each galaxy's dust."""
        if self._dust_glow != bool(on):
            self._dust_glow = bool(on)
            self._redraw()

    def set_show_inner_layers(self, on: bool) -> None:
        """Always draw the disk/bulge inner stellar layers (otherwise only
        shown inside a focus region).  Used by the lightcone for more definition.
        """
        self._show_inner_layers = bool(on)
        if self._snapshot is not None:
            self._redraw()

    def set_mask(self, mask: np.ndarray | None) -> None:
        """Backwards-compatible: sets the focus mask."""
        self.set_focus_mask(mask)

    def set_focus_mask(self, mask: np.ndarray | None) -> None:
        """Spatial focus mask (from sphere/box zoom). None = no focus."""
        same = same_mask(mask, self._focus_mask)
        self._focus_mask = mask
        if same:
            return
        if self._snapshot is not None:
            self._redraw()

    def set_outside(self, inside: np.ndarray | None) -> None:
        """Dim the galaxies where `inside` is False; None dims none."""
        self._outside = inside

    def set_filter_mask(self, mask: np.ndarray | None) -> None:
        """Property filter mask (from Filters tab). None = no filtering."""
        same = same_mask(mask, self._filter_mask)
        self._filter_mask = mask
        if same:
            return
        if self._snapshot is not None:
            self._redraw()

    def _shown_mask(self) -> np.ndarray | None:
        # AND together focus + filter + slice (lightcone cut) keep-masks.
        masks = [
            m
            for m in (self._focus_mask, self._filter_mask, self._slice_mask)
            if m is not None
        ]
        if not masks:
            return None
        n = len(masks[0])
        if any(len(m) != n for m in masks):
            # Masks are from different snapshots mid-transition; can't safely
            # combine them.  Return None so _redraw() shows everything until
            # they're refreshed for the new snapshot.
            return None
        out = masks[0].copy()
        for m in masks[1:]:
            out = out & m
        return out

    def prepare_sample(self) -> None:
        """Work out the sample for the current view and the galaxies it
        draws (numpy only, so it can run off the server's thread); the next
        redraw finds them ready."""
        snap = self._snapshot
        if snap is None:
            return
        mask = self._combined_mask()
        if mask is not None and len(mask) == snap.count:
            key = (id(snap), hash(np.packbits(mask).tobytes()))
            self._prepared = (key, self._subset(snap, mask))

    def _drawn_snapshot(self, snap, mask):
        """`snap` where `mask`, prepared ahead (prepare_sample) if it was."""
        prep, self._prepared = self._prepared, None
        if prep is not None:
            key = (id(snap), hash(np.packbits(mask).tobytes()))
            if prep[0] == key:
                return prep[1]
        return self._subset(snap, mask)

    def _combined_mask(self) -> np.ndarray | None:
        """What is drawn: the focus, filter and slice masks, then (with
        dilution on and too many points) a random sample of those."""
        from visage.scene.dilution import DILUTION

        base = self._shown_mask()
        snap = self._snapshot
        if snap is None or not DILUTION.active:
            self._thin["frac"] = 1.0
            return base
        if base is not None and len(base) != snap.count:
            return base
        mask, frac = DILUTION.thin(
            self._thin,
            snap,
            base,
            getattr(snap, "galaxy_id", None),
            positions=(
                snap.positions + self._offset
                if DILUTION.camera is not None
                else None
            ),
        )
        self._thin["frac"] = frac
        return mask

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _layer_weight(self, floor: float, mul: float) -> float:
        """How strongly a layer contributes, from the opacity setting."""
        weight = max(floor, self._opacity * mul)
        if self._emissive:
            weight *= self._glow_strength
        return weight

    def _layer_alpha(self, floor: float, mul: float) -> float:
        """Actor opacity for a layer.

        Emissive splats are scaled by the actor's opacity before being
        added, so a layer at 0.15-0.5 alpha comes out clamped and dim.  In
        that mode the actor stays fully opaque and the layer's weighting
        is carried by the colour instead (see `_rgba`).
        """
        if self._emissive:
            return 1.0
        return self._layer_weight(floor, mul)

    def _rgba(self, scalars: np.ndarray, cmap: str, weight=1.0) -> np.ndarray:
        """Splat colours, asinh-shaped when the splats are emissive.

        The curve goes on the scalar, before the colormap lookup — not on
        the colour that comes out of it.  A sequential colormap already
        carries brightness, so scaling its output would count the value
        twice and darken everything instead of shaping the roll-off.

        ``weight`` is one number for the layer or one per point.
        """
        v = np.clip(np.asarray(scalars, dtype=np.float32), 0.0, 1.0)
        if not self._emissive:
            return scalars_to_rgba(v, cmap)
        v = np.arcsinh(_GLOW_KNEE * v) / np.arcsinh(_GLOW_KNEE)
        rgba = scalars_to_rgba(v, cmap).copy()
        w = np.asarray(weight, dtype=np.float32).reshape(-1, 1)
        rgba[:, :3] = np.clip(rgba[:, :3] * w, 0.0, 255.0).astype(np.uint8)
        return rgba

    def _hue_rgba(
        self,
        scalars: np.ndarray,
        rgb: tuple[int, int, int],
        weight=1.0,
        floor: float = 0.3,
    ) -> np.ndarray:
        """Single-hue splat colours whose brightness rises with the scalar.

        Brightness runs from `floor` (scalar 0) to full (scalar 1), with the
        same asinh shaping and layer weighting as `_rgba` when emissive.
        ``weight`` is one number for the layer or one per point.
        """
        v = np.clip(np.asarray(scalars, dtype=np.float32), 0.0, 1.0)
        if self._emissive:
            v = np.arcsinh(_GLOW_KNEE * v) / np.arcsinh(_GLOW_KNEE)
        else:
            weight = 1.0
        bright = (floor + (1.0 - floor) * v) * np.asarray(
            weight, dtype=np.float32
        )
        rgba = np.full((len(v), 4), 255, dtype=np.uint8)
        rgba[:, :3] = np.clip(
            bright[:, None] * np.asarray(rgb, dtype=np.float32), 0.0, 255.0
        ).astype(np.uint8)
        return rgba

    def _clear_actors(self) -> None:
        for actor in self._actors:
            self._pl.remove_actor(actor, render=False)
        self._actors.clear()
        self._disc_actors = []
        self._opacity_terms.clear()
        self._opacity_baked = False

    def _track_opacity(self, actor, floor: float, mul: float) -> None:
        """Remember how this actor's opacity follows the slider."""
        self._opacity_terms.append((actor, float(floor), float(mul)))

    def _rebuild(self) -> None:
        snap = self._snapshot
        if snap is None or snap.count == 0:
            self._clear_actors()
            self._cloud = None
            return

        # Combined focus + filter + lightcone-slice keep-mask.  A lightcone
        # redshift/time cut removes galaxies here just like a property filter.
        mask = self._combined_mask()
        if mask is not None and len(mask) == snap.count:
            snap = self._drawn_snapshot(snap, mask)
            if snap.count == 0:
                self._clear_actors()
                self._cloud = None
                return

        radii = galaxy_world_radii_rvir(
            snap.rvir, snap.mvir, scale=self._radius_scale
        )
        chance = self._thin.get("frac", 1.0)
        if isinstance(chance, np.ndarray) and mask is not None:
            # A sample following the camera: each galaxy drawn covers the
            # area of the ones it stands for (point-cloud level of detail,
            # as Potree), so their light is kept without saturating.
            radii = radii * np.maximum(chance[mask], 1e-4) ** -_LOD_GROW
        eff_pos = snap.positions + self._offset

        # Every mode shares the same Structure composition (BH core, cold-gas
        # envelope, stellar particles, CGM/Hot outer envelope).  When the
        # mode isn't 'structure', we add ONE more outermost layer whose
        # colour comes from the active Colour-by + the galaxy colormap.
        self._clear_actors()
        self._cloud = None
        self._render_params = ()
        self._render_composition(snap, radii, eff_pos)

    def _render_composition(
        self,
        snap: GalaxySnapshot,
        radii: np.ndarray,
        eff_pos: np.ndarray,
    ) -> None:
        """The complete Explore galaxy render: the structure composition plus,
        for non-structure Colour-by modes, the outer property halo.  Shared by
        box Explore and the lightcone (dim full cone + bright shell) so both
        paths draw identical splats, layers and colormaps."""
        if self._color_mode == "sedstack":
            # Photometry is its own thing: a SINGLE Rvir-sized splat layer
            # painted with the false-colour filter/M-L stack — NOT the nested
            # structure composition. This is the "build an image from the
            # filters" view, so it deliberately skips the CGM/Hot/cold/BH
            # inner layers the other modes draw.
            rgb = self._compute_sed_stack_rgb(snap)
            if rgb is not None:
                self._render_sed_stack(eff_pos, rgb, radii)
            return
        self._dim = self._stack_dimming(snap, self._crowd_dimming(snap, radii))
        if self._outside is not None:
            shown = self._combined_mask()
            kept = self._outside if shown is None else self._outside[shown]
            if len(kept) == snap.count:
                base = 1.0 if self._dim is None else self._dim
                self._dim = base * np.where(kept, 1.0, GREYED)
        spins = (
            disc_sprites.read_spins(snap, self._spin_cache)
            if self._disc_shapes and self._color_mode == "structure"
            else None
        )
        if spins is None:
            self._render_structure(snap, radii, eff_pos)
        else:
            # The discs sit over the usual colours, turned down.
            full = self._opacity
            self._opacity = full * disc_sprites.UNDER_COLOURS
            self._render_structure(snap, radii, eff_pos)
            self._opacity = full
            self._render_discs(snap, radii, eff_pos, spins)
        if self._dust_glow:
            self._render_dust(snap, radii, eff_pos)
        if self._color_mode == "type":
            mass_colors = normalize_log(
                snap.stellar_mass, *_RANGES["stellar_mass"]
            )
            for tmask, cmap in [
                (snap.gal_type == 0, _CENTRAL_CMAP),
                (snap.gal_type > 0, _SATELLITE_CMAP),
            ]:
                if not np.any(tmask):
                    continue
                self._render_outer_property(
                    eff_pos[tmask],
                    mass_colors[tmask],
                    radii[tmask],
                    cmap,
                    self._dim_of(tmask),
                )
        elif self._color_mode != "structure":
            colors = self._compute_colors(snap)
            self._render_outer_property(
                eff_pos, colors, radii, self._colormap, self._dim
            )

    def _add_sprite(self, actor) -> None:
        if not self._visible:
            actor.SetVisibility(False)
        self._actors.append(actor)

    def _render_discs(self, snap, radii, pos, spins) -> None:
        """Each galaxy's stars and gas as tilted ellipses, gas at its real
        size against the stars, and a bulge core sized by B/T."""
        ds = disc_sprites
        stars = np.maximum(snap.stellar_mass, 1.0)
        bt = np.clip(snap.bulge_mass / stars, 0.0, 1.0)
        ssfr = (snap.sfr_disk + snap.sfr_bulge) / stars
        dim = 1.0 if self._dim is None else self._dim
        light = (
            ds.scaled(stars, *ds._MASS_RANGE) ** 0.6
            * dim
            * self._glow_strength
            * ds.DISC_LIGHT
        )
        size = np.maximum(radii * ds.DISC_SIZE, 0.02)
        gas_r = snap.extra.get("GasDiscHalfMassRadius")
        star_r = snap.extra.get("StellarDiscHalfMassRadius")
        disc = bt < ds.BULGE_ONLY
        made = []
        if gas_r is not None and star_r is not None:
            ratio = np.clip(gas_r / np.maximum(star_r, 1e-6), 1.0, 7.0)
            gas = disc & (gas_r > 0)
            if gas.any():
                made.append(
                    ds.discs(
                        self._pl,
                        pos[gas],
                        spins[gas],
                        (size * (0.35 + 0.2 * ratio))[gas],
                        (0.25 * light * np.ones(len(pos)))[gas],
                        ds.BLUE,
                    )
                )
        star_forming = ssfr > ds.STAR_FORMING
        for keep, colour in (
            (disc & star_forming, ds.BLUE),
            (disc & ~star_forming, ds.AMBER),
        ):
            if keep.any():
                made.append(
                    ds.discs(
                        self._pl,
                        pos[keep],
                        spins[keep],
                        size[keep],
                        (0.5 * light * np.ones(len(pos)))[keep],
                        colour,
                    )
                )
        ball = bt > 0.02
        if ball.any():
            self._add_sprite(
                ds.glow(
                    self._pl,
                    pos[ball],
                    (size * (0.25 + 0.55 * bt))[ball],
                    (0.22 * light * np.ones(len(pos)))[ball],
                    ds.CORE,
                    2.5,
                )
            )
        made += self._ellipticals(snap, pos, size, light, ~disc)
        for actor in made:
            self._add_sprite(actor)
        self._disc_actors = made
        self._watch_camera()

    def _ellipticals(self, snap, pos, size, light, keep) -> list:
        """Bulge-dominated galaxies tilted to their merger bulge's spin,
        flatter the more it rotates; none for a run without that spin."""
        ds = disc_sprites
        j = ds.read_spins(snap, self._spin_cache, "SpinClassicalBulge")
        sigma = snap.extra.get("VelDispMergerBulge")
        if j is None or sigma is None:
            return []
        rot = ds.rotation(j, snap.merger_bulge_radius, sigma)
        full = np.ones(len(pos))
        sizes = ds.bulge_sizes(snap.merger_bulge_radius, keep, size)
        made = []
        for near, flat, core, colour in (
            (
                rot >= ds.ROTATING,
                ds.FAST_FLAT,
                ds.FAST_CORE,
                ds.AMBER_ROTATING,
            ),
            (rot < ds.ROTATING, ds.SLOW_FLAT, ds.SLOW_CORE, ds.RED_SLOW),
        ):
            here = keep & near
            if here.any():
                made.append(
                    ds.discs(
                        self._pl,
                        pos[here],
                        j[here],
                        (sizes * ds.ELL_SIZE)[here],
                        (ds.ELL_LIGHT * light * full)[here],
                        colour,
                        flat=flat,
                        falloff=core,
                    )
                )
        return made

    def _render_dust(self, snap, radii, pos) -> None:
        """A glow of each galaxy's dust, of every reservoir."""
        ds = disc_sprites
        total = np.zeros(snap.count)
        for name in ("ColdDust", "HotDust", "CGMDust"):
            col = snap.extra.get(name)
            if col is not None:
                total = total + col
        have = total > 0
        if not have.any():
            return
        amount = ds.scaled(total[have] * 1e10, *ds._DUST_RANGE)
        dim = 1.0 if self._dim is None else self._dim
        self._add_sprite(
            ds.glow(
                self._pl,
                pos[have],
                radii[have] * (0.5 + 0.6 * amount),
                0.25 * amount**1.2 * (dim * np.ones(snap.count))[have],
                ds.DUST,
                0.9,
            )
        )

    def _watch_camera(self) -> None:
        """Keep the discs turned to the camera, frame by frame."""
        ren = self._pl.renderer
        if self._view_tag is None:
            self._view_tag = ren.AddObserver(
                "StartEvent",
                lambda *_: disc_sprites.set_view(
                    self._disc_actors, self._pl.camera
                ),
            )
        disc_sprites.set_view(self._disc_actors, self._pl.camera)

    def _crowd_dimming(
        self, snap: GalaxySnapshot, radii: np.ndarray
    ) -> np.ndarray | None:
        """Per-galaxy brightness factor that keeps overlapping glows from
        clipping to white (None when the splats are not emissive).

        The loader works out the crowding of every galaxy in a snapshot
        while reading it (a lightcone's is worked out here, once), so
        changing snapshot costs nothing here.  A focus region or lightcone
        cut removes whole regions, which leaves the crowding of the
        galaxies kept much as it was, so it is reused.  A property filter
        that leaves well under the whole snapshot thins out clusters
        instead, so the crowding is redone for the galaxies drawn and what
        remains brightens; that costs time in proportion to the galaxies
        drawn.  None of this depends on the camera or colours, so
        restyling reuses it.
        """
        if not self._emissive or snap.count == 0:
            return None
        full = self._snapshot
        mask = self._combined_mask()
        if mask is not None and mask.size != full.count:
            mask = None
        thinned = (
            mask is not None
            and self._filter_mask is not None
            and int(np.count_nonzero(self._filter_mask)) < 0.7 * full.count
        )
        reuse = self._radius_scale == 1.0 and not thinned
        # Dilution draws a fraction of the galaxies (one number, or each
        # galaxy's own chance when it follows the camera): see below.
        frac = self._thin.get("frac", 1.0)
        key = (
            None if mask is None else hash(np.packbits(mask).tobytes()),
            self._radius_scale,
            reuse,
            (
                hash(frac.tobytes())
                if isinstance(frac, np.ndarray)
                else float(frac)
            ),
        )
        if full is self._dim_snap and key == self._dim_key:
            return self._dim_cached
        if not reuse:
            n = glow_crowding(snap.positions, radii)
        else:
            if full.crowding is None:
                full.crowding = glow_crowding(
                    full.positions,
                    galaxy_world_radii_rvir(full.rvir, full.mvir),
                )
            n = full.crowding if mask is None else full.crowding[mask]
        dim = np.minimum(1.0, (n / _CROWD_FREE) ** -_CROWD_POWER)
        if isinstance(frac, np.ndarray):
            # (Following the camera, a galaxy drawn is enlarged instead, to
            # cover the ones it stands for: _redraw.)
            pass
        elif frac < 1.0:
            # Each galaxy drawn stands for 1/frac of them: as bright as
            # they were together (colours still clip at full).
            dim = dim / frac
        self._dim_cached = dim.astype(np.float32)
        self._dim_snap, self._dim_key = full, key
        return self._dim_cached

    def _stack_dimming(
        self, snap: GalaxySnapshot, dim: np.ndarray | None
    ) -> np.ndarray | None:
        """`dim`, lowered where a galaxy's own gas layers add up past full
        brightness at its centre.

        Crowding counts the neighbours' glows, not a galaxy's own: a
        cluster central tops the hot and cold gas ranges at once, and
        those layers summed clip to white.  Each galaxy is scaled so its
        brightest channel, summed over its gas layers, stays at full.
        """
        if dim is None:
            return None

        # The same scalars and asinh shaping as `_hue_rgba` and `_rgba`.
        def _shaped(x, vmin, vmax):
            log = np.log10(np.maximum(x, 1.0))
            v = np.clip((log - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
            return np.arcsinh(_GLOW_KNEE * v) / np.arcsinh(_GLOW_KNEE)

        def _hue(v, rgb):
            return np.outer(0.3 + 0.7 * v, rgb)

        total = (
            _hue(_shaped(snap.cold_gas, *_COLD_RANGE), _COLD_RGB)
            * _gas_share(snap, snap.cold_gas)[:, None]
        )
        for mass, rgb, rng in (
            (snap.cgm_gas, _CGM_RGB, _CGM_RANGE),
            (snap.hot_gas, _HOT_RGB, _HOT_RANGE),
        ):
            if mass.size == snap.count:
                total += (
                    _hue(_shaped(mass, *rng), rgb)
                    * ((mass > 0) * _gas_share(snap, mass))[:, None]
                )
        # Focus's disc and bulge are left out, so the gas looks the same
        # with Focus on or off.
        # Every layer is drawn at the same weight (`_layer_weight(0.2, 0.5)`).
        total *= self._layer_weight(0.2, 0.5)
        peak = np.maximum(total.max(axis=1) / 255.0, 1.0)
        return np.minimum(dim, 1.0 / peak).astype(np.float32)

    def _shape_splat(self, mapper) -> None:
        """Give an emissive layer's splats the core-and-glow profile."""
        if self._emissive:
            mapper.SetSplatShaderCode(_SPLAT_SHADER)

    def _dim_of(self, mask: np.ndarray) -> np.ndarray | float:
        """The crowding factor for a subset of the drawn galaxies."""
        return 1.0 if self._dim is None else self._dim[mask]

    @staticmethod
    def _subset(snap: GalaxySnapshot, mask: np.ndarray) -> GalaxySnapshot:
        """Field-agnostic slice of a GalaxySnapshot by a boolean mask (a
        lean snapshot's subset reads only the columns it is asked for)."""
        return snap.subset(mask)

    def _render_by_type(self, snap: GalaxySnapshot, radii: np.ndarray) -> None:
        mass_colors = normalize_log(
            snap.stellar_mass, *_RANGES["stellar_mass"]
        )
        for mask, cmap in [
            (snap.gal_type == 0, _CENTRAL_CMAP),
            (snap.gal_type > 0, _SATELLITE_CMAP),
        ]:
            if not np.any(mask):
                continue
            self._render_gaussian(
                snap.positions[mask], mass_colors[mask], radii[mask], cmap
            )

    def _render_structure(
        self,
        snap: GalaxySnapshot,
        radii: np.ndarray,
        positions: np.ndarray | None = None,
    ) -> None:
        """Multi-layer physically-suggestive galaxy rendering.

        Always rendered (all galaxies):
          • blue cold-gas envelope sized by ColdGas — the base every galaxy
            gets
          • a green CGM shell and a red hot-atmosphere shell, each drawn
            for the galaxies that actually carry that mass.  A galaxy with
            both gets both, at their own radii; a galaxy with one gets one.

        Only when a focus region is active:
          • pale-blue disk layer (StellarMass − BulgeMass)
          • amber bulge layer (BulgeMass)

        Gas shells and the bulge are single-hue: mass sets brightness and
        size, so a massive component is always the brighter one.

        All layers share the per-galaxy world-space `radii` envelope so the
        overall splat size stays consistent with the standard rendering.
        """
        if snap.count == 0:
            return

        pos = snap.positions if positions is None else positions
        # ---- Per-galaxy radii (Mpc/h) keyed off the subhalo Rvir --------
        r_outer = np.maximum(radii, 1e-4)
        r_cold = 0.45 * r_outer

        # Convenience clamped log10
        def _logn(x, vmin, vmax):
            log = np.log10(np.maximum(x, 1.0))
            return np.clip((log - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)

        cold_scalar = _logn(snap.cold_gas, *_COLD_RANGE)
        # Crowding factor per galaxy (1.0 when the splats are not emissive).
        dim = 1.0 if self._dim is None else self._dim

        # ---- (1) Halo-gas shells --------------------------------------
        # CGM and hot atmosphere are separate components, not two sides of
        # a switch: a galaxy can carry both, and the regime flag only says
        # which one dominates.  Each shell is drawn for the galaxies whose
        # mass in that component is non-zero, so a mixed galaxy shows a
        # green CGM shell inside a red hot one and a single-component
        # galaxy shows just its own.  (Before, the regime flag picked one
        # and the other was never drawn — and a model with no Regime field
        # rendered every galaxy as hot.)
        shells = (
            ("cgm", snap.cgm_gas, _CGM_RGB, _CGM_RANGE, 0.85),
            ("hot", snap.hot_gas, _HOT_RGB, _HOT_RANGE, 1.00),
        )
        for _name, mass, rgb, (lo, hi), r_scale in shells:
            if mass.size != snap.count:
                continue
            mask = mass > 0.0
            if not np.any(mask):
                continue
            scalar = _logn(mass[mask], lo, hi)
            cloud = pv.PolyData(pos[mask])
            cloud["rgba"] = self._hue_rgba(
                scalar,
                rgb,
                self._layer_weight(0.2, 0.5)
                * self._dim_of(mask)
                * _gas_share(snap, mass)[mask],
            )
            cloud["radius"] = (
                r_outer[mask] * r_scale * (0.5 + 0.5 * scalar)
            ).astype(np.float32)
            actor = self._pl.add_mesh(
                cloud,
                scalars="rgba",
                rgb=True,
                style="points_gaussian",
                emissive=self._emissive,
                opacity=self._layer_alpha(0.2, 0.5),
                show_scalar_bar=False,
                render=False,
                reset_camera=False,
            )
            mp = actor.mapper
            mp.SetScaleArray("radius")
            mp.SetScaleFactor(1.0)
            self._shape_splat(mp)
            if not self._visible:
                actor.SetVisibility(False)
            self._track_opacity(actor, 0.2, 0.5)
            self._actors.append(actor)

        # ---- (2) Cold-gas blue envelope -------------------------------
        cloud = pv.PolyData(pos)
        cloud["rgba"] = self._hue_rgba(
            cold_scalar,
            _COLD_RGB,
            self._layer_weight(0.2, 0.5)
            * dim
            * _gas_share(snap, snap.cold_gas),
        )
        cloud["radius"] = (r_cold * (0.5 + 0.5 * cold_scalar)).astype(
            np.float32
        )
        actor = self._pl.add_mesh(
            cloud,
            scalars="rgba",
            rgb=True,
            style="points_gaussian",
            emissive=self._emissive,
            opacity=self._layer_alpha(0.2, 0.5),
            show_scalar_bar=False,
            render=False,
            reset_camera=False,
        )
        mp = actor.mapper
        mp.SetScaleArray("radius")
        mp.SetScaleFactor(1.0)
        self._shape_splat(mp)
        if not self._visible:
            actor.SetVisibility(False)
        self._track_opacity(actor, 0.2, 0.5)
        self._actors.append(actor)

        # (Per-galaxy star scatter and BH accretion-disk cores both
        # removed — invisible / negligible at typical zoom levels and
        # together they were the bulk of the per-frame splat cost.)

        # ---- (3) Inner stellar layers (disk/bulge) -------------------
        # Normally focus-only (a focus region active); at full-scene box scale
        # they'd be invisible.  The lightcone opts in via _show_inner_layers so
        # its galaxies get the extra disk/bulge definition everywhere.
        # A galaxy with no gas (a model that assigns only stars, like
        # MIMIC's SHAM) has no envelope to show at box scale, so its stellar
        # layers are drawn there too; one with no mass at all (MIMIC's HOD)
        # is drawn as a plain neutral point, where it is.
        gasless = (
            (snap.cold_gas <= 0) & (snap.hot_gas <= 0) & (snap.cgm_gas <= 0)
        )
        massless = gasless & (snap.stellar_mass <= 0)
        if np.any(massless):
            self._render_points(
                pos[massless],
                r_outer[massless],
                dim if np.isscalar(dim) else np.asarray(dim)[massless],
            )
        if self._focus_mask is not None or self._show_inner_layers:
            inner = np.ones(snap.count, bool)
            grow = 1.0
        else:
            # Stars alone, at box scale: drawn the size of the envelope a
            # gas-rich galaxy gets, not as the detail inside one.
            inner = gasless & ~massless
            grow = 2.0
        if np.any(inner):
            disk_mass = np.maximum(snap.stellar_mass - snap.bulge_mass, 0.0)
            disk_scalar = _logn(disk_mass, 7.0, 12.0)[inner]
            bulge_scalar = _logn(snap.bulge_mass, 6.0, 12.0)[inner]
            r_in = r_outer[inner] * grow

            r_disk = (r_in * 0.22 * (0.35 + 0.65 * disk_scalar)).astype(
                np.float32
            )
            r_bulge = (r_in * 0.12 * (0.30 + 0.70 * bulge_scalar)).astype(
                np.float32
            )

            weight = self._layer_weight(0.2, 0.5) * dim
            if not np.isscalar(weight):
                weight = np.asarray(weight)[inner]
            for rgba, radii_arr in [
                (self._rgba(disk_scalar, "Blues_r", weight), r_disk),
                (self._hue_rgba(bulge_scalar, _BULGE_RGB, weight), r_bulge),
            ]:
                cloud = pv.PolyData(pos[inner])
                cloud["rgba"] = rgba
                cloud["radius"] = radii_arr
                actor = self._pl.add_mesh(
                    cloud,
                    scalars="rgba",
                    rgb=True,
                    style="points_gaussian",
                    emissive=self._emissive,
                    opacity=self._layer_alpha(0.2, 0.5),
                    show_scalar_bar=False,
                    render=False,
                    reset_camera=False,
                )
                mp = actor.mapper
                mp.SetScaleArray("radius")
                mp.SetScaleFactor(1.0)
                self._shape_splat(mp)
                if not self._visible:
                    actor.SetVisibility(False)
                self._track_opacity(actor, 0.2, 0.5)
                self._actors.append(actor)

    def _render_points(self, pos, r_outer, dim=1.0) -> None:
        """Galaxies with no mass to show: small neutral points."""
        weight = self._layer_weight(0.2, 0.5) * dim
        if not np.isscalar(weight):
            weight = np.asarray(weight)
        cloud = pv.PolyData(pos)
        cloud["rgba"] = self._hue_rgba(
            np.full(len(pos), 0.85), (210, 220, 235), weight
        )
        # As big as a cold-gas envelope, and never smaller than 50 kpc/h:
        # a galaxy placed in a halo it doesn't own (HOD's satellites) has
        # no halo of its own to size it by.
        cloud["radius"] = np.maximum(0.45 * r_outer, 0.05).astype(np.float32)
        actor = self._pl.add_mesh(
            cloud,
            scalars="rgba",
            rgb=True,
            style="points_gaussian",
            emissive=self._emissive,
            opacity=self._layer_alpha(0.2, 0.5),
            show_scalar_bar=False,
            render=False,
            reset_camera=False,
        )
        mp = actor.mapper
        mp.SetScaleArray("radius")
        mp.SetScaleFactor(1.0)
        self._shape_splat(mp)
        if not self._visible:
            actor.SetVisibility(False)
        self._track_opacity(actor, 0.2, 0.5)
        self._actors.append(actor)

    def _render_outer_property(
        self,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        cmap: str,
        dim=1.0,
    ) -> None:
        """Outermost halo around the Structure composition, coloured by the
        active galaxy Colour-by mode + chosen colormap.  Slightly larger and
        more transparent than the CGM/Hot envelope so the inner Structure
        layers stay visible."""
        if len(positions) == 0:
            return
        cloud = pv.PolyData(positions)
        cloud["rgba"] = self._rgba(
            colors, cmap, self._layer_weight(0.12, 0.25) * dim
        )
        # Sit ~30% beyond the standard envelope.  This is the "Colour-by" halo.
        cloud["radius"] = (radii * 1.3).astype(np.float32)
        actor = self._pl.add_mesh(
            cloud,
            scalars="rgba",
            rgb=True,
            style="points_gaussian",
            emissive=self._emissive,
            # Subtle so the inner Structure detail isn't drowned
            opacity=self._layer_alpha(0.12, 0.25),
            show_scalar_bar=False,
            render=False,
            reset_camera=False,
        )
        mp = actor.mapper
        mp.SetScaleArray("radius")
        mp.SetScaleFactor(1.0)
        self._shape_splat(mp)
        if not self._visible:
            actor.SetVisibility(False)
        self._track_opacity(actor, 0.12, 0.25)
        self._actors.append(actor)

    def _render_gaussian(
        self,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        cmap: str,
    ) -> None:
        if len(positions) == 0:
            return
        cloud = pv.PolyData(positions)
        cloud["rgba"] = self._rgba(colors, cmap)
        cloud["radius"] = radii
        actor = self._pl.add_mesh(
            cloud,
            scalars="rgba",
            rgb=True,
            style="points_gaussian",
            emissive=self._emissive,
            opacity=self._layer_alpha(0.0, 1.0),
            show_scalar_bar=False,
            render=False,
            reset_camera=False,
        )
        # Make the gaussian splats sized in world coordinates (Mpc/h) via
        # the per-point "radius" array rather than fixed screen pixels.
        mapper = actor.mapper
        mapper.SetScaleArray("radius")
        mapper.SetScaleFactor(1.0)
        self._shape_splat(mapper)
        if not self._visible:
            actor.SetVisibility(False)
        self._cloud = cloud
        self._track_opacity(actor, 0.0, 1.0)
        self._actors.append(actor)

    def _compute_colors(self, snap: GalaxySnapshot) -> np.ndarray:
        # Photometry (sedstack) has its own RGB path and never reaches here.
        m = self._color_mode
        if m == "ssfr":
            return normalize_log(snap.ssfr, *_RANGES["ssfr"])
        if m == "sfr":
            return normalize_log(np.maximum(snap.sfr, 1e-6), *_RANGES["sfr"])
        if m == "cold_gas":
            return normalize_log(
                np.maximum(snap.cold_gas, 1.0), *_RANGES["cold_gas"]
            )
        if m == "bulge_mass":
            return normalize_log(
                np.maximum(snap.bulge_mass, 1.0), *_RANGES["bulge_mass"]
            )
        if m == "bh_mass":
            return normalize_log(
                np.maximum(snap.bh_mass, 1.0), *_RANGES["bh_mass"]
            )
        if m == "ics_mass":
            return normalize_log(
                np.maximum(snap.ics_mass, 1.0), *_RANGES["ics_mass"]
            )
        if m == "bt":
            bt = snap.bulge_mass / np.where(
                snap.stellar_mass > 0, snap.stellar_mass, np.inf
            )
            vmin, vmax = _RANGES["bt"]
            return np.clip(
                (bt - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0
            ).astype(np.float32)
        if m == "age":
            ages = snap.mean_age.astype(np.float32)
            vmin, vmax = _RANGES["age"]
            return np.clip((ages - vmin) / (vmax - vmin + 1e-10), 0.0, 1.0)
        if m.startswith("extra:"):
            return self._extra_colors(snap, m[len("extra:") :])
        if m in COLOUR_INDICES:
            blue, red = (
                (snap.sed_mags or {}).get(f"mag_rest_{b}")
                for b in COLOUR_INDICES[m]
            )
            if blue is None or red is None or len(red) != snap.count:
                return np.zeros(snap.count, dtype=np.float32)
            c = np.asarray(blue, np.float64) - np.asarray(red, np.float64)
            lo, hi = _RANGES[m]
            v = np.clip((c - lo) / (hi - lo), 0.0, 1.0)
            return np.where(np.isfinite(c), v, 0.0).astype(np.float32)
        if m in ("cooling", "heating"):
            # Already log10 erg/s (0: none, drawn at the bottom).
            v = getattr(snap, m).astype(np.float32)
            lo, hi = _RANGES[m]
            return np.where(
                v > 0, np.clip((v - lo) / (hi - lo), 0.0, 1.0), 0.0
            )
        if m in _LOG_FIELDS:
            attr, floor = _LOG_FIELDS[m]
            return normalize_log(
                np.maximum(getattr(snap, attr), floor), *_RANGES[m]
            )
        return normalize_log(snap.stellar_mass, *_RANGES["stellar_mass"])

    def _extra_colors(self, snap: GalaxySnapshot, key: str) -> np.ndarray:
        """Normalised colours for an auto-discovered property.

        The field's meaning (and so its natural range) isn't known, so the
        scale comes from the data: log10 when it is non-negative and spans
        several decades, linear otherwise, clipped to the 1st–99th
        percentile so a handful of outliers can't flatten everything else.
        """
        v = snap.extra.get(key)
        if v is None or len(v) != snap.count:
            return np.zeros(snap.count, dtype=np.float32)
        v = np.asarray(v, dtype=np.float64)
        finite = np.isfinite(v)
        if not np.any(finite):
            return np.zeros(snap.count, dtype=np.float32)
        pos = v[finite & (v > 0)]
        if (
            v[finite].min() >= 0.0
            and pos.size > 0
            and pos.max() / max(pos.min(), 1e-300) >= 1.0e3
        ):
            v = np.log10(np.maximum(v, pos.min()))
            finite = np.isfinite(v)
        lo, hi = np.percentile(v[finite], [1.0, 99.0])
        if hi <= lo:
            hi = lo + 1e-10
        out = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        return np.where(finite, out, 0.0).astype(np.float32)

    def _sed_stack_amplitude(
        self, snap: GalaxySnapshot, item: str
    ) -> tuple[np.ndarray, str]:
        """(linear amplitude, filter_name) for one stack item.

        Filter band  -> relative flux f = 10**(-0.4*mag).
        'ml:' item   -> mass-to-light ratio M*/L in that band.

        The amplitude is then divided by its own median over the galaxies
        that have it, so the *typical* galaxy sits at ~1 in every channel
        (i.e. neutral/white) and it's the DEVIATIONS from typical — a galaxy
        brighter than average in r, fainter in u — that show up as colour.
        This is what makes combining filters produce reds / blues / yellows
        instead of a flat white: the composite keeps the relative amplitudes
        between bands (the real SED shape) rather than normalising each band
        independently to the same range."""
        key = item[len("ml:") :] if item.startswith("ml:") else item
        filt = key
        for pre in ("mag_rest_", "mag_obs_"):
            if filt.startswith(pre):
                filt = filt[len(pre) :]
                break

        mags = snap.sed_mags.get(key)
        if mags is None or len(mags) != snap.count:
            return np.zeros(snap.count), filt
        mags = np.asarray(mags, dtype=np.float64)
        finite = np.isfinite(mags)

        with np.errstate(over="ignore", invalid="ignore"):
            if item.startswith("ml:"):
                from visage.sed.filters import SOLAR_ABSMAG_AB

                m_sun = SOLAR_ABSMAG_AB.get(filt)
                if m_sun is None:
                    return np.zeros(snap.count), filt
                lum = 10.0 ** (-0.4 * (mags - m_sun))  # L / Lsun
                mass = np.maximum(snap.stellar_mass.astype(np.float64), 0.0)
                amp = np.where(lum > 0, mass / lum, 0.0)
            else:
                amp = 10.0 ** (-0.4 * mags)  # relative flux

        amp = np.where(finite & np.isfinite(amp), amp, 0.0)
        good = amp[amp > 0]
        if good.size:
            med = float(np.median(good))
            if med > 0:
                amp = amp / med  # typical galaxy -> ~1 in this channel
        return amp, filt

    def _compute_sed_stack_rgb(self, snap: GalaxySnapshot):
        """Per-galaxy RGB (N, 3) in [0, 1] for the 'sedstack' mode — a proper
        astronomical false-colour composite (à la Lupton et al. 2004).

        Hue and brightness are computed separately so the two goals don't
        fight each other:

        * HUE — each item's median-balanced flux/M*L is raised to a power
          (_SED_GAMMA) and tinted its representative colour; the per-galaxy
          channel ratios then carry the (contrast-boosted, saturated) SED
          shape, so galaxies read visibly blue / red / yellow.
        * BRIGHTNESS — an asinh stretch of the RAW (un-boosted) luminance with
          a floor, so EVERY galaxy that has light is visible. Brightness must
          not use the gamma-boosted amplitude or the faint end gets crushed to
          nothing and ~a quarter of the galaxies vanish.

        Returns None if there's nothing to show."""
        from visage.sed.filters import band_colour

        n = snap.count
        items = [
            it
            for it in self._sed_bands
            if it.replace("ml:", "") in snap.sed_mags
        ]
        if n == 0 or not items:
            return None

        rgb_hue = np.zeros((n, 3), dtype=np.float64)  # gamma-boosted -> hue
        lum = np.zeros(n, dtype=np.float64)  # raw flux sum -> brightness
        for item in items:
            amp, filt = self._sed_stack_amplitude(snap, item)
            cr, cg, cb = band_colour(filt)
            boosted = np.where(amp > 0, amp**self._SED_GAMMA, 0.0)
            rgb_hue[:, 0] += boosted * cr
            rgb_hue[:, 1] += boosted * cg
            rgb_hue[:, 2] += boosted * cb
            lum += amp

        lit = lum > 0
        if not lit.any():
            return np.zeros((n, 3), dtype=np.float32)

        # Hue: unit-ish colour, pushed away from grey so it reads vividly.
        hmax = rgb_hue.max(axis=1)
        hue = rgb_hue / np.maximum(hmax[:, None], 1e-12)
        gray = hue.mean(axis=1, keepdims=True)
        hue = np.clip(gray + self._SED_SATURATION * (hue - gray), 0.0, 1.0)

        # Brightness: asinh stretch of the raw luminance, softened by the
        # median so most galaxies sit in the mid-tones, then lifted off the
        # floor so even the faintest galaxies with light stay visible.
        soft = float(np.median(lum[lit])) or 1.0
        stretched = np.arcsinh(lum / soft)
        norm = float(np.percentile(stretched[lit], 99.0)) or 1.0
        s_raw = np.clip(stretched / norm, 0.0, 1.0)
        s = np.where(
            lit, self._SED_FLOOR + (1.0 - self._SED_FLOOR) * s_raw, 0.0
        )

        out = hue * s[:, None]
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    # Nested gaussian shells for the photometry splat: (radius scale, alpha
    # fraction). A sharply peaked profile — a small, near-opaque bright core
    # inside a few smaller, progressively fainter haloes — gives each galaxy a
    # crisp, defined point rather than a soft blob. The outer halo is kept
    # well under the full Rvir so neighbouring splats stay distinct. The alpha
    # fraction scales the per-galaxy brightness (see _render_sed_stack).
    _SED_SHELLS = (
        (0.60, 0.12),
        (0.36, 0.25),
        (0.20, 0.45),
        (0.10, 0.75),
        (0.05, 1.0),
    )

    def _render_sed_stack(
        self,
        positions: np.ndarray,
        rgb: np.ndarray,
        radii: np.ndarray,
    ) -> None:
        """The whole photometry view: an Rvir-sized gaussian splat per galaxy
        painted with per-point RGBA directly (no colormap, no inner structure
        layers) — a clean false-colour image built from the filter stack.

        Each splat's ALPHA is its composite brightness (times the shell
        weight), so a faint galaxy is *transparent* rather than an opaque dark
        disk. That's what keeps dim galaxies in the foreground from painting
        dark spots over brighter ones behind them, while a bright galaxy still
        gets an opaque, defined core. The nested shells (small bright core +
        fainter haloes) give the splats their peaked, defined profile."""
        if len(positions) == 0:
            return
        rgb = np.clip(rgb, 0.0, 1.0)
        brightness = rgb.max(axis=1)
        keep = brightness > 0.01  # skip the truly-invisible; dim ones stay
        if not keep.any():
            return
        pos = positions[keep]
        rgb255 = (rgb[keep] * 255).astype(np.uint8)
        base_a = brightness[keep]  # 0..1 per-galaxy opacity
        rad = radii[keep]
        first = True
        for rscale, afrac in self._SED_SHELLS:
            cloud = pv.PolyData(pos)
            rgba = np.empty((len(pos), 4), dtype=np.uint8)
            rgba[:, :3] = rgb255
            rgba[:, 3] = np.clip(
                base_a * afrac * self._opacity * 255.0, 0, 255
            ).astype(np.uint8)
            # VTK point-gaussian reads 0..255 uint8 RGBA as direct scalars.
            cloud["sed_rgba"] = rgba
            cloud["radius"] = (rad * rscale).astype(np.float32)
            actor = self._pl.add_mesh(
                cloud,
                scalars="sed_rgba",
                rgb=True,  # direct scalars; 4 components => RGBA
                style="points_gaussian",
                # Never emissive: the photometry composite is already a
                # calibrated brightness (median-balanced flux, asinh
                # stretch) carried in per-point alpha.  Adding it instead
                # of blending it would throw that calibration away.
                emissive=False,
                opacity=1.0,  # per-point alpha carries the opacity
                show_scalar_bar=False,
                render=False,
                reset_camera=False,
            )
            mp = actor.mapper
            mp.SetScaleArray("radius")
            mp.SetScaleFactor(1.0)
            if not self._visible:
                actor.SetVisibility(False)
            if first:
                self._cloud = cloud
                first = False
            self._opacity_baked = True
            self._actors.append(actor)
