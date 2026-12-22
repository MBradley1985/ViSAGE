from __future__ import annotations

from typing import Literal

import numpy as np
import pyvista as pv

from visage.io.halo_reader import HaloSnapshot
from visage.scene.redraw import Redraw, same_mask
from visage.utils.colormap import normalize_log, scalars_to_rgba
from visage.utils.sizing import halo_world_radii

ColorMode = Literal["mvir", "rvir", "vvir", "vmax"]

_RANGES = {
    "mvir": (10.0, 15.0),  # log10(Msun)
    "rvir": (-1.5, 0.5),  # log10(Mpc/h)
    "vvir": (1.5, 3.0),  # log10(km/s)
    "vmax": (1.5, 3.0),  # log10(km/s)
}


class HaloLayer(Redraw):
    """Manages the halo point-cloud actor(s) inside a PyVista Plotter."""

    def __init__(
        self,
        plotter: pv.Plotter,
        color_mode: ColorMode = "mvir",
        colormap: str = "viridis",
        opacity: float = 0.05,
        visible: bool = True,
    ) -> None:
        self._pl = plotter
        self._color_mode: ColorMode = color_mode
        self._colormap = colormap
        self._opacity = opacity
        self._visible = visible
        self._actors: list = []
        # (actor, floor, multiplier) so the opacity slider can move the
        # layered splats in place instead of rebuilding them.
        self._opacity_terms: list[tuple] = []
        self._snapshot: HaloSnapshot | None = None
        self._focus_mask: np.ndarray | None = None
        self._filter_mask: np.ndarray | None = None
        self._slice_mask: np.ndarray | None = None  # lightcone redshift cut
        self._offset: np.ndarray = np.zeros(3, dtype=np.float32)
        self._thin: dict = {}  # dilution's cache

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def opacity(self) -> float:
        return self._opacity

    @opacity.setter
    def opacity(self, value: float) -> None:
        self._opacity = float(value)
        if self._snapshot is None:
            return
        if not self._opacity_terms:
            self._redraw()
            return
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

    def update(self, snapshot: HaloSnapshot) -> None:
        self._snapshot = snapshot
        self._redraw()

    def set_mask(self, mask: np.ndarray | None) -> None:
        self.set_focus_mask(mask)

    def set_focus_mask(self, mask: np.ndarray | None) -> None:
        same = same_mask(mask, self._focus_mask)
        self._focus_mask = mask
        if same:
            return
        if self._snapshot is not None:
            self._redraw()

    def set_filter_mask(self, mask: np.ndarray | None) -> None:
        same = same_mask(mask, self._filter_mask)
        self._filter_mask = mask
        if same:
            return
        if self._snapshot is not None:
            self._redraw()

    def set_slice_mask(self, mask: np.ndarray | None) -> None:
        """Lightcone redshift/time cut keep-mask (True = shown)."""
        self._slice_mask = mask
        if self._snapshot is not None:
            self._redraw()

    def _sampled_mask(self) -> tuple:
        """(what is drawn, each drawn halo's chance or None): the combined
        mask, then (dilution following the camera) a sample of it."""
        from visage.scene.dilution import DILUTION

        snap = self._snapshot
        mask = self._combined_mask()
        if (
            snap is None
            or not DILUTION.active
            or (mask is not None and len(mask) != snap.count)
        ):
            return mask, None
        keep, p = DILUTION.thin(
            self._thin,
            snap,
            mask,
            None,
            positions=(
                snap.positions + self._offset
                if DILUTION.camera is not None
                else None
            ),
        )
        if isinstance(p, np.ndarray):
            return keep, p[keep]
        if p < 1.0:
            # The same fraction everywhere (before the camera is known):
            # each halo kept stands for 1/p of them all the same.
            n = int(np.count_nonzero(keep))
            return keep, np.full(n, p, dtype=np.float32)
        return mask, None

    def prepare_sample(self) -> None:
        """Work out the sample for the current view (numpy only, so it can
        run off the server's thread); the next redraw finds it ready."""
        if self._snapshot is not None:
            self._sampled_mask()

    def _combined_mask(self) -> np.ndarray | None:
        masks = [
            m
            for m in (self._focus_mask, self._filter_mask, self._slice_mask)
            if m is not None
        ]
        if not masks:
            return None
        n = len(masks[0])
        if any(len(m) != n for m in masks):
            return None
        out = masks[0].copy()
        for m in masks[1:]:
            out = out & m
        return out

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _clear_actors(self) -> None:
        for actor in self._actors:
            self._pl.remove_actor(actor, render=False)
        self._actors.clear()
        self._opacity_terms.clear()

    def _rebuild(self) -> None:
        snap = self._snapshot
        if snap is None or snap.count == 0:
            self._clear_actors()
            return

        # Combined focus + filter mask, then (dilution following the
        # camera) a sample of those, each halo kept enlarged to cover the
        # ones it stands for, as the galaxies (GalaxyLayer._redraw).
        mask, chance = self._sampled_mask()
        if mask is not None and len(mask) == snap.count:
            from visage.io.halo_reader import HaloSnapshot as _HS

            snap = _HS(
                positions=snap.positions[mask],
                masses=snap.masses[mask],
                vmax=snap.vmax[mask],
                rvir=snap.rvir[mask],
                vvir=snap.vvir[mask],
                snap_num=snap.snap_num,
            )
            if snap.count == 0:
                self._clear_actors()
                return

        colors = self._compute_colors(snap)
        radii = halo_world_radii(snap.masses)
        if chance is not None:
            # Alpha-blended, the haze keeps its look when each halo kept
            # covers the area of the ones it stands for.
            radii = radii * np.maximum(chance, 1e-4) ** -0.5

        # Full rebuild every redraw — the layered NFW-style stack has
        # three actors per halo population so the in-place fast-path
        # doesn't apply (the same trade-off galaxies make for Structure).
        self._clear_actors()
        self._render_layered(
            snap.positions + self._offset,
            colors,
            radii,
            n_total=self._snapshot.count,
        )

    # ------------------------------------------------------------------
    # Layered NFW-style halo rendering — 3 stacked gaussian splats per
    # halo at decreasing radius and increasing opacity, giving a soft
    # density-profile look (bright core → faint Rvir boundary).
    # ------------------------------------------------------------------

    # (radius_scale, opacity_floor, opacity_multiplier).  The floors kept a
    # dragged opacity slider from fading the haloes to nothing; with the
    # slider gone and the value fixed low on purpose, a floor would just
    # override it — so the layers now scale straight from the setting and
    # only their relative weighting is kept.
    _LAYERS = (
        (1.00, 0.0, 0.35),  # outer envelope ~ Rvir boundary
        (0.45, 0.0, 0.60),  # inner halo
        (0.18, 0.0, 0.95),  # dense core
    )

    # Crowding: a big box puts so many overlapping splats along each line
    # of sight that they pile up into a solid wash at the opacity a sparse
    # box needs.  Fade with halo count, from full opacity at or below the
    # reference count down to a floor — 0.05 stays 0.05 for Millennium-like
    # boxes (~30k haloes) and lands at ~0.02 for microUchuu (~390k).
    _DENSITY_REFERENCE_COUNT = 150_000
    _MIN_DENSITY_SCALE = 0.4

    @classmethod
    def density_scale(cls, n_halos: int) -> float:
        """Opacity multiplier for a snapshot holding `n_halos` haloes."""
        if n_halos <= cls._DENSITY_REFERENCE_COUNT:
            return 1.0
        return max(
            cls._MIN_DENSITY_SCALE,
            cls._DENSITY_REFERENCE_COUNT / float(n_halos),
        )

    def _render_layered(
        self,
        positions: np.ndarray,
        colors: np.ndarray,
        radii: np.ndarray,
        n_total: int | None = None,
    ) -> None:
        if len(positions) == 0:
            return
        # Crowding is a property of the box, so it is measured on the whole
        # snapshot rather than on whatever survived the current masks.
        # Measuring the drawn subset made the haloes jump from 0.02 to 0.05
        # alpha the moment a focus, isolate or filter narrowed the view.
        crowding = self.density_scale(
            len(positions) if n_total is None else n_total
        )
        for r_scale, opa_floor, opa_mul_base in self._LAYERS:
            opa_mul = opa_mul_base * crowding
            cloud = pv.PolyData(positions)
            cloud["rgba"] = scalars_to_rgba(colors, self._colormap)
            cloud["radius"] = (radii * float(r_scale)).astype(np.float32)
            actor = self._pl.add_mesh(
                cloud,
                scalars="rgba",
                rgb=True,
                style="points_gaussian",
                emissive=False,
                opacity=max(opa_floor, self._opacity * opa_mul),
                show_scalar_bar=False,
                render=False,
                reset_camera=False,
            )
            mapper = actor.mapper
            mapper.SetScaleArray("radius")
            mapper.SetScaleFactor(1.0)
            if not self._visible:
                actor.SetVisibility(False)
            self._opacity_terms.append(
                (actor, float(opa_floor), float(opa_mul))
            )
            self._actors.append(actor)

    def _compute_colors(self, snap: HaloSnapshot) -> np.ndarray:
        vmin, vmax_r = _RANGES[self._color_mode]
        if self._color_mode == "mvir":
            return normalize_log(snap.masses, vmin, vmax_r)
        if self._color_mode == "rvir":
            return normalize_log(snap.rvir, vmin, vmax_r)
        if self._color_mode == "vvir":
            return normalize_log(snap.vvir, vmin, vmax_r)
        if self._color_mode == "vmax":
            return normalize_log(np.maximum(snap.vmax, 1e-3), vmin, vmax_r)
        return normalize_log(snap.masses, *_RANGES["mvir"])
