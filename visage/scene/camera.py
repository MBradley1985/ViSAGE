from __future__ import annotations

import numpy as np
import pyvista as pv

from visage.utils.kdtree import NearestHaloIndex

_INDICATOR_COLOR = "#888888"
_INDICATOR_OPACITY = 0.35
_INDICATOR_WIDTH = 1.5
# Window pixels the open side panel and the icon rail cover (sage_theme.css).
_PANEL_PX = 390
_RAIL_PX = 82
_FILL = 0.92  # of the clear view's height or width


class CameraController:
    """High-level camera operations on top of a PyVista Plotter.

    All coordinate arguments are in Mpc/h, matching the simulation box units.
    """

    def __init__(self, plotter: pv.Plotter, box_size: float = 62.5) -> None:
        self._pl = plotter
        self._box_size = box_size
        self._panel_open = False
        self._halo_index: NearestHaloIndex = NearestHaloIndex()
        self._galaxy_positions: np.ndarray | None = None
        self._indicator_actor = None
        # The selection ring (target + label + group members).
        from visage.scene.selection_marker import SelectionMarker

        self.marker = SelectionMarker(plotter)
        self._member_actors: list = (
            []
        )  # splats for FOF group members (one per regime colour)
        self._selected_actors: list = (
            []
        )  # splats for selected galaxy: [white border, regime fill]
        self._central_actor = (
            None  # thin white outline marking the FOF central
        )
        self._group_ring_actor = None  # red ring sized to enclose the group
        # Star field — a backdrop drawn behind an isolated object.  Kept
        # anchored to the camera, so it needs the state below to follow it.
        self._sparkle_actors: list = []
        self._sparkle_state: dict | None = None
        self._sparkle_obs: int | None = None
        # Lightcone mode: frame the actual point-cloud bounds instead of a
        # cubic box (a cone is not a box). None => normal box framing.
        self._lc_bounds: np.ndarray | None = None

    def set_lightcone_bounds(self, bounds: np.ndarray | None) -> None:
        """Enable lightcone framing: bounds = [[xmin,ymin,zmin],[xmax,ymax,zmax]]."""
        self._lc_bounds = (
            None if bounds is None else np.asarray(bounds, dtype=float)
        )

    # ------------------------------------------------------------------
    # Index updates (called by Scene on snapshot change)
    # ------------------------------------------------------------------

    def update_halo_index(self, positions: np.ndarray, tree=None) -> None:
        if len(positions) > 0:
            self._halo_index.update(positions, tree=tree)

    def update_galaxy_positions(self, positions: np.ndarray) -> None:
        self._galaxy_positions = positions

    # ------------------------------------------------------------------
    # Sparkle field (Isolate view)
    # ------------------------------------------------------------------

    @property
    def has_sparkles(self) -> bool:
        return bool(self._sparkle_actors)

    # How far out the backdrop sits, in units of the isolate framing
    # radius: far enough to read as sky, near enough to stay inside the
    # far clipping plane.
    _STAR_DISTANCE = 25.0
    # Stars dimmer than this (0-255) aren't drawn.  A star can only add
    # light where it is: one dimmer than what lies behind it, a glow or
    # the sky haze, shows as a dark dot.
    _STAR_FLOOR = 30

    def move_sparkle_clearing(self, center, extent: float) -> None:
        """The object moved: keep the sky clear of it."""
        st = self._sparkle_state
        if st is not None:
            st["center"] = np.asarray(center, dtype=float)
            st["extent"] = float(extent)
            self._reposition_sparkles()

    def clear_sparkles(self) -> None:
        if self._sparkle_obs is not None:
            try:
                self._pl.renderer.GetActiveCamera().RemoveObserver(
                    self._sparkle_obs
                )
            except Exception:
                pass
            self._sparkle_obs = None
        self._sparkle_state = None
        for a in self._sparkle_actors:
            self._pl.remove_actor(a, render=False)
        self._sparkle_actors.clear()

    def add_sparkles(
        self,
        center: tuple[float, float, float],
        radius: float,
        n_stars: int = 90_000,
        seed: int = 12345,
        point_size: float = 3.0,
        extent: float = 0.0,
    ) -> None:
        """A star backdrop behind the isolated object.

        `n_stars` covers the whole sphere around the camera, of which the
        field of view shows about 3-4%, so the count is far higher than the
        number on screen at any moment (~3,000 of 90,000).  `extent` is how
        far the object reaches from `center`: the sky stays clear of it all.

        The stars are anchored to the camera rather than scattered around
        the object: a shell centred on the object puts half of its stars
        between the viewer and the object, where they read as specks over
        the galaxies instead of sky behind them.  Anchored to the camera
        they sit at a fixed distance in every direction — the parallax-free
        backdrop a real star field has — and they are repositioned as the
        camera moves.  Round points of a fixed pixel size, so they look the
        same however the user zooms.
        """
        self.clear_sparkles()
        if radius <= 0 or n_stars <= 0:
            return
        rng = np.random.default_rng(seed)

        dirs = rng.normal(size=(n_stars, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1)[:, None], 1e-12)
        # A little depth variation so the field doesn't look like a decal.
        spread = 1.0 + 0.35 * rng.random(n_stars)

        # Real stars, as the mock images have them: their own colours, and
        # a few bright among many faint.
        from visage.sed.mock_image import star_field

        colors = (star_field(n_stars, rng) * 255).astype(np.uint8)
        cloud = pv.PolyData(np.zeros((n_stars, 3)))
        cloud.point_data["rgb"] = (colors * 0.9).astype(np.uint8)

        self._sparkle_state = {
            "dirs": dirs,
            "spread": spread,
            "distance": max(float(radius), 1e-6) * self._STAR_DISTANCE,
            "center": np.asarray(center, dtype=float),
            "radius": max(float(radius), 1e-6),
            "extent": float(extent),
            "bright": colors.max(axis=1) * 0.9 >= self._STAR_FLOOR,
            # Each star's place in the thinning around the object.
            "keep": rng.random(n_stars),
            "cloud": cloud,
            "cam_key": None,
        }
        self._reposition_sparkles()

        self._sparkle_actors.append(
            self._pl.add_mesh(
                cloud,
                scalars="rgb",
                rgb=True,
                point_size=point_size,
                render_points_as_spheres=True,
                # Flat: a two-pixel dot has no shading to show, and a
                # white specular highlight would wash the reds out.
                lighting=False,
                show_scalar_bar=False,
                render=False,
                reset_camera=False,
            )
        )
        self._stars_first()
        try:
            self._sparkle_obs = (
                self._pl.renderer.GetActiveCamera().AddObserver(
                    "ModifiedEvent", self._on_camera_moved
                )
            )
        except Exception:
            self._sparkle_obs = None
        # The backdrop sits well beyond the isolated object, so the far
        # clipping plane has to be re-fitted or the stars are clipped away.
        self._pl.renderer.ResetCameraClippingRange()
        # Show them straight away — without this the stars only turn up on
        # the next render the view happens to do (e.g. a camera move).
        self._pl.render()

    def _stars_first(self) -> None:
        """Put the stars first in the drawing order, behind everything.
        Props are drawn as added: last in, a faint star is a nearly black
        dot painted over a galaxy's glow."""
        ren = self._pl.renderer
        props = ren.GetViewProps()
        others = [
            props.GetItemAsObject(i)
            for i in range(props.GetNumberOfItems())
            if props.GetItemAsObject(i) not in self._sparkle_actors
        ]
        for prop in others:
            ren.RemoveViewProp(prop)
        for prop in others:
            ren.AddViewProp(prop)

    def _camera_key(self) -> tuple:
        cam = self._pl.camera
        return (
            tuple(round(float(v), 6) for v in cam.position),
            tuple(round(float(v), 6) for v in cam.focal_point),
        )

    def _reposition_sparkles(self) -> None:
        """Park the backdrop around the camera, beyond what it is looking at.

        The distance tracks the camera-to-focal-point distance as well as
        the framing radius: a fixed distance would end up in front of the
        scene as soon as the viewer pulled back.
        """
        st = self._sparkle_state
        if st is None:
            return
        cam = np.asarray(self._pl.camera.position, dtype=float)
        focal = np.asarray(self._pl.camera.focal_point, dtype=float)
        to_focal = float(np.linalg.norm(focal - cam))
        distance = max(st["distance"], 2.5 * to_focal)
        st["cloud"].points = (
            cam + st["dirs"] * (distance * st["spread"])[:, None]
        )

        # Emissive galaxies add light rather than blocking it, so a star
        # behind one shines straight through the glow.  Rather than empty
        # the object's line of sight — which leaves a hard-edged hole in
        # the field — the stars thin out as they approach that direction.
        # Thinned, not dimmed: a dimmed star is a dark dot on the glow.
        to_obj = st["center"] - cam
        obj_dist = float(np.linalg.norm(to_obj))
        show = st["bright"]
        if obj_dist > 1e-9:
            axis = to_obj / obj_dist
            # Tight: the object itself, then full sky just beyond it.  A
            # wide ramp dims most of the frame at the isolate framing,
            # where the object already subtends a good part of the view.
            reach = st["extent"]
            inner = np.arctan2(max(st["radius"] * 0.4, reach * 1.1), obj_dist)
            outer = np.arctan2(max(st["radius"] * 0.9, reach * 1.4), obj_dist)
            # Element-wise rather than a matmul: Accelerate raises a
            # spurious divide-by-zero warning for this shape, and this
            # runs on every camera move.
            cos_to_axis = (st["dirs"] * axis).sum(axis=1)
            angle = np.arccos(np.clip(cos_to_axis, -1.0, 1.0))
            fade = np.clip(
                (angle - inner) / max(outer - inner, 1e-9), 0.0, 1.0
            )
            # Smoothstep, so there is no visible edge where it starts.
            fade = fade * fade * (3.0 - 2.0 * fade)
            show = show & (fade > st["keep"])
        idx = np.flatnonzero(show)
        st["cloud"].verts = np.column_stack(
            (np.ones(len(idx), dtype=np.int64), idx)
        ).ravel()
        st["cam_key"] = self._camera_key()
        # Keep the far plane out past the backdrop.  This fires the
        # camera's ModifiedEvent, but the key above has already been
        # updated, so the observer returns immediately instead of looping.
        try:
            self._pl.renderer.ResetCameraClippingRange()
        except Exception:
            pass

    def _on_camera_moved(self, *_args) -> None:
        # The camera fires ModifiedEvent for things that do not move it —
        # a clipping-range update during a render above all — and
        # rewriting the points mid-render costs that frame.
        st = self._sparkle_state
        if st is None:
            return
        if self._camera_key() == st["cam_key"]:
            return
        self._reposition_sparkles()

    # ------------------------------------------------------------------
    # Zoom indicators
    # ------------------------------------------------------------------

    def _clear_indicator(self, keep_marker: bool = False) -> None:
        if not keep_marker:
            self.marker.clear()
        if self._indicator_actor is None:
            return
        actors = (
            self._indicator_actor
            if isinstance(self._indicator_actor, list)
            else [self._indicator_actor]
        )
        for a in actors:
            if a is not None:
                self._pl.remove_actor(a, render=False)
        self._indicator_actor = None

    # Regime colours: cold CGM = dodger blue, hot = tomato, unknown = cyan
    _REGIME_COLORS = {0: "dodgerblue", 1: "tomato", -1: "cyan"}

    # The FOF central.  Green rather than the old gold: against the members'
    # blue and red, and over the galaxies' own warm splats, gold was the one
    # marker that disappeared.
    _CENTRAL_COLOR = "springgreen"

    # Markers are lit spheres: the diffuse falloff and specular highlight
    # give them shape, so they read as balls rather than flat discs.
    _MARKER_SHADING = dict(
        ambient=0.22, diffuse=0.85, specular=1.0, specular_power=30
    )

    def _add_marker_points(
        self,
        positions: np.ndarray,
        color: str,
        size: float,
        opacity: float,
        store: list,
    ) -> None:
        """Shaded marker spheres at `positions`."""
        cloud = pv.PolyData(np.asarray(positions, dtype=np.float64))
        store.append(
            self._pl.add_mesh(
                cloud,
                color=color,
                point_size=size,
                render_points_as_spheres=True,
                opacity=opacity,
                show_scalar_bar=False,
                render=False,
                reset_camera=False,
                **self._MARKER_SHADING,
            )
        )

    def _clear_member_indicators(self) -> None:
        for a in self._member_actors + self._selected_actors:
            self._pl.remove_actor(a, render=False)
        self._member_actors.clear()
        self._selected_actors.clear()

    def _add_group_central_indicator(self, position: np.ndarray) -> None:
        """Marker for the FOF central — appended to _member_actors so it
        clears with the rest of the group."""
        # Noticeably larger than a member (24) so a member sitting in front
        # of it still leaves a green rim showing.
        self._add_marker_points(
            [position], self._CENTRAL_COLOR, 42.0, 0.95, self._member_actors
        )

    def _add_member_indicators(
        self,
        positions: np.ndarray,
        regimes: np.ndarray | None = None,
    ) -> None:
        """Splats for FOF group members coloured by CGM/hot regime."""
        for a in self._member_actors:
            self._pl.remove_actor(a, render=False)
        self._member_actors.clear()
        if positions is None or len(positions) == 0:
            return
        positions = np.asarray(positions, dtype=np.float64)
        # Group by regime so each colour gets one draw call
        if regimes is not None and len(regimes) == len(positions):
            groups = {0: [], 1: [], -1: []}
            for i, r in enumerate(regimes):
                groups[r if r in (0, 1) else -1].append(i)
        else:
            groups = {-1: list(range(len(positions)))}
        for regime_key, idxs in groups.items():
            if not idxs:
                continue
            self._add_marker_points(
                positions[idxs],
                self._REGIME_COLORS[regime_key],
                24.0,
                0.80,
                self._member_actors,
            )

    def _add_selected_indicator(
        self,
        position: np.ndarray,
        regime: int | None = None,
        color: str | None = None,
    ) -> None:
        """Selected galaxy: white border sphere + coloured fill sphere.

        color: if given, overrides the regime-based fill colour.
        """
        for a in self._selected_actors:
            self._pl.remove_actor(a, render=False)
        self._selected_actors.clear()
        if position is None:
            return
        if color is None:
            color = self._REGIME_COLORS.get(
                regime if regime in (0, 1) else -1, "cyan"
            )
        self._add_marker_points(
            [position], color, 30.0, 0.95, self._selected_actors
        )

    @property
    def has_member_indicators(self) -> bool:
        return bool(self._member_actors or self._selected_actors)

    # ---- White central marker -----------------------------------------

    def _clear_central_indicator(self) -> None:
        if self._central_actor is None:
            return
        self._pl.remove_actor(self._central_actor, render=False)
        self._central_actor = None

    def _add_central_indicator(
        self, center: tuple[float, float, float]
    ) -> None:
        """Thin white screen-space ring marking the FOF central."""
        self._clear_central_indicator()
        cloud = pv.PolyData(np.array([center], dtype=np.float64))
        self._central_actor = self._pl.add_mesh(
            cloud,
            color="white",
            point_size=22.0,
            render_points_as_spheres=False,
            opacity=0.95,
            show_scalar_bar=False,
            render=False,
            reset_camera=False,
        )

    # ---- Group-sized red circle ---------------------------------------

    def _clear_group_ring(self) -> None:
        if self._group_ring_actor is None:
            return
        self._pl.remove_actor(self._group_ring_actor, render=False)
        self._group_ring_actor = None

    def _add_group_ring(
        self,
        center: tuple[float, float, float],
        radius: float,
    ) -> None:
        """Red ring face-on to the camera, sized to enclose the whole group."""
        self._clear_group_ring()
        if radius <= 0:
            return
        c = np.array(center, dtype=np.float64)
        cam = np.array(self._pl.camera.position, dtype=np.float64)
        view = cam - c
        norm = np.linalg.norm(view)
        if norm < 1e-10:
            return
        view /= norm
        up = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(view, up)) > 0.99:
            up = np.array([1.0, 0.0, 0.0])
        right = np.cross(view, up)
        right /= np.linalg.norm(right)
        up_perp = np.cross(right, view)
        up_perp /= np.linalg.norm(up_perp)

        theta = np.linspace(0, 2 * np.pi, 128, endpoint=False)
        pts = c + radius * (
            np.outer(np.cos(theta), right) + np.outer(np.sin(theta), up_perp)
        )
        pts = np.vstack([pts, pts[0]])  # close the ring
        circle = pv.lines_from_points(pts)
        self._group_ring_actor = self._pl.add_mesh(
            circle,
            color="red",
            line_width=2.0,
            opacity=0.9,
            render=False,
            reset_camera=False,
        )

    def _add_box_indicator(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        zmin: float,
        zmax: float,
    ) -> None:
        self._clear_indicator()
        box = pv.Box(bounds=(xmin, xmax, ymin, ymax, zmin, zmax))
        self._indicator_actor = self._pl.add_mesh(
            box.extract_all_edges(),
            color=_INDICATOR_COLOR,
            opacity=_INDICATOR_OPACITY,
            line_width=_INDICATOR_WIDTH,
            render_lines_as_tubes=False,
        )

    def _add_sphere_indicator(
        self,
        center: tuple[float, float, float],
        radius: float,
    ) -> None:
        """Three orthogonal great-circle rings — minimal wireframe look,
        much sparser than a full sphere mesh."""
        self._clear_indicator()
        cx, cy, cz = center
        t = np.linspace(0.0, 2.0 * np.pi, 64, dtype=np.float64)
        c, s = np.cos(t) * radius, np.sin(t) * radius
        # 1 equator (XY) + 4 meridians around the polar (Z) axis at
        # azimuths 0°, 45°, 90°, 135°.
        rings = [np.column_stack([cx + c, cy + s, np.full_like(c, cz)])]
        for deg in (0.0, 45.0, 90.0, 135.0):
            ca, sa = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            rings.append(np.column_stack([cx + c * ca, cy + c * sa, cz + s]))
        # Build one PolyData with 5 closed polylines.
        all_pts = np.vstack(rings)
        n = len(t)
        n_rings = len(rings)
        lines = []
        for i in range(n_rings):
            lines.append(n + 1)
            lines.extend([i * n + j for j in range(n)])
            lines.append(i * n)  # close the loop
        poly = pv.PolyData(all_pts)
        # pv.PolyData(points) auto-creates a verts cell per point, which
        # VTK renders as visible point markers. Strip them so we get
        # pure lines.
        poly.verts = np.empty(0, dtype=np.int64)
        poly.lines = np.array(lines, dtype=np.int64)
        self._indicator_actor = self._pl.add_mesh(
            poly,
            color=_INDICATOR_COLOR,
            opacity=_INDICATOR_OPACITY,
            line_width=_INDICATOR_WIDTH,
            style="wireframe",
            render_points_as_spheres=False,
            point_size=0,
        )
        # Belt-and-braces: explicitly turn off vertex rendering on the
        # actor's property so VTK never draws point markers at the ring
        # vertices.
        try:
            self._indicator_actor.GetProperty().SetRenderPointsAsSpheres(False)
            self._indicator_actor.GetProperty().SetVertexVisibility(False)
            self._indicator_actor.GetProperty().SetPointSize(0)
        except Exception:
            pass

    def _add_point_indicator(
        self,
        center: tuple[float, float, float],
        radius: float = 1.0,
    ) -> None:
        """Small sphere marking a specific halo or galaxy position."""
        self._clear_indicator()
        sphere = pv.Sphere(
            radius=radius,
            center=center,
            theta_resolution=12,
            phi_resolution=12,
        )
        self._indicator_actor = self._pl.add_mesh(
            sphere,
            color=_INDICATOR_COLOR,
            opacity=_INDICATOR_OPACITY,
            style="wireframe",
            line_width=_INDICATOR_WIDTH,
        )

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Fit the full simulation box in view, centred on the box midpoint.

        In lightcone mode, frame the actual point-cloud bounds (a cone is not
        a cube) with an isometric 3/4 view instead of the box math."""
        self._clear_indicator()
        if self._lc_bounds is not None:
            # Lay the cone out horizontally: look straight down -Z so the
            # long radial (X) axis is horizontal and the observer→distance
            # direction reads left→right.
            self._frame(*self._lc_bounds)
            return
        self._frame(np.zeros(3), np.full(3, float(self._box_size)))

    def _frame(self, lo, hi) -> None:
        """Look down -Z at everything between two corners, the near face
        filling the view that the side panel or rail leaves clear."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        w, h = self._pl.window_size
        cover = _PANEL_PX if self._panel_open else 2 * _RAIL_PX
        free_w = max(w - cover, w / 2)
        t = float(np.tan(np.radians(self._pl.camera.view_angle / 2.0)))
        cx, cy, cz = (lo + hi) / 2.0
        dx, dy = (hi - lo)[:2] / 2.0 / _FILL
        d = max(dx / free_w, dy / h) * h / t + hi[2] - cz
        self._pl.camera_position = [
            (cx, cy, cz + d),
            (cx, cy, cz),
            (0.0, 1.0, 0.0),
        ]
        self._set_view_shift()
        self._pl.renderer.ResetCameraClippingRange()

    def cover_px(self) -> int:
        """Pixels on the right of the view the side panel covers."""
        return _PANEL_PX if self._panel_open else 0

    def _set_view_shift(self) -> None:
        """Centre the picture in the clear view. The camera stays put, so
        everything still turns about what it is looking at."""
        w = self._pl.window_size[0]
        self._pl.camera.SetWindowCenter(self.cover_px() / w, 0.0)

    def set_panel(self, is_open: bool) -> None:
        """The side panel opened or closed."""
        self._panel_open = is_open
        self._set_view_shift()

    def focus_on_boxes(
        self,
        regions: list[tuple[float, float, float, float]],
    ) -> None:
        """Frame one or more simulation boxes.

        regions: list of (offset_x, offset_y, offset_z, box_size).
        A single box with zero offset reproduces the same view as reset().
        """
        if not regions:
            return
        xmin = min(ox for ox, oy, oz, bs in regions)
        xmax = max(ox + bs for ox, oy, oz, bs in regions)
        ymin = min(oy for ox, oy, oz, bs in regions)
        ymax = max(oy + bs for ox, oy, oz, bs in regions)
        zmin = min(oz for ox, oy, oz, bs in regions)
        zmax = max(oz + bs for ox, oy, oz, bs in regions)
        self._frame((xmin, ymin, zmin), (xmax, ymax, zmax))

    def go_to_lightcone_observer(self) -> None:
        """Place the camera AT the observer (coordinate origin) looking
        outward along the cone axis, with the sky spread horizontally — as if
        standing at the observer and gazing out into the lightcone."""
        self._clear_indicator()
        if self._lc_bounds is None:
            return
        b = self._lc_bounds
        center = (b[0] + b[1]) / 2.0
        n = float(np.linalg.norm(center))
        if n < 1e-9:
            return
        self._pl.camera.position = (0.0, 0.0, 0.0)
        # Focal point AT the cone centre (not a unit step out): this keeps the
        # focal distance ~half the cone depth, so the trackball orbits around
        # the cone and VTK's clipping-range heuristic (which scales with the
        # focal distance) stays sane. A focal point ~1 Mpc from the camera —
        # as before — made the near plane collapse and geometry pop in/out of
        # the far clip whenever the user rotated or panned.
        self._pl.camera.focal_point = tuple(center)  # look outward at the cone
        # +Z up puts the (wider) Y sky-extent left→right, so the cone opens
        # out horizontally in front of the viewer.
        self._pl.camera.up = (0.0, 0.0, 1.0)
        self._pl.renderer.ResetCameraClippingRange()

    def go_to_box_center(
        self,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        box_size: float | None = None,
    ) -> None:
        """Place the camera AT the active box centre, looking along +z."""
        self._clear_indicator()
        bs = box_size if box_size is not None else self._box_size
        ox, oy, oz = offset
        half = bs / 2.0
        cx, cy, cz = ox + half, oy + half, oz + half
        self._pl.camera.focal_point = (cx, cy, cz + 1.0)
        self._pl.camera.position = (cx, cy, cz)
        self._pl.camera.up = (0.0, 1.0, 0.0)

    # ------------------------------------------------------------------
    # Keyboard fly movement
    # ------------------------------------------------------------------

    def fly(self, direction: str, step_frac: float = 0.012) -> None:
        """Translate the camera (and its focal point) one step in a view-
        relative direction. Because both move together this is a true fly —
        it carries the camera through the box centre and out the far side,
        unlike trackball dolly/orbit which stall at the focal point.

        direction: 'forward' | 'back' | 'left' | 'right' | 'up' | 'down'.
        """
        cam = self._pl.camera
        pos = np.array(cam.position, dtype=np.float64)
        focal = np.array(cam.focal_point, dtype=np.float64)

        view = focal - pos
        nv = np.linalg.norm(view)
        if nv < 1e-9:
            return
        view /= nv
        up = np.array(cam.up, dtype=np.float64)
        nu = np.linalg.norm(up)
        up = up / nu if nu > 1e-9 else np.array([0.0, 1.0, 0.0])
        right = np.cross(view, up)
        nr = np.linalg.norm(right)
        right = right / nr if nr > 1e-9 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, view)  # re-orthonormalise

        basis = {
            "forward": view,
            "back": -view,
            "right": right,
            "left": -right,
            "up": up,
            "down": -up,
        }
        d = basis.get(direction)
        if d is None:
            return

        delta = d * (self._box_size * float(step_frac))
        cam.position = tuple(pos + delta)
        cam.focal_point = tuple(focal + delta)

    def go_to_coords(
        self,
        x: float,
        y: float,
        z: float,
        distance: float = 5.0,
    ) -> None:
        """Point camera at (x, y, z) from a given standoff distance, and
        draw a wireframe sphere of radius `distance` at the target so the
        focus region is visible (matches the Box-mode wireframe convention)."""
        self._pl.camera.focal_point = (x, y, z)
        self._pl.camera.position = (x, y, z + distance)
        self._pl.camera.up = (0.0, 1.0, 0.0)
        self._add_sphere_indicator((x, y, z), distance)

    def go_to_halo(self, halo_idx: int, distance: float = 5.0) -> None:
        """Fly to the halo at halo_idx and mark it with a red circle."""
        pos = self._halo_index.position_of(halo_idx)
        cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
        self._pl.camera.focal_point = (cx, cy, cz)
        self._pl.camera.position = (cx, cy, cz + distance)
        self._pl.camera.up = (0.0, 1.0, 0.0)
        self._add_circle_indicator((cx, cy, cz), distance * 0.015)

    def go_to_nearest_halo(
        self,
        x: float,
        y: float,
        z: float,
        distance: float = 5.0,
    ) -> int:
        idx = self._halo_index.nearest((x, y, z))
        self.go_to_halo(idx, distance)
        return idx

    def go_to_galaxy(self, galaxy_idx: int, radius: float = 3.0) -> tuple:
        """Fly to galaxy_idx; camera sits on the sphere surface looking inward.

        A red circle marks the galaxy position. No sphere shown.
        Returns (cx, cy, cz) so callers can apply a focus sphere.
        """
        if self._galaxy_positions is None or len(self._galaxy_positions) == 0:
            return (0.0, 0.0, 0.0)
        pos = self._galaxy_positions[galaxy_idx]
        cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])

        self._pl.camera.focal_point = (cx, cy, cz)
        self._pl.camera.position = (cx, cy, cz + radius)
        self._pl.camera.up = (0.0, 1.0, 0.0)

        self._add_circle_indicator((cx, cy, cz), radius * 0.015)
        return (cx, cy, cz)

    def _add_circle_indicator(
        self,
        center: tuple[float, float, float],
        radius: float,
    ) -> None:
        """The selection ring on the target (fixed size on screen)."""
        self.marker.set_target(center)

    def zoom_to_radius(
        self,
        center: tuple[float, float, float],
        radius: float,
    ) -> None:
        """Frame a sphere of the given radius and draw a wireframe sphere indicator."""
        cx, cy, cz = center
        fov_rad = np.deg2rad(self._pl.camera.view_angle)
        distance = radius / np.tan(fov_rad / 2.0) * 1.2
        self._pl.camera.focal_point = center
        self._pl.camera.position = (cx, cy, cz + distance)
        self._pl.camera.up = (0.0, 1.0, 0.0)
        self._add_sphere_indicator(center, radius)

    def zoom_to_box(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        zmin: float,
        zmax: float,
    ) -> None:
        """Frame an axis-aligned sub-box and draw a wireframe box indicator."""
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        cz = (zmin + zmax) / 2.0
        radius = max(xmax - xmin, ymax - ymin, zmax - zmin) / 2.0
        fov_rad = np.deg2rad(self._pl.camera.view_angle)
        distance = radius / np.tan(fov_rad / 2.0) * 1.2
        self._pl.camera.focal_point = (cx, cy, cz)
        self._pl.camera.position = (cx, cy, cz + distance)
        self._pl.camera.up = (0.0, 1.0, 0.0)
        self._add_box_indicator(xmin, xmax, ymin, ymax, zmin, zmax)
