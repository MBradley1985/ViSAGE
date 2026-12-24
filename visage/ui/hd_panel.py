"""HD galaxy mode's controllers: the star field around an isolated object,
the HD galaxy and group builds, and the labels on their parts.

Built by build_navigation_panel, which passes in what this uses of its own."""

from __future__ import annotations

import asyncio
import time


def build(
    server,
    scene,
    *,
    _push,
    state,
    ctrl,
    _GALAXY_GO_RADIUS,
    _clear_draw_widgets,
):
    # ------------------------------------------------------------------
    # Star field — decorative stars around an isolated object
    # ------------------------------------------------------------------

    _sparkle_target: dict = {"center": None, "radius": 0.0}

    def _stop_sparkles() -> None:
        if scene.camera.has_sparkles:
            scene.camera.clear_sparkles()
            _push()

    def _start_sparkles(center, radius: float, extent: float = 0.0) -> None:
        scene.camera.add_sparkles(center, float(radius), extent=float(extent))
        _push()

    # What Isolate holds, by GalaxyIndex: rows differ between snapshots.
    _isolated: dict = {"gid": None, "halo": False, "centre": None}

    def _isolate_follow_camera(centre, extent: float) -> None:
        """Move the camera with what Isolate holds, keeping the user's view
        of it, and back off if a group has spread out of the frame.  (HD
        frames its own.)"""
        import numpy as np

        old = _isolated["centre"]
        _isolated["centre"] = centre
        if old is None or state.hd_active:
            return
        cam = scene.plotter.camera
        shift = centre - old
        pos = np.asarray(cam.position, float) + shift
        focal = np.asarray(cam.focal_point, float) + shift
        back = pos - focal
        dist = float(np.linalg.norm(back))
        half = np.tan(np.deg2rad(cam.view_angle) / 2.0)
        need = 1.6 * extent / half
        if dist > 1e-9 and dist < need:
            pos = focal + back * (need / dist)
        cam.focal_point = tuple(float(v) for v in focal)
        cam.position = tuple(float(v) for v in pos)
        scene.plotter.renderer.ResetCameraClippingRange()

    def _isolate_follow(snap) -> None:
        """Isolate the same galaxy or group at this snapshot."""
        import numpy as np
        from visage.utils.group_info import member_indices

        gid = _isolated["gid"]
        if not state.isolate_active or gid is None or scene.is_lightcone:
            return
        # Past a merger, the galaxy it merged into.
        here = ctrl.sel_followed(gid, snap)
        _, galaxies = scene.active_model.loader.get(snap)
        hit = (
            np.flatnonzero(galaxies.galaxy_id == here)
            if here is not None
            else np.zeros(0, int)
        )
        if len(hit) == 0:
            scene.set_focus_indices([], [])
            return
        row = int(hit[0])
        rows = np.array([row], dtype=np.int64)
        halos = []
        off = scene.active_model.offset
        if _isolated["halo"] and np.any(galaxies.central_id):
            rows = member_indices(galaxies, row)
            lead = np.flatnonzero(
                galaxies.galaxy_id == galaxies.central_id[row]
            )
            if len(lead):
                host = ctrl.sel_host_halo(
                    snap, galaxies.positions[int(lead[0])] + off
                )
                halos = [] if host is None else [host]
        scene.set_focus_indices(halos, rows)
        centre, extent = _isolate_reach(galaxies, rows)
        _isolate_follow_camera(centre, extent)
        scene.camera.move_sparkle_clearing(centre, extent)

    def _isolate_reach(galaxies, rows):
        """Centre of the isolated galaxies and how far they reach from it."""
        import numpy as np

        pts = galaxies.positions[rows] + scene.active_model.offset
        centre = pts.mean(axis=0)
        return centre, float(np.linalg.norm(pts - centre, axis=1).max())

    scene.register_snap_change_callback(_isolate_follow)

    @state.change("isolate_active")
    def on_isolate_active_change(isolate_active=False, **_):
        """Stars vanish the moment Isolate is dropped — by the Isolate
        button itself, by Focus/Centre/Reset Camera, or by anything else
        that clears the isolate state."""
        if not isolate_active:
            _stop_sparkles()
            _stop_hd()

    # Go and Isolate put the camera GO_DISTANCE (Mpc/h) from the selection:
    # the galaxy, or in the card's "Halo + group" context the halo and its
    # group.  (Go inside HD flies to the galaxy in close-up instead.)
    GO_DISTANCE = 3.0

    def _selection_targets(halos, galaxies):
        """(halo indices, galaxy indices) of what's selected: the galaxy,
        or in halo context the halo with every galaxy of its FOF group."""
        import numpy as np
        from visage.utils.group_info import member_indices

        try:
            hidx = int(state.nav_halo_idx)
        except (TypeError, ValueError):
            hidx = -1
        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            gidx = -1
        if _halo_context() and 0 <= hidx < halos.count:
            gal = np.array([], dtype=np.int64)
            if 0 <= gidx < galaxies.count:
                gal = (
                    member_indices(galaxies, gidx)
                    if np.any(galaxies.central_id)
                    else np.array([gidx], dtype=np.int64)
                )
            return [hidx], gal
        if 0 <= gidx < galaxies.count:
            return [], np.array([gidx], dtype=np.int64)
        if 0 <= hidx < halos.count:
            return [hidx], np.array([], dtype=np.int64)
        return [], np.array([], dtype=np.int64)

    def _frame_targets(halos, galaxies, halo_indices, gal_indices):
        """Point the camera at the selection from GO_DISTANCE away, looking
        down -z: centred on the galaxy, or on the halo and its group.
        Returns (centre, view half-width) in world units, or None."""
        import numpy as np

        off = scene.active_model.offset
        try:
            pts = []
            if halo_indices:
                pts.append(halos.positions[halo_indices] + off)
            if len(gal_indices):
                pts.append(galaxies.positions[gal_indices] + off)
            pts = np.vstack(pts)
            center = pts.mean(axis=0) if halo_indices else pts[0]
            cam = scene.plotter.camera
            # Back far enough for a whole group, with sky around it.
            extent = float(np.linalg.norm(pts - center, axis=1).max())
            half = np.tan(np.deg2rad(cam.view_angle) / 2.0)
            dist = max(GO_DISTANCE, 1.6 * extent / half)
            radius = dist * half
            cx, cy, cz = (float(c) for c in center)
            cam.focal_point = (cx, cy, cz)
            cam.position = (cx, cy, cz + dist)
            cam.up = (0.0, 1.0, 0.0)
            scene.plotter.renderer.ResetCameraClippingRange()
            _sparkle_target["center"] = (cx, cy, cz)
            _sparkle_target["radius"] = radius
            _sparkle_target["extent"] = extent
            return (cx, cy, cz), radius
        except Exception:
            _sparkle_target["center"] = None
            return None

    @ctrl.set("go_frame")
    def on_go_frame():
        """The card's Go: fly to the selection, GO_DISTANCE away as Isolate
        is, everything else within the usual 10 Mpc/h focus sphere still
        shown."""
        if bool(state.isolate_active):
            # Isolate stays on: it moves to the new selection.
            _isolate_selection()
            return
        halos, galaxies = scene.active_model.loader.get(scene.current_snap)
        halo_indices, gal_indices = _selection_targets(halos, galaxies)
        framed = _frame_targets(halos, galaxies, halo_indices, gal_indices)
        if framed is None:
            _push()
            return
        center, _ = framed
        state.sel_zoom = 0
        scene.set_focus_sphere(center, _GALAXY_GO_RADIUS)
        state.focus_active = True
        state.isolate_active = False
        _push()

    @ctrl.set("toggle_isolate")
    def on_toggle_isolate():
        """Isolate what's selected: the galaxy, or (in the selection's
        halo context) the halo with every galaxy of its FOF group.

        Like Focus, but the keep-set is the selected object itself rather
        than a sphere/box around it: every other halo and galaxy is
        hidden, and the camera is framed so what survives is in view.
        """
        if not state.isolate_active and (
            state.track_ready or state.track_busy
        ):
            return  # a track and Isolate don't go together
        if bool(state.isolate_active):
            # Turning OFF — drop the mask entirely.
            _clear_draw_widgets()
            state.isolate_active = False
            state.focus_active = False
            scene.clear_focus()
            _push()
            return
        _isolate_selection()

    def _isolate_selection() -> None:
        """Isolate what's selected (Isolate's "on", and where it moves when
        the selection changes while on)."""

        halos, galaxies = scene.active_model.loader.get(scene.current_snap)
        halo_indices, gal_indices = _selection_targets(halos, galaxies)
        if not halo_indices and len(gal_indices) == 0:
            _push()
            return

        scene.set_focus_indices(
            halo_indices=halo_indices, galaxy_indices=gal_indices
        )
        gid = ctrl.sel_galaxy()
        ctrl.sel_followed(gid, scene.current_snap)  # where its trail starts
        _isolated.update(
            gid=gid,
            halo=bool(halo_indices),
            centre=(
                _isolate_reach(galaxies, gal_indices)[0]
                if len(gal_indices)
                else None
            ),
        )
        # Frame what survived (as Go does).
        _frame_targets(halos, galaxies, halo_indices, gal_indices)

        # Isolating IS a focus region — the galaxy layer draws its
        # disk/bulge inner layers off the focus mask either way — so the
        # Focus button reflects that rather than reading "off" while a
        # focus mask is plainly in force.
        state.focus_active = True
        state.isolate_active = True
        if _sparkle_target["center"] is not None:
            _start_sparkles(
                _sparkle_target["center"],
                _sparkle_target["radius"],
                _sparkle_target["extent"],
            )
        _push()

    # ------------------------------------------------------------------
    # HD galaxy — a detailed procedural 3D model of the selected galaxy
    # ------------------------------------------------------------------

    # "mode": what HD is showing -- "galaxy" (one galaxy) or "halo" (every
    # member of a pair, group or cluster).
    _hd: dict = {
        "layer": None,
        "group": None,
        "mode": None,
        "built_snap": None,  # the snapshot the HD model shows
        "lead": None,  # catalogue index of the halo's central
        "build": None,  # token of the build in progress (None: cancelled)
        "futs": [],  # its pending futures
        "cache": None,  # recent builds (BuildCache)
        "pre": None,  # background build: {"key", "task"}
        "pre_tok": None,  # the selection a background build waits on
        "nb_tok": None,  # the neighbouring-snapshot builds in progress
    }

    # HD shares the memory cap (visage.utils.budget): while it is open the
    # snapshot caches keep only the snapshot in use, and HD's limit is what
    # the cap leaves (hd.settings.effective_mb).  The other snapshots come
    # back from disk, in the background, once HD closes.
    def _hd_memory(on: bool) -> None:
        from visage.parallel.loader import trim_caches
        from visage.utils import budget as _budget

        if bool(on) == _budget.hd_open():
            return
        _budget.set_hd_open(on)
        if on:
            trim_caches()
            import gc

            gc.collect()  # (the snapshots dropped, freed now)
            if _hd["cache"] is not None:
                from visage.hd.group import default_cache_budget

                _hd["cache"].set_budget(default_cache_budget())
            # If HD never opens (no selection, cancelled), give the
            # snapshots their room back.
            loop = _running_loop()
            if loop is not None:
                loop.call_later(
                    5.0,
                    lambda: _hd_memory(
                        bool(state.hd_building) or bool(state.hd_active)
                    ),
                )
        else:
            try:
                scene.active_model.loader.preload_all()
            except Exception:
                pass

    @state.change("hd_building", "hd_active")
    def _hd_memory_follows(**_):
        _hd_memory(bool(state.hd_building) or bool(state.hd_active))

    def _hd_cache():
        if _hd["cache"] is None:
            from visage.hd.group import BuildCache, default_cache_budget

            _hd["cache"] = BuildCache(default_cache_budget())
        return _hd["cache"]

    @ctrl.set("hd_settings_applied")
    def _hd_settings_applied():
        """The HD settings changed: resize the build cache (the models
        follow on the next build) and refresh the memory line."""
        from visage.hd.group import default_cache_budget

        if _hd["cache"] is not None:
            _hd["cache"].set_budget(default_cache_budget())
        _hd_memory_now()

    @ctrl.set("hd_memory_now")
    def _hd_memory_now():
        """Estimate of what HD holds now, for the settings card."""
        from visage.hd.group import TEXTURE_MB
        from visage.hd.settings import SETUP_MB

        grp = _hd["group"]
        live = grp.entries if grp is not None and grp.active else []
        qs = [
            e.get("quality")
            for e in live
            if e.get("prep") is not None and e.get("quality") in TEXTURE_MB
        ]
        mb = sum(TEXTURE_MB[q] for q in qs)
        if _hd["cache"] is not None:
            mb += _hd["cache"].nbytes / 1024**2
        if grp is not None or _hd["layer"] is not None:
            mb += SETUP_MB
        state.hd_set_mem_now = f"{mb / 1024:.1f} GB"
        state.hd_set_models_now = len(qs)

    def _hd_group():
        if _hd["group"] is None:
            from visage.hd.group import HDGroupLayer

            _hd["group"] = HDGroupLayer(scene.plotter)
        return _hd["group"]

    def _hd_current():
        return _hd["group"] if _hd["mode"] == "halo" else _hd["layer"]

    def _drop_layers() -> bool:
        """Clear the HD models; True if any was shown."""
        import gc

        dropped = False
        for lay in (_hd["layer"], _hd["group"]):
            if lay is not None and lay.active:
                lay.clear()
                dropped = True
        if dropped:
            # Their VTK objects sit in reference cycles, which Python's
            # collector rarely gets to (it counts objects, not their GPU
            # textures): collected now, or every HD view shown kept
            # ~0.5 GB (17 ms).
            gc.collect()
        return dropped

    def _stop_hd() -> None:
        """Drop the HD model(s) (Isolate's teardown calls this too)."""
        if _drop_layers():
            _push()
        _hd["mode"] = None
        _hd["built_snap"] = None
        if bool(state.hd_active):
            state.hd_gas = False  # the card's Gas button goes off with HD
        state.hd_active = False
        state.hd_labels = []

    def _hd_off() -> None:
        """HD button pressed while on: back out to the normal view of the
        selection -- Isolated if it was, else framed as Go frames it."""
        was_isolated = bool(_hd.get("was_isolated"))
        _clear_draw_widgets()
        state.isolate_active = False
        state.focus_active = False
        scene.clear_focus()
        _stop_hd()
        if was_isolated:
            _isolate_selection()
        else:
            on_go_frame()

    # ------------------------------------------------------------------
    # Components: labels on the parts of the HD galaxy (Galaxy context)
    # ------------------------------------------------------------------
    state.hd_labels_on = False
    state.hd_labels = []
    # The parts of the galaxy labelled now, chosen once per HD build and Gas
    # setting ("key"); the last thing sent.
    _lab = {"t": 0.0, "last": None, "key": None, "parts": []}

    def _hd_focus_layer():
        grp = _hd["group"]
        if grp is None or not grp.active:
            return None
        gid = _hd.get("focus_gid")
        for m in grp.members:
            if m.gal is not None and m.gal.galaxy_index == gid:
                return m
        return grp.members[0] if grp.members else None

    def _hd_labels_update(force: bool = False) -> None:
        """Project the focus galaxy's labelled parts to the screen: each
        part's point is fixed (labels.parts, chosen once), so only where
        the markers fall changes as the view moves; the key stays."""

        from visage.hd import labels

        show = (
            bool(state.hd_labels_on)
            and bool(state.hd_active)
            and not _halo_context()
        )
        lay = _hd_focus_layer() if show else None
        if lay is None:
            if state.hd_labels:
                state.hd_labels = []
                state.flush()
            _lab.update(last=None, key=None, parts=[])
            return
        now = time.monotonic()
        if not force and now - _lab["t"] < 0.03:
            return
        _lab["t"] = now
        key = (id(lay), id(lay.recipe), bool(state.hd_gas))
        if key != _lab["key"]:
            _lab["key"] = key
            _lab["parts"] = labels.parts(lay, bool(state.hd_gas))
        ren = scene.plotter.renderer
        w, h = scene.plotter.ren_win.GetSize()
        screen = []
        for part in _lab["parts"]:
            ren.SetWorldPoint(*labels.to_world(lay, part["point"]), 1.0)
            ren.WorldToDisplay()
            x, y, z = ren.GetDisplayPoint()
            screen.append(
                (
                    x,
                    h - y,
                    0.0 <= z <= 1.0
                    and 0.01 * w < x < 0.99 * w
                    and 0.01 * h < y < 0.99 * h,
                )
            )
        out = {
            "cats": [list(c) for c in labels.CATEGORIES],
            "items": [
                {
                    "t": p["name"],
                    "cat": p["cat"],
                    "text": p["text"],
                    "vis": bool(v),
                }
                for p, (_, _, v) in zip(_lab["parts"], screen, strict=True)
            ],
            "marks": labels.markers(screen, w, h),
        }
        if out != _lab["last"]:
            _lab["last"] = out
            state.hd_labels = out
            state.flush()

    from visage.utils import frame_delivery as _fd

    _fd.on_frame.append(lambda: _hd_labels_update())

    @state.change("hd_labels_on", "hd_active", "hd_gas", "sel_kind")
    def _on_labels_change(**_):
        if _halo_context() and bool(state.hd_labels_on):
            state.hd_labels_on = False
        _hd_labels_update(force=True)

    def _running_loop():

        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            return None

    @ctrl.set("toggle_hd_gas")
    def on_toggle_hd_gas():
        """The toolbar's HD: HD with its halo gas, together (the card keeps
        HD and Gas apart)."""
        if bool(state.hd_building):
            return
        on = not bool(state.hd_active)
        state.hd_gas = on
        on_toggle_hd()

    @ctrl.set("toggle_hd")
    def on_toggle_hd():
        """Isolate the selected galaxy and replace its dot with the HD model.

        Like Isolate, but every catalogue object is hidden and the galaxy
        is drawn from its SAGE properties: disk or elliptical, arms, bar,
        clusters, view-dependent dust, merger debris, ICL and
        (with the Gas box) its halo gas.  If the galaxy is in a pair, group
        or cluster, the whole halo is drawn: every member at its own place
        and spin, and close pairs raise tidal features.  Turning it off backs the camera out to the standard
        10 Mpc/h galaxy view; anything else that drops Isolate also removes
        it.

        In the app the builds run in worker processes while a message
        counts them; without a running event loop (tests, scripts) it
        builds in place.
        """
        if bool(state.hd_building):
            return
        if bool(state.hd_active):
            _hd_off()
            return
        if not bool(state.hd_available):
            state.notice_text = state.hd_unavailable or "HD needs a GPU."
            state.notice_color = "warning"
            state.notice_show = True
            return
        # Make HD's room in the memory cap before anything is planned.
        _hd_memory(True)
        # (HD isolates; turning it off goes back to Isolate only if it was.)
        _hd["was_isolated"] = bool(state.isolate_active)

        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            gidx = -1
        halos, galaxies = scene.active_model.loader.get(scene.current_snap)
        if not 0 <= gidx < galaxies.count:
            return

        if galaxies.stellar_mass[gidx] <= 0:
            return
        # Its halo (just the galaxy if alone, else the pair, group or
        # cluster) and its surroundings.
        _hd_build_group(
            galaxies,
            _group_members(galaxies, gidx),
            gidx,
            only_focus=not _halo_context(),
        )

    def _hd_frame(center, R, radius: float, keep_view: bool = False) -> None:
        """`radius` (h^-1 Mpc) filling the view, sparkles around it, Isolate
        engaged.  The camera looks from ~55 deg off the galaxy's spin axis,
        or (`keep_view`, for a group) along the current line of sight, so
        the members keep the layout they had in the normal view."""
        import numpy as np

        scene.camera._clear_indicator(keep_marker=True)  # old markers
        scene.camera._clear_member_indicators()
        cam = scene.plotter.camera
        dist = radius / np.tan(np.deg2rad(cam.view_angle) / 2.0) * 1.15
        if scene.is_lightcone:
            # As the observer sees it: along the line of sight from the
            # cone's apex (the inclination its photometry and dust used).
            view = scene.active_model.offset - np.asarray(center, float)
            view = view / max(np.linalg.norm(view), 1e-12)
            up = R[:, 2] - np.dot(R[:, 2], view) * view
            if np.linalg.norm(up) < 1e-3:
                up = np.cross(view, [1.0, 0.0, 0.0])
            up = up / np.linalg.norm(up)
        elif keep_view:
            view = np.subtract(cam.position, cam.focal_point)
            view = view / max(np.linalg.norm(view), 1e-12)
            up = cam.up
        else:
            e2, e3 = R[:, 1], R[:, 2]
            view = np.cos(np.deg2rad(55)) * e3 - np.sin(np.deg2rad(55)) * e2
            up = e3
        cx, cy, cz = (float(c) for c in center)
        cam.focal_point = (cx, cy, cz)
        cam.position = tuple(
            float(v) for v in np.asarray(center) + view * dist
        )
        cam.up = tuple(float(v) for v in up)
        scene.plotter.renderer.ResetCameraClippingRange()

        _sparkle_target["center"] = (cx, cy, cz)
        _sparkle_target["radius"] = max(radius, 1e-3)
        # The model reaches `radius`: clear the sky of all of it, as
        # Isolate does, or faint stars sit on its disk as dark specks.
        _sparkle_target["extent"] = radius
        state.focus_active = True
        state.isolate_active = True
        state.hd_active = True
        _start_sparkles(
            _sparkle_target["center"],
            _sparkle_target["radius"],
            _sparkle_target["extent"],
        )
        _push()

    def _group_members(galaxies, gidx):
        """The selected galaxy's FOF group (pair, group or cluster): member
        indices, central first then by stellar mass."""
        import numpy as np
        from visage.utils.group_info import member_indices

        if not np.any(galaxies.central_id):
            # No CentralGalaxyIndex in the catalogue: membership unknown.
            return np.array([gidx], dtype=np.int64)
        idx = member_indices(galaxies, gidx)
        idx = idx[galaxies.stellar_mass[idx] > 0]
        order = np.lexsort(
            (-galaxies.stellar_mass[idx], galaxies.gal_type[idx] != 0)
        )
        return idx[order]

    def _member_position(galaxies, i: int, ref: int):
        """World position of member `i`, at its periodic image nearest the
        group's central `ref` (a group straddling the box edge stays
        together); identical to the catalogue position otherwise."""
        import numpy as np

        p = np.asarray(galaxies.positions[i], float)
        if not scene.is_lightcone:
            box = float(scene.active_model.box_size)
            c = np.asarray(galaxies.positions[ref], float)
            d = p - c
            p = c + d - box * np.round(d / box)
        return p + scene.active_model.offset

    def _halo_context() -> bool:
        """The selection card's switch on "Halo + group"."""
        return state.has("sel_kind") and str(state.sel_kind) == "halo"

    # Background builds: the selected galaxy's HD before HD is pressed,
    # and (HD on) the same galaxy at the neighbouring snapshots.
    _HD_PREBUILD_DELAY = 0.7  # s after a selection settles

    # Build progress: each model's share of the work by its expected build
    # time (s, one worker; measured on an M-series Mac), the clock moving
    # the bar between completions at the rate seen so far.
    _HD_COST = {"full": 2.4, "group": 1.4, "lite": 0.6}

    def _hd_progress(entries, todo, sat_ctx=None) -> dict:
        """The work a build will do: each model, and (counted from the
        start) the jellyfish tails expected to be rebuilt afterwards --
        satellites with ram pressure (tail_gains settles which)."""

        costs = [_HD_COST.get(entries[k]["quality"], 1.0) for k in todo]
        cost = dict(zip(todo, costs, strict=True))
        tails = [k for k in todo if "ram" in (sat_ctx or {}).get(k, {})]
        tail_cost = float(sum(cost[k] for k in tails))
        return {
            "t0": time.monotonic(),
            "total": (float(sum(costs)) + tail_cost) or 1.0,
            "cost": cost,
            "done": 0.0,
            "n_done": 0,
            "n": len(todo) + len(tails),
            "tails": (len(tails), tail_cost),
        }

    def _hd_progress_tails(prog, gains) -> None:
        """The tail rebuilds tail_gains settled on, in place of the
        expected ones."""
        n0, c0 = prog.get("tails", (0, 0.0))
        prog["total"] += sum(prog["cost"].get(k, 1.0) for k in gains) - c0
        prog["n"] += len(gains) - n0
        prog["tails"] = (len(gains), 0.0)

    async def _hd_progress_ticker(prog, token, word) -> None:
        """Move the build card's bar until the build ends: completed
        models' share, and between completions the clock (at the rate so
        far, or the expected one), never past 95% until it is done."""
        import time

        try:
            from visage.hd.group import pool

            workers = max(1, int(getattr(pool(), "_max_workers", 1)))
        except Exception:
            workers = 1
        shown = 0.0
        while _hd["build"] is token and bool(state.hd_building):
            el = time.monotonic() - prog["t0"]
            done = prog["done"] / prog["total"]
            if prog["done"] > 0:
                expect = el * prog["total"] / prog["done"]
            else:
                expect = max(
                    prog["total"] / min(workers, max(prog["n"], 1)),
                    max(prog["cost"].values(), default=1.0),
                )
            est = min(el / max(expect, 1e-3), 0.95)
            shown = max(shown, done, est)
            pct = int(100 * min(shown, 0.95))
            text = f"Building HD {word}… {prog['n_done']}/{prog['n']}"
            if pct != state.hd_percent or text != state.hd_progress:
                state.hd_percent = pct
                state.hd_progress = text
                state.flush()
            await asyncio.sleep(0.2)

    def _hd_prebuild_start(key, todo, args, entries, sat_ctx) -> None:

        loop = _running_loop()
        if loop is None:
            return
        pre = _hd.get("pre")
        if pre and not pre["task"].done():
            if pre["key"] == key:
                return
            pre["task"].cancel()
        from visage.hd.group import pool, tail_gains

        async def run():
            try:
                try:
                    ex = pool()
                except Exception:
                    ex = None

                async def _prep(k):
                    r = await loop.run_in_executor(ex, *args(k))
                    prog["done"] += prog["cost"].get(k, 0.0)
                    prog["n_done"] += 1
                    return r

                res = await asyncio.gather(*[_prep(k) for k in todo])
                for k, r in zip(todo, res, strict=True):
                    entries[k]["prep"] = r
                # Jellyfish tails rebuilt brighter, in parallel (and
                # counted in the work a waiting build card shows).
                gains = tail_gains(entries, sat_ctx)
                for k, gain in gains.items():
                    sat_ctx[k]["tail_gain"] = gain
                _hd_progress_tails(prog, gains)
                redo = list(gains)
                res = await asyncio.gather(*[_prep(k) for k in redo])
                for k, r in zip(redo, res, strict=True):
                    entries[k]["prep"] = r
                _hd_cache().put(key, [entries[k]["prep"] for k in todo])
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # a background build failing just means no head start

        prog = _hd_progress(entries, todo, sat_ctx)
        _hd["pre"] = {
            "key": key,
            "task": loop.create_task(run()),
            "prog": prog,
        }

    def _hd_prebuild_selected() -> None:
        """Build the selected galaxy's HD in the background (not shown)."""
        if (
            not bool(state.hd_available)
            or bool(state.hd_active)
            or bool(state.hd_building)
            or bool(getattr(state, "is_playing", False))
        ):
            return
        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            return
        try:
            _, galaxies = scene.active_model.loader.get(scene.current_snap)
        except Exception:
            return
        if not 0 <= gidx < galaxies.count or galaxies.stellar_mass[gidx] <= 0:
            return
        _hd_build_group(
            galaxies,
            _group_members(galaxies, gidx),
            gidx,
            only_focus=not _halo_context(),
            prebuild=True,
        )

    @state.change("nav_gal_idx", "sel_kind")
    def _on_selection_prebuild(**_):
        loop = _running_loop()
        if loop is None or not bool(state.hd_available):
            return
        tok = _hd["pre_tok"] = object()

        def fire():
            if _hd.get("pre_tok") is tok:
                _hd_prebuild_selected()

        loop.call_later(_HD_PREBUILD_DELAY, fire)

    def _hd_prebuild_neighbours() -> None:
        """HD on: build the same galaxy at the previous and next snapshots
        in the background, so stepping through time in HD is instant."""

        import numpy as np

        loop = _running_loop()
        gid = _hd.get("focus_gid")
        if loop is None or gid is None or scene.is_lightcone:
            return
        base = scene.current_snap
        model = scene.active_model
        tok = _hd["nb_tok"] = object()

        async def run():
            for sn in (base + 1, base - 1):
                if _hd.get("nb_tok") is not tok or not bool(state.hd_active):
                    return
                if not 0 <= sn < scene._snap_table.count:
                    continue
                try:
                    _, gals = await loop.run_in_executor(
                        None, model.loader.get, sn
                    )
                except Exception:
                    continue
                if _hd.get("nb_tok") is not tok or not bool(state.hd_active):
                    return
                hit = np.flatnonzero(gals.galaxy_id == gid)
                if not len(hit) or gals.stellar_mass[hit[0]] <= 0:
                    continue
                gidx = int(hit[0])
                members = _group_members(gals, gidx)
                only = not _halo_context()
                # Its members read in a thread: the view keeps drawing.
                try:
                    got = await loop.run_in_executor(
                        None, _hd_gather, gals, members, gidx, only, sn
                    )
                except Exception:
                    continue
                if _hd.get("nb_tok") is not tok or not bool(state.hd_active):
                    return
                _hd_build_group(
                    gals,
                    members,
                    gidx,
                    only_focus=only,
                    prebuild=True,
                    snap=sn,
                    gathered=got,
                )
                pre = _hd.get("pre")
                if pre is not None:
                    try:
                        await asyncio.shield(pre["task"])
                    except Exception:
                        pass

        loop.create_task(run())

    def _hd_gather(galaxies, idx, focus, only_focus, snap) -> dict:
        """The members of an HD build (their galaxies read from the files,
        positions, plan, tidal partners and satellite context) and its key
        in the build cache.  Reads only, so a background build runs it in
        a thread (a 177-member cluster: ~3 s off the event loop)."""

        import numpy as np

        from visage.hd.adapter import sage_galaxy_from_snapshot, spin_vector
        from visage.hd.group import (
            cap_quality,
            plan,
            satellite_context,
            tidal_partners,
        )

        h = float(scene._cfg.hubble_h)
        cosmo = (scene._snap_table, float(scene._cfg.omega))
        # The members' star-formation histories, annuli and SED, each in
        # one read.
        from visage.hd.adapter import prefetch_rows, prefetch_sfh

        prefetch_sfh(galaxies, idx, scene._snap_table, h, cosmo[1])
        prefetch_rows(galaxies, idx, h)
        lead = int(idx[0])

        # Positions at the periodic images nearest the central (a group
        # straddling the box edge stays together).
        off = scene.active_model.offset
        d = galaxies.positions - galaxies.positions[lead]
        if not scene.is_lightcone:
            box = float(scene.active_model.box_size)
            d = d - box * np.round(d / box)
        allpos = galaxies.positions[lead] + d + off

        def entry(k, role, quality, gal=None):
            return {
                "idx": int(k),
                "gal": (
                    gal
                    if gal is not None
                    else sage_galaxy_from_snapshot(galaxies, int(k), h, *cosmo)
                ),
                "center": allpos[int(k)],
                "spin": spin_vector(galaxies, int(k)),
                "prep": None,
                "role": role,
                "quality": quality,
            }

        gals = [
            sage_galaxy_from_snapshot(galaxies, int(k), h, *cosmo) for k in idx
        ]
        group_q = plan(gals)
        if focus is not None:
            # The selected galaxy is always a model, however far down
            # the group's mass ranking it is.
            for j, k in enumerate(idx):
                if int(k) == int(focus) and group_q[j] in (None, "lite"):
                    group_q[j] = cap_quality("group")
        entries = [
            entry(k, "member", q, g)
            for k, q, g in zip(idx, group_q, gals, strict=True)
        ]
        partners = tidal_partners(entries, h)
        sat_ctx = satellite_context(entries, h)
        if only_focus and focus is not None:
            # Galaxy context: HD draws just the selected galaxy, at its true
            # size and own exposure -- its group still sets its context
            # (tidal features, a jellyfish tail), worked out above.
            k = next(
                (j for j, e in enumerate(entries) if e["idx"] == int(focus)),
                0,
            )
            one = dict(entries[k], quality="full")
            partners = {0: partners.get(k, [])}
            sat_ctx = {0: sat_ctx[k]} if k in sat_ctx else {}
            entries = [one]
        todo = [k for k, e in enumerate(entries) if e["quality"]]
        # Built a moment ago (HD off and on, back to the same group)?
        key = (
            scene.active_model.name,
            scene.current_snap if snap is None else int(snap),
            tuple((entries[k]["idx"], entries[k]["quality"]) for k in todo),
        )
        return {
            "entries": entries,
            "partners": partners,
            "sat_ctx": sat_ctx,
            "todo": todo,
            "key": key,
        }

    def _hd_build_group(
        galaxies,
        idx,
        focus: int | None = None,
        only_focus: bool = False,
        prebuild: bool = False,
        snap: int | None = None,
        gathered: dict | None = None,
    ) -> None:
        """HD for the selected galaxy's halo.

        Every member of the group (just the galaxy, if it is alone) at its
        own position and spin, and tidal bridges and tails between close
        pairs.
        The halo's gas is on the Gas box.

        `prebuild`: only build it, quietly in the background, into the
        build cache (for snapshot `snap`, default the current one), so
        pressing HD (or stepping to that snapshot in HD) is instant;
        `gathered`: its members, gathered already (_hd_gather)."""

        from visage.hd.group import pool, prepare_member, tail_gains

        h = float(scene._cfg.hubble_h)
        lead = int(idx[0])
        if not prebuild:
            _hd["lead"] = lead
            # The galaxy HD is built for, by GalaxyIndex: changing snapshot
            # finds it again and rebuilds HD there.
            f = lead if focus is None else int(focus)
            gid = int(galaxies.galaxy_id[f]) if galaxies.count > f else 0
            _hd["focus_gid"] = gid if gid else None
        g = gathered or _hd_gather(galaxies, idx, focus, only_focus, snap)
        entries, partners, sat_ctx = g["entries"], g["partners"], g["sat_ctx"]
        todo, key = g["todo"], g["key"]
        cached = _hd_cache().get(key)
        if not prebuild:
            # A background build of something else would only slow this one.
            pre = _hd.get("pre")
            if pre and pre["key"] != key and not pre["task"].done():
                pre["task"].cancel()
        if cached is not None and not prebuild:
            for k, prep in zip(todo, cached, strict=True):
                entries[k]["prep"] = prep
            _hd_show_group(entries, h, focus)
            _hd_prebuild_neighbours()
            return

        def args(k):
            e = entries[k]
            ctx = {
                "spin": e["spin"],
                "hubble_h": h,
                "partners": partners.get(k, []),
                **sat_ctx.get(k, {}),
            }
            return (prepare_member, e["gal"], e["quality"], ctx)

        if prebuild:
            if cached is None:
                _hd_prebuild_start(key, todo, args, entries, sat_ctx)
            return

        loop = _running_loop()
        if loop is None:
            for k in todo:
                fn, *a = args(k)
                entries[k]["prep"] = fn(*a)
            # Jellyfish tails the shared exposure dims: rebuilt brighter.
            for k, gain in tail_gains(entries, sat_ctx).items():
                sat_ctx[k]["tail_gain"] = gain
                fn, *a = args(k)
                entries[k]["prep"] = fn(*a)
            _hd_cache().put(key, [entries[k]["prep"] for k in todo])
            _hd_show_group(entries, h, focus)
            return

        state.hd_building = True
        _hd["build_snap"] = scene.current_snap
        n = len(todo)
        word = (
            "galaxy" if len(idx) == 1 else "pair" if len(idx) == 2 else "group"
        )
        state.hd_progress = f"Building HD {word}… 0/{n}"
        state.hd_percent = 0
        state.flush()

        token = _hd["build"] = object()

        async def _build():
            try:
                await asyncio.sleep(0.05)  # let the message reach the browser
                if _hd["build"] is not token:
                    return
                try:
                    ex = pool()
                except Exception:
                    ex = None

                async def _prep(k):
                    try:
                        return await loop.run_in_executor(ex, *args(k))
                    except Exception:
                        # A broken worker pool: build it here instead.
                        return await loop.run_in_executor(None, *args(k))

                async def _to_gpu():
                    """The last step, behind the card: textures to the
                    GPU (its own message, so the bar doesn't sit at 95%)."""
                    state.hd_progress = f"Drawing HD {word} on the GPU…"
                    state.hd_percent = 97
                    state.flush()
                    await asyncio.sleep(0.05)

                # Already being built in the background (selected a moment
                # ago)?  Wait for that instead of starting again (its
                # progress so far carries on in the card).
                pre = _hd.get("pre")
                if pre and pre["key"] == key and not pre["task"].done():
                    ticker = loop.create_task(
                        _hd_progress_ticker(pre["prog"], token, word)
                    )
                    try:
                        await asyncio.shield(pre["task"])
                    except Exception:
                        pass
                    ticker.cancel()
                    if _hd["build"] is not token:
                        return
                    hit = _hd_cache().get(key)
                    if hit is not None:
                        for k, prep in zip(todo, hit, strict=True):
                            entries[k]["prep"] = prep
                        await _to_gpu()
                        if _hd["build"] is not token:
                            return
                        _hd_show_group(entries, h, focus)
                        try:
                            scene.plotter.ren_win.Render()
                        except Exception:
                            pass
                        _hd_prebuild_neighbours()
                        return
                prog = _hd_progress(entries, todo, sat_ctx)
                ticker = loop.create_task(
                    _hd_progress_ticker(prog, token, word)
                )

                async def _counted(k):
                    r = await _prep(k)
                    prog["done"] += prog["cost"].get(k, 0.0)
                    prog["n_done"] += 1
                    return r

                futs = {asyncio.ensure_future(_counted(k)): k for k in todo}
                _hd["futs"] = list(futs)
                for fut in asyncio.as_completed(list(futs)):
                    try:
                        await fut
                    except asyncio.CancelledError:
                        ticker.cancel()
                        return
                    if _hd["build"] is not token:
                        ticker.cancel()
                        return  # cancelled
                for fut, k in futs.items():
                    entries[k]["prep"] = fut.result()
                # Jellyfish tails the shared exposure dims: rebuilt
                # brighter (one more build each, in parallel; added to the
                # work the bar counts).
                gains = tail_gains(entries, sat_ctx)
                for k, gain in gains.items():
                    sat_ctx[k]["tail_gain"] = gain
                _hd_progress_tails(prog, gains)
                redo = {k: asyncio.ensure_future(_counted(k)) for k in gains}
                _hd["futs"] = list(redo.values())
                for k, fut in redo.items():
                    entries[k]["prep"] = await fut
                    if _hd["build"] is not token:
                        ticker.cancel()
                        return
                ticker.cancel()
                _hd_cache().put(key, [entries[k]["prep"] for k in todo])
                await _to_gpu()
                if _hd["build"] is not token:
                    return
                _hd_show_group(entries, h, focus)
                # Upload the textures (and build their mipmaps) now, behind
                # the build card, rather than on the first frame after it
                # closes -- that first frame took ~0.4 s, a stutter just as
                # HD appeared.  (The app's background build only: in place,
                # e.g. tests on software OpenGL, a full render is slow.)
                try:
                    scene.plotter.ren_win.Render()
                except Exception:
                    pass
                _hd_prebuild_neighbours()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if _hd["build"] is token:
                    import traceback

                    traceback.print_exc()
                    if _hd["group"] is not None:
                        _hd["group"].clear()
                    _hd["mode"] = None
                    state.hd_active = False
                    state.notice_text = f"HD build failed: {exc}"
                    state.notice_color = "error"
                    state.notice_show = True
            finally:
                if _hd["build"] is token:
                    _hd["build"] = None
                    _hd["futs"] = []
                    state.hd_building = False
                    state.flush()

        loop.create_task(_build())

    # (a trigger: its card's button, in app.py, is built before this)
    @server.trigger("hd_cancel")
    @ctrl.set("hd_cancel")
    def _hd_cancel():
        """Cancel button on the build card: stop waiting for the build
        (members not yet started are dropped; ones mid-build finish in
        their worker and are thrown away)."""
        if not bool(state.hd_building):
            return
        _hd["build"] = None
        for fut in _hd["futs"]:
            fut.cancel()
        _hd["futs"] = []
        state.hd_building = False
        state.flush()

    @ctrl.set("hd_escape")
    def _hd_escape():
        """Esc: cancel a build, or leave HD."""
        if bool(state.hd_building):
            _hd_cancel()
        elif bool(state.hd_active):
            _hd_off()

    def _hd_retarget() -> bool:
        """HD is on and a galaxy it doesn't draw is selected: build HD for
        that one instead (as the HD button would).  True if it did."""
        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            return False
        _, galaxies = scene.active_model.loader.get(scene.current_snap)
        if not 0 <= gidx < galaxies.count or galaxies.stellar_mass[gidx] <= 0:
            return False
        if bool(state.hd_building):
            _hd_cancel()
        _drop_layers()
        _hd_build_group(
            galaxies,
            _group_members(galaxies, gidx),
            gidx,
            only_focus=not _halo_context(),
        )
        return True

    def _hd_go_to_member() -> bool:
        """If HD is on and the Galaxy index is one of the galaxies drawn in
        HD (a member or a neighbour), fly to it (keeping the view
        direction) and return True."""

        grp = _hd["group"]
        if _hd["mode"] != "halo" or grp is None or not grp.active:
            return False
        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            return False
        _, galaxies = scene.active_model.loader.get(scene.current_snap)
        if not 0 <= gidx < galaxies.count:
            return False
        center = _member_position(galaxies, gidx, int(_hd["lead"]))
        m = grp.member_at(center)
        if m is None:
            # A member drawn as a glow (past the group's N_HD): build it
            # on its own and add it to the scene, then fly there.
            e = grp.glow_entry(gidx)
            if e is None:
                return False
            _hd_build_extra(e)
            return True
        _hd_fly_to(m, center)
        return True

    def _hd_fly_to(m, center) -> None:
        """Fly to HD galaxy `m` at `center`, keeping the view direction."""
        import numpy as np

        cam = scene.plotter.camera
        view = np.subtract(cam.position, cam.focal_point)
        view = view / max(np.linalg.norm(view), 1e-12)
        dist = m.radius_world / np.tan(np.deg2rad(cam.view_angle) / 2.0) * 1.15
        cam.focal_point = tuple(float(v) for v in center)
        cam.position = tuple(float(v) for v in center + view * dist)
        scene.plotter.renderer.ResetCameraClippingRange()
        _push()

    def _hd_tags() -> None:
        """The card's HD tag per member: a model, a glow or an extra."""
        grp = _hd["group"]
        tags = {}
        if grp is not None and grp.active:
            for e in grp.entries:
                if e.get("idx") is None:
                    continue
                tags[int(e["idx"])] = (
                    "glow"
                    if e.get("layer") is None
                    else "HD extra" if e.get("extra") else "HD"
                )
        state.hd_member_tags = tags

    def _hd_build_extra(e) -> None:
        """Build glow entry `e` as an HD model (EXTRA_QUALITY), add it to
        the group on screen and fly to it."""

        from visage.hd.group import (
            EXTRA_QUALITY,
            cap_quality,
            pool,
            prepare_member,
        )

        quality = cap_quality(EXTRA_QUALITY)

        if bool(state.hd_building):
            return
        h = float(scene._cfg.hubble_h)
        ctx = {"spin": e["spin"], "hubble_h": h}

        def show(prep):
            grp = _hd["group"]
            if grp is None or not grp.active or e not in grp.entries:
                return
            e.update(prep=prep, quality=quality, extra=True)
            lay = grp.add_extra(e)
            _hd_tags()
            _hd_fly_to(lay, np.asarray(e["center"], float))

        import numpy as np

        loop = _running_loop()
        if loop is None:
            show(prepare_member(e["gal"], quality, ctx))
            return
        state.hd_building = True
        state.hd_progress = "Building HD galaxy… 0/1"
        state.hd_percent = 0
        state.flush()
        token = _hd["build"] = object()
        prog = _hd_progress({0: {"quality": quality}}, [0])

        async def run():
            ticker = loop.create_task(
                _hd_progress_ticker(prog, token, "galaxy")
            )
            try:
                try:
                    ex = pool()
                except Exception:
                    ex = None
                prep = await loop.run_in_executor(
                    ex, prepare_member, e["gal"], quality, ctx
                )
                ticker.cancel()
                if _hd["build"] is token:
                    state.hd_progress = "Drawing HD galaxy on the GPU…"
                    state.hd_percent = 97
                    state.flush()
                    await asyncio.sleep(0.05)
                    show(prep)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                state.notice_text = f"HD build failed: {exc}"
                state.notice_color = "error"
                state.notice_show = True
            finally:
                if _hd["build"] is token:
                    _hd["build"] = None
                    state.hd_building = False
                    state.flush()
                    _push()

        loop.create_task(run())

    def _hd_show_group(entries, h, focus: int | None = None) -> None:
        """Draw the built HD scene and frame it on what's selected: in
        the selection's halo context the whole group around its central;
        otherwise the selected galaxy itself (the rest of its group and
        its surroundings drawn around it)."""
        scene.set_focus_indices(halo_indices=[], galaxy_indices=[])
        grp = _hd_group()
        grp.show(entries, h, gas=bool(state.hd_gas))
        _hd_tags()
        _hd["mode"] = "halo"
        _hd["built_snap"] = _hd.get("build_snap", scene.current_snap)
        _hd["build_snap"] = None
        halo_ctx = state.has("sel_kind") and str(state.sel_kind) == "halo"
        target = None
        if not halo_ctx and focus is not None:
            target = next(
                (
                    e
                    for e in entries
                    if e.get("idx") == focus and e.get("layer")
                ),
                None,
            )
        keep = _hd.pop("keep_cam", None)
        if target is not None:
            lay = target["layer"]
            _hd_frame(
                lay._center,
                lay._R,
                lay.radius_world,
                keep_view=len(grp.members) > 1,
            )
            centre = lay._center
        else:
            # The group (zoom out for the halo gas).
            _hd_frame(
                grp.center,
                grp.basis,
                grp.radius_world,
                keep_view=len(grp.members) > 1,
            )
            centre = grp.center
        if keep is not None:
            import numpy as np

            # Rebuilt for a new snapshot: the same view of the galaxy as
            # before, wherever it has moved to.
            cam = scene.plotter.camera
            cam.focal_point = tuple(float(v) for v in centre)
            cam.position = tuple(float(v) for v in np.add(centre, keep[0]))
            cam.up = keep[1]
            scene.plotter.renderer.ResetCameraClippingRange()
            _push()

    def _hd_drop(*_) -> None:
        """HD shows one snapshot of one model: changing either drops it
        (as it drops Isolate), so nothing is left at stale positions."""
        if not bool(state.hd_active) and not bool(state.hd_building):
            return
        _hd_cancel()
        _clear_draw_widgets()
        state.isolate_active = False
        state.focus_active = False
        scene.clear_focus()
        _stop_hd()
        _push()

    # Following the galaxy through time: a snapshot change rebuilds HD for
    # the same galaxy (by GalaxyIndex) once the slider settles, keeping
    # the view.  Playback (pre-rendered frames) still leaves HD.
    _HD_FOLLOW_DELAY = 0.4  # s

    def _hd_follow(snap_num) -> None:
        import numpy as np

        if snap_num != state.snap_num:
            return  # superseded by a later change
        gid = _hd.get("focus_gid")
        _, galaxies = scene.active_model.loader.get(int(snap_num))
        hit = (
            np.flatnonzero(galaxies.galaxy_id == gid)
            if gid is not None
            else np.zeros(0, int)
        )
        if len(hit) == 0 or galaxies.stellar_mass[int(hit[0])] <= 0:
            _hd_drop()
            if gid is not None:
                state.notice_text = (
                    "HD: the galaxy isn't in this snapshot (not formed "
                    "yet, or merged)."
                )
                state.notice_color = "info"
                state.notice_show = True
            _push()
            return
        gidx = int(hit[0])
        cam = scene.plotter.camera
        keep = (
            np.subtract(cam.position, cam.focal_point),
            tuple(cam.up),
        )
        if bool(state.hd_building):
            _hd_cancel()
        _drop_layers()
        _hd["keep_cam"] = keep
        _hd_build_group(
            galaxies,
            _group_members(galaxies, gidx),
            gidx,
            only_focus=not _halo_context(),
        )

    @state.change("snap_num")
    def on_snap_change_hd(snap_num=None, **_):
        shown = _hd["built_snap"] if not state.hd_building else None
        building = _hd.get("build_snap") if state.hd_building else None
        ref = shown if shown is not None else building
        if ref is None or snap_num == ref:
            return
        playing = any(
            state.has(k) and bool(state[k])
            for k in ("is_playing", "playback_active")
        )
        if playing:
            _hd_drop()
            return
        if scene.is_lightcone:
            return  # the slider only cuts the (static) cone
        loop = _running_loop()
        if loop is None:
            _hd_follow(snap_num)
        else:
            loop.call_later(_HD_FOLLOW_DELAY, _hd_follow, snap_num)

    scene.register_model_change_callback(_hd_drop)
    ctrl.hd_drop = _hd_drop

    @ctrl.set("hd_pick_candidates")
    def _hd_pick_candidates():
        """(catalogue indices, world positions) of everything HD draws."""
        grp = _hd["group"]
        if _hd["mode"] != "halo" or grp is None or not grp.active:
            return None
        return grp.picks

    @state.change("hd_gas")
    def on_hd_gas_change(hd_gas=False, **_):
        lay = _hd_current()
        if lay is not None and lay.active:
            lay.set_gas(bool(hd_gas))
            _push()

    return {
        "_hd_go_to_member": _hd_go_to_member,
        "_hd_retarget": _hd_retarget,
        "on_go_frame": on_go_frame,
        "_hd_cancel": _hd_cancel,
        "_stop_hd": _stop_hd,
        "_stop_sparkles": _stop_sparkles,
    }
