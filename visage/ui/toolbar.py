from __future__ import annotations

import asyncio
import base64
import io
import os as _os

import numpy as np
from trame.widgets import html, vuetify3 as v3

from visage.scene.camera_motion import (
    MOTION_FPS,
    FramePacer,
    orbit_around,
    orbit_start_position,
    smooth_move,
)
from visage.parallel.loader import background_needed
from visage.scene.scene import Scene

_SPEED_ITEMS = [
    {"title": "0.1×", "value": 0.1},
    {"title": "0.25×", "value": 0.25},
    {"title": "0.5×", "value": 0.5},
    {"title": "0.75×", "value": 0.75},
    {"title": "1×", "value": 1},
    {"title": "2×", "value": 2},
    {"title": "5×", "value": 5},
]

_ROTATE_ITEMS = [
    {"title": "Off", "value": "off"},
    {"title": "CW  15°/s", "value": "cw_15"},
    {"title": "CW  30°/s", "value": "cw_30"},
    {"title": "CW  60°/s", "value": "cw_60"},
    {"title": "CCW 15°/s", "value": "ccw_15"},
    {"title": "CCW 30°/s", "value": "ccw_30"},
    {"title": "CCW 60°/s", "value": "ccw_60"},
]

_ROT_RATE_FPS = MOTION_FPS  # rotation render rate (paced by the wall clock)

# A flush only schedules the send: after sleep(0) the next blocking
# render starts before the message has left, so a card shown that way
# arrives with its own hide.  A real pause lets it out first.
_CARD_YIELD = 0.05
_FRAME_YIELD = 0.02

# All trame state variables that affect what a rendered frame looks like.
# Checked in _scene_hash() so the frame cache is invalidated when any of these
# change (filters, environment, box/sphere selection, options, etc.).
_SCENE_FILTER_VARS: tuple[str, ...] = (
    "filter_halo_mvir",
    "filter_halo_rvir",
    "filter_halo_vvir",
    "filter_halo_len",
    "filter_halo_vmax",
    "filter_halo_conc",
    "filter_halo_spin",
    "filter_gal_smass",
    "filter_gal_sfr",
    "filter_gal_ssfr",
    "filter_gal_coldgas",
    "filter_gal_bulge",
    "filter_gal_bt",
    "filter_gal_type",
    "filter_gal_bhmass",
    "filter_gal_ics",
    "filter_gal_h2",
    "filter_gal_cgmgas",
    "filter_gal_hotgas",
    "filter_gal_h1gas",
    "filter_gal_ejected",
    "filter_gal_outflow",
    "filter_gal_massload",
    "filter_gal_cooling",
    "filter_gal_heating",
    "filter_gal_diskrad",
    "filter_gal_bulgerad",
    "filter_gal_mb_mass",
    "filter_gal_mb_rad",
    "filter_gal_ib_mass",
    "filter_gal_ib_rad",
    "filter_gal_sfr_bulge",
    "filter_gal_sfr_disk",
    "filter_gal_sfr_blg_z",
    "filter_gal_sfr_dsk_z",
    "filter_gal_met_cg",
    "filter_gal_met_sm",
    "filter_gal_met_bm",
    "filter_gal_met_hg",
    "filter_gal_met_em",
    "filter_gal_met_ics",
    "filter_gal_met_cgm",
    "filter_gal_ffb",
    "filter_gal_cgm",
    "filter_gal_age",
    "env_show_field",
    "env_show_pairs",
    "env_show_group",
    "env_show_cluster",
)


def _parse_rotate(mode: str) -> tuple[float, float]:
    """Return (sign, deg_per_second) for a rotate_mode string, or (0, 0) for off."""
    if mode == "off":
        return 0.0, 0.0
    parts = mode.split("_")
    sign = 1.0 if parts[0] == "cw" else -1.0
    return sign, float(parts[1])


def build_toolbar(server, scene: Scene) -> None:
    state, ctrl = server.state, server.controller
    snap_count = scene._snap_table.count
    # Slider bounds — normally the full snap table, but a lightcone only spans
    # the snapshots actually present in the cone (snap_min..snap_max).
    snap_lo = int(getattr(scene.primary, "snap_min", 0))
    snap_hi = int(getattr(scene.primary, "snap_max", snap_count - 1))

    state.snap_num = scene.current_snap
    state.snap_label = scene.snap_label
    state.snap_info_z = ""
    state.snap_info_rest = ""

    @state.change("snap_label")
    def on_snap_label(snap_label="", **_):
        """The snapshot pill: its redshift, then snapshot, scale factor and
        the Universe's age at it (the run's own cosmology)."""
        import re

        m = re.search(
            r"Snap\s*(\d+).*z\s*=\s*([-\d.]+).*a\s*=\s*([\d.]+)",
            str(snap_label),
        )
        if not m:
            state.snap_info_z, state.snap_info_rest = str(snap_label), ""
            return
        from visage.hd.adapter import cosmic_time_gyr

        cfg = scene._cfg
        a = float(m.group(3))
        age = cosmic_time_gyr(
            a, float(cfg.hubble_h), float(getattr(cfg, "omega", 0.25))
        )
        state.snap_info_z = f"z = {float(m.group(2)):.2f}"
        state.snap_info_rest = (
            f"snap {int(m.group(1))} · a {a:.3f} · {age:.1f} Gyr"
        )

    on_snap_label(state.snap_label)
    state.snap_min = snap_lo
    state.snap_max = snap_hi
    state.play_speed = 1
    _snap_count = [
        snap_count
    ]  # mutable so closures stay current after model switch
    _snap_lo = [snap_lo]  # slider lower bound (0 for a box)
    _snap_hi = [snap_hi]  # slider upper bound (snap_count-1 for a box)
    state.is_playing = False
    state.is_reverse = False
    state.is_repeat = False
    state.rotate_mode = "off"
    state.speed_items = list(_SPEED_ITEMS)
    state.rotate_items = list(_ROTATE_ITEMS)

    @state.change("play_speed")
    def on_speed_typed(play_speed, **_):
        """A typed speed: a number (0.01-100), added to the list."""
        if isinstance(play_speed, (int, float)):
            return
        try:
            v = float(
                str(play_speed).replace("×", "").replace("x", "").strip()
            )
        except ValueError:
            state.play_speed = 1
            return
        v = float(np.clip(v, 0.01, 100.0))
        v = int(v) if v == int(v) else round(v, 3)
        if all(i["value"] != v for i in state.speed_items):
            items = state.speed_items + [{"title": f"{v:g}×", "value": v}]
            state.speed_items = sorted(items, key=lambda i: i["value"])
        state.play_speed = v

    state.flythrough_active = False
    # The loading card: snapshots loading into memory, or playback frames
    # being prepared, with a progress bar.
    state.load_card_show = False
    state.load_card_text = ""
    state.load_card_percent = 0
    state.load_card_skip = False  # offer "Continue now"
    # Pre-rendered playback: frames are rendered once on play, then flipped
    # through as images for stutter-free playback.
    state.playback_active = False  # showing pre-rendered frames
    state.playback_frame = ""  # current frame data URL
    state.prerender_busy = False  # rendering frames (full-viewport overlay)

    # Plain dict — direction/repeat flags read from the play coroutine
    _ctl = {"reverse": False, "repeat": False, "rotate_mode": "off"}

    # asyncio.Event drives pause/stop without relying on state-proxy reactivity.
    # Created lazily on first use so we bind to the running loop.
    _stop_evt: list[asyncio.Event | None] = [None]
    _play_task: list[asyncio.Task | None] = [None]
    _rotate_task: list[asyncio.Task | None] = [None]
    _flythrough_task: list[asyncio.Task | None] = [None]
    # While True, internal snapshot changes (the pre-render sweep) don't push
    # snap_num / snap_label to the client, so the slider and the redshift/scale
    # readout stay still during loading.
    _suppress_snap = [False]

    def _get_stop_evt() -> asyncio.Event:
        if _stop_evt[0] is None:
            _stop_evt[0] = asyncio.Event()
        return _stop_evt[0]

    def _on_snap_change(n):
        if _suppress_snap[0]:
            return
        state.update({"snap_num": n, "snap_label": scene.snap_label})

    scene.register_snap_change_callback(lambda n: _on_snap_change(n))

    def _on_model_change():
        new_count = scene._snap_table.count
        _snap_count[0] = new_count
        _snap_lo[0] = int(getattr(scene.active_model, "snap_min", 0))
        _snap_hi[0] = int(
            getattr(scene.active_model, "snap_max", new_count - 1)
        )
        _suppress_snap[0] = False  # cancel any in-flight prerender
        _frames["key"] = None
        _frames["data"] = {}
        _drop_full_frames()
        _preload_started[0] = False
        _preload_done[0] = False
        state.snap_min = _snap_lo[0]
        state.snap_max = _snap_hi[0]
        state.snap_num = scene.current_snap
        state.snap_label = scene.snap_label
        state.flush()

    scene.register_model_change_callback(_on_model_change)

    def _push():
        if hasattr(ctrl, "view_update"):
            ctrl.view_update()

    # ------------------------------------------------------------------
    # Slider
    # ------------------------------------------------------------------

    @state.change("snap_num")
    def on_snap_slider(snap_num, **_):
        if _play_task[0] is None or _play_task[0].done():
            scene.set_snapshot(int(snap_num))
            if _track_on():
                _track_view(int(snap_num))
            # A run that wrote only some snapshots: the slider settles on
            # the one shown (the nearest written).
            if int(snap_num) != scene.current_snap:
                state.snap_num = scene.current_snap
            state.snap_label = scene.snap_label
            state.flush()
            _push()

    # ------------------------------------------------------------------
    # Playback — driven by a single task + asyncio.Event for instant stop
    # ------------------------------------------------------------------

    # Per-snapshot frame cache + the camera/rotation/scene-state signature it's valid for.
    _frames: dict = {"key": None, "data": {}}
    # A built track: its frames sit in _frames under this key, so anything
    # that drops the cached frames also ends the track.
    _track: dict = {"order": [], "views": {}, "show": None}

    def _track_on() -> bool:
        return _frames["key"] == "track" and bool(_track["order"])

    def _track_view(snap: int) -> None:
        """Put the view on the track at ``snap``."""
        view = _track["views"].get(snap)
        if view is None:
            return
        centre, offset = view
        scene.camera.marker.set_target(centre)
        focus = scene._focus_region
        if focus is not None and focus["type"] == "sphere":
            scene.set_focus_sphere(tuple(centre), focus["radius"])
        if offset is not None:
            cam = scene.plotter.camera
            cam.focal_point = tuple(centre)
            cam.position = tuple(np.add(centre, offset))
            scene.plotter.renderer.ResetCameraClippingRange()
        if _track["show"] is not None:
            _track["show"](snap)

    def _scene_hash() -> int:
        """Integer fingerprint of all visual-affecting scene state.

        Covers every filter, environment, focus, visibility, opacity, and
        colour-mode setting so the frame cache is invalidated whenever any of
        those change — even when the camera hasn't moved."""
        gl = scene.galaxy_layer
        hl = scene.halo_layer
        parts: list = []
        for v in _SCENE_FILTER_VARS:
            val = getattr(state, v, None)
            parts.append(tuple(val) if isinstance(val, list) else val)
        parts += [
            gl.visible,
            round(gl.opacity, 3),
            gl.color_mode,
            gl.colormap,
            hl.visible,
            round(hl.opacity, 3),
            hl.color_mode,
            hl.colormap,
            str(scene._focus_region),
            scene.camera.has_member_indicators,
        ]
        return hash(tuple(parts))

    def _cam_key():
        cam = scene.plotter.camera
        return (
            tuple(np.round(cam.position, 2)),
            tuple(np.round(cam.focal_point, 2)),
            tuple(np.round(cam.up, 3)),
            _ctl["rotate_mode"],
            _scene_hash(),
        )

    def _cancel_rotate():
        if _rotate_task[0] is not None and not _rotate_task[0].done():
            _rotate_task[0].cancel()

    def _ensure_rotate_loop():
        if _ctl["rotate_mode"] != "off" and (
            _rotate_task[0] is None or _rotate_task[0].done()
        ):
            _rotate_task[0] = asyncio.ensure_future(_rotate_loop())

    def _drop_full_frames() -> None:
        from visage.scene.dilution import FULL_FRAMES

        FULL_FRAMES.clear()

    def _full_copy(url: str, make) -> None:
        """With dilution on, the frame just shown was drawn from the
        sample: render a full-detail copy for recordings and screenshots
        (visage.scene.dilution.FULL_FRAMES).  `make()` gives the image."""
        from PIL import Image

        from visage.scene.dilution import DILUTION, FULL_FRAMES, full_detail

        if not DILUTION.active:
            return
        with full_detail(scene):
            img = make()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=95)
        FULL_FRAMES[url] = "data:image/jpeg;base64," + base64.b64encode(
            buf.getvalue()
        ).decode("ascii")

    def _capture_frame() -> np.ndarray:
        """Grab the current render-window image as an (H, W, 3) uint8 array.
        Uses vtkWindowToImageFilter directly because the remote-view plotter
        is never .show()n, so pyvista's screenshot() refuses to run."""
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter
        from vtkmodules.util.numpy_support import vtk_to_numpy

        rw = scene.plotter.ren_win
        rw.Render()
        w2if = vtkWindowToImageFilter()
        w2if.SetInput(rw)
        w2if.SetInputBufferTypeToRGB()
        w2if.ReadFrontBufferOff()
        w2if.Update()
        vimg = w2if.GetOutput()
        w, h, _ = vimg.GetDimensions()
        arr = vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape(h, w, -1)
        return arr[::-1]  # VTK image origin is bottom-left

    async def _render_frames(order: list[int]) -> None:
        """Render the snapshots in `order` (skipping any already cached) into
        _frames['data']. Rotation, when active, is baked by play-order
        position so the spin starts from the current view.

        As soon as the starting frame exists, the playback overlay is raised
        showing it, so the rest of the render is never visible underneath
        (the live view would otherwise flicker through every snapshot)."""
        from PIL import Image

        pl = scene.plotter
        cam = pl.camera
        pos0 = np.array(cam.position, dtype=np.float64)
        focal0 = np.array(cam.focal_point, dtype=np.float64)
        sign, dps = _parse_rotate(_ctl["rotate_mode"])
        per_snap = np.deg2rad(sign * dps / 3.0)
        stop_evt = _get_stop_evt()
        first = order[0]

        # Starting frame already cached → raise the overlay before rendering.
        if first in _frames["data"]:
            state.playback_frame = _frames["data"][first]
            state.playback_active = True

        todo = [
            (pos, s) for pos, s in enumerate(order) if s not in _frames["data"]
        ]
        total = len(todo)
        if total == 0:
            state.flush()
            return

        state.prerender_busy = True
        state.load_card_text = f"Preparing playback…  0/{total}"
        state.load_card_percent = 0
        state.load_card_skip = False
        state.load_card_show = True
        state.flush()
        await asyncio.sleep(_CARD_YIELD)
        # Off-screen rendering writes to an FBO we can actually read back —
        # the on-screen/back buffer comes out black on this setup.
        rw = pl.ren_win
        prev_offscreen = rw.GetOffScreenRendering()
        rw.SetOffScreenRendering(1)
        try:
            done = 0
            for pos, s in todo:
                if stop_evt.is_set():
                    break
                scene.set_snapshot(s)
                if per_snap:
                    ang = per_snap * pos
                    c, sn = np.cos(ang), np.sin(ang)
                    rm = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
                    cam.position = tuple(focal0 + rm @ (pos0 - focal0))
                    cam.focal_point = tuple(focal0)
                    cam.up = (0.0, 1.0, 0.0)
                img = _capture_frame()
                buf = io.BytesIO()
                Image.fromarray(img[..., :3]).save(
                    buf, format="JPEG", quality=95
                )
                url = "data:image/jpeg;base64," + base64.b64encode(
                    buf.getvalue()
                ).decode("ascii")
                _frames["data"][s] = url
                _full_copy(url, lambda: _capture_frame()[..., :3])
                if s == first:
                    # Cover the rest of the render with the starting frame.
                    state.playback_frame = url
                    state.playback_active = True
                done += 1
                state.load_card_text = f"Preparing playback…  {done}/{total}"
                state.load_card_percent = int(100 * done / max(total, 1))
                state.load_card_skip = False
                state.load_card_show = True
                state.flush()
                await asyncio.sleep(_FRAME_YIELD)
        finally:
            rw.SetOffScreenRendering(prev_offscreen)
            cam.position = tuple(pos0)
            cam.focal_point = tuple(focal0)
            cam.up = (0.0, 1.0, 0.0)
            state.prerender_busy = False
            state.load_card_show = False
            state.flush()

    def _stamp(img: np.ndarray, lines: list[str]) -> np.ndarray:
        """``lines`` written on a frame, bottom left, for saved movies."""
        from PIL import Image, ImageDraw, ImageFont

        pic = Image.fromarray(img[..., :3].copy())
        draw = ImageDraw.Draw(pic, "RGBA")
        size = max(14, pic.height // 40)
        font = ImageFont.load_default(size=size)
        y = pic.height - 16 - round(size * 1.4) * len(lines)
        for line in lines:
            left, top, right, bottom = draw.textbbox((16, y), line, font=font)
            draw.rectangle(
                (left - 6, top - 3, right + 6, bottom + 3),
                fill=(8, 10, 16, 170),
            )
            draw.text((16, y), line, fill=(226, 232, 240), font=font)
            y += round(size * 1.4)
        return np.asarray(pic)

    @ctrl.set("track_render")
    async def track_render(order, views, texts, show, stopped, at) -> bool:
        """Render the frames of a track, then hand over the live view at
        snapshot ``at``.  False if ``stopped`` said to give up."""
        from PIL import Image

        cam = scene.plotter.camera
        before = (cam.position, cam.focal_point, int(state.snap_num))
        ring = scene.camera.marker.target
        _cancel_rotate()
        _frames.update(key="track", data={})
        _track.update(order=[], views=views, show=show)
        _suppress_snap[0] = True
        state.prerender_busy = True
        state.load_card_text = f"Building track…  0/{len(order)}"
        state.load_card_percent = 0
        state.load_card_skip = False
        state.load_card_show = True
        state.flush()
        await asyncio.sleep(_CARD_YIELD)
        rw = scene.plotter.ren_win
        offscreen = rw.GetOffScreenRendering()
        rw.SetOffScreenRendering(1)
        try:
            for done, s in enumerate(order, 1):
                if stopped():
                    break
                scene.set_snapshot(s)
                _track_view(s)
                lines = [scene._snap_table.label(s)]
                if s in texts:
                    lines.insert(0, texts[s])
                buf = io.BytesIO()
                Image.fromarray(_stamp(_capture_frame(), lines)).save(
                    buf, format="JPEG", quality=95
                )
                url = "data:image/jpeg;base64," + base64.b64encode(
                    buf.getvalue()
                ).decode("ascii")
                _frames["data"][s] = url
                _full_copy(
                    url,
                    lambda s=s, lines=lines: _stamp(_capture_frame(), lines),
                )
                if s == order[0]:
                    state.playback_frame = url
                    state.playback_active = True
                state.load_card_text = f"Building track…  {done}/{len(order)}"
                state.load_card_percent = int(100 * done / len(order))
                state.load_card_skip = False
                state.load_card_show = True
                state.flush()
                await asyncio.sleep(_FRAME_YIELD)
            finished = len(_frames["data"]) == len(order)
        finally:
            rw.SetOffScreenRendering(offscreen)
            _suppress_snap[0] = False
            state.prerender_busy = False
            state.load_card_show = False
            state.flush()
        if finished:
            _track["order"] = list(order)
            _end_playback_to(at if at in order else order[0])
            return True
        _frames.update(key=None, data={})
        _track.update(order=[], views={}, show=None)
        cam.position, cam.focal_point = before[:2]
        if ring is not None:
            scene.camera.marker.set_target(ring)
        _end_playback_to(before[2])
        return False

    @ctrl.set("track_clear")
    def track_clear() -> None:
        """Back to the ordinary play bar."""
        if _frames["key"] == "track":
            _frames.update(key=None, data={})
        _track.update(order=[], views={}, show=None)

    @ctrl.set("track_images")
    def track_images() -> list:
        """The built frames in order, as JPEG bytes."""
        if not _track_on():
            return []
        return [
            base64.b64decode(_frames["data"][s].split(",", 1)[1])
            for s in _track["order"]
        ]

    async def _play_track() -> None:
        order = _track["order"]
        start = int(state.snap_num)
        at = order.index(start) if start in order else 0
        if _ctl["reverse"]:
            run = order[at::-1] if at else order[::-1]
        else:
            run = order[at:] if at < len(order) - 1 else order
        await _image_playback(run)
        last = int(state.snap_num)
        scene.set_snapshot(last)
        _track_view(last)
        _push()
        state.snap_label = scene.snap_label
        state.flush()
        await asyncio.sleep(0.2)
        state.playback_active = False
        state.flush()

    async def _image_playback(order: list[int]) -> None:
        stop_evt = _get_stop_evt()
        n = len(order)
        if n == 0:
            return
        state.playback_active = True
        state.is_playing = True
        state.flush()
        idx = 0
        try:
            while not stop_evt.is_set():
                interval = 1.0 / max(3.0 * float(state.play_speed), 0.03)
                s = order[idx]
                frame = _frames["data"].get(s)
                if frame is not None:
                    state.playback_frame = frame
                state.snap_num = s
                state.snap_label = scene._snap_table.label(s)
                state.flush()

                # Hold every frame — including the last — for the full
                # interval, otherwise the final snapshot just flashes past.
                try:
                    await asyncio.wait_for(stop_evt.wait(), timeout=interval)
                    break
                except TimeoutError:
                    pass

                if idx == n - 1:
                    if not _ctl["repeat"]:
                        break
                    idx = 0
                else:
                    idx += 1
        finally:
            state.is_playing = False
            state.flush()

    async def _play_sequence():
        stop_evt = _get_stop_evt()
        _cancel_rotate()
        await _await_preload()
        if stop_evt.is_set():
            return
        if _track_on():
            await _play_track()
            return
        # Play from the current slider position toward z=0 (forward) or toward
        # high-z (reverse). Only that range is rendered.
        start = int(state.snap_num)
        if _ctl["reverse"]:
            order = list(range(start, _snap_lo[0] - 1, -1))
        else:
            order = list(range(start, _snap_hi[0] + 1))
        # Only the snapshots the run wrote.
        written = getattr(scene.active_model, "written", None)
        if written:
            keep = set(written)
            order = [n for n in order if n in keep] or [start]
        # Invalidate the frame cache if the camera, rotation, or start position
        # changed. Start is included because rotation bakes the angle by frame
        # position — the same snapshot lands at a different angle when playback
        # begins from a different snapshot, so cached frames from a prior run
        # would be wrong.
        rot_start = start if _ctl["rotate_mode"] != "off" else 0
        key = _cam_key() + (rot_start,)
        if _frames["key"] != key:
            _frames["key"] = key
            _frames["data"] = {}
            _drop_full_frames()
        # Freeze the slider + redshift readout while rendering — the snapshot
        # sweep below shouldn't drag them around.
        _suppress_snap[0] = True
        await _render_frames(order)  # raises the overlay itself
        if stop_evt.is_set():
            _suppress_snap[0] = False
            state.playback_active = False
            state.flush()
            return
        # _render_frames restores the camera to pos0/focal0 when it exits.
        # If rotation was baked into the pre-rendered frames, advance the live
        # camera to the final frame's rotation angle now, while the overlay is
        # still covering the VTK canvas.  The reveal will then be seamless —
        # the live scene matches the last overlay frame, and _ensure_rotate_loop
        # continues rotating from exactly where the animation left off.
        _rots, _rotd = _parse_rotate(_ctl["rotate_mode"])
        _per_snap = np.deg2rad(_rots * _rotd / 3.0)
        if _per_snap:
            _cam = scene.plotter.camera
            _pos0 = np.array(_cam.position, dtype=np.float64)
            _focal0 = np.array(_cam.focal_point, dtype=np.float64)
            _ang = _per_snap * (len(order) - 1)
            _c, _sn = np.cos(_ang), np.sin(_ang)
            _rm = np.array([[_c, 0, _sn], [0, 1, 0], [-_sn, 0, _c]])
            _cam.position = tuple(_focal0 + _rm @ (_pos0 - _focal0))
            _cam.focal_point = tuple(_focal0)
            _cam.up = (0.0, 1.0, 0.0)
        # Park the live scene on the final snapshot now, while the overlay is
        # still covering it, so revealing it at the end is a seamless match —
        # no flash of the selected snapshot, no jump.
        scene.set_snapshot(order[-1])
        _push()
        _suppress_snap[0] = False  # playback drives the slider from here
        await _image_playback(order)
        # Ended naturally.  Push a fresh live render so the VTK canvas is
        # up-to-date when the overlay drops — the earlier _push() may have
        # been many seconds ago.
        last = int(state.snap_num)
        if scene.current_snap != last:
            scene.set_snapshot(last)
        _push()
        state.snap_label = scene.snap_label
        state.flush()
        await asyncio.sleep(0.2)  # let the render stream before revealing
        state.playback_active = False
        state.flush()
        _ensure_rotate_loop()

    @ctrl.set("play")
    async def on_play():
        if _play_task[0] is not None and not _play_task[0].done():
            return
        _get_stop_evt().clear()
        _start_preload()
        _play_task[0] = asyncio.ensure_future(_play_sequence())

    def _end_playback_to(snap: int) -> None:
        """Stop any playback / prerender and hand back to the live view at
        `snap`. The overlay is kept up — showing the matching frame — until
        the live render of `snap` has streamed, so there's no black flash as
        it hands off."""
        if _stop_evt[0] is not None:
            _stop_evt[0].set()
        if _play_task[0] is not None and not _play_task[0].done():
            _play_task[0].cancel()
        _suppress_snap[0] = False
        state.is_playing = False
        state.prerender_busy = False
        state.load_card_show = False
        # Keep the overlay up, showing the target frame if we have it, so it
        # matches the live view we're about to reveal.
        if snap in _frames["data"]:
            state.playback_frame = _frames["data"][snap]
        state.playback_active = True
        # Render the live view at `snap` behind the overlay.
        scene.set_snapshot(snap)
        if _track_on():
            _track_view(snap)
        state.snap_num = snap
        state.snap_label = scene.snap_label
        state.flush()
        _push()
        _ensure_rotate_loop()

        async def _reveal():
            # The live re-render (rebuild + encode + stream) isn't instant and
            # the off-screen toggle can leave a black intermediate, so hold the
            # overlay, re-push once the rebuild has settled, then reveal — only
            # if no new playback started meanwhile.
            await asyncio.sleep(0.4)
            if _play_task[0] is not None and not _play_task[0].done():
                return
            _push()
            await asyncio.sleep(0.55)
            if _play_task[0] is None or _play_task[0].done():
                state.playback_active = False
                state.flush()

        asyncio.ensure_future(_reveal())

    @ctrl.set("pause")
    def on_pause():
        _end_playback_to(int(state.snap_num))

    @ctrl.set("stop")
    def on_stop():
        _end_playback_to(_track["order"][-1] if _track_on() else _snap_hi[0])

    @ctrl.set("snap_prev")
    def on_snap_prev():
        if _play_task[0] is not None and not _play_task[0].done():
            return
        n = max(_snap_lo[0], int(state.snap_num) - 1)
        m = scene.active_model
        if hasattr(m, "nearest_written"):  # the prev snapshot the run wrote
            n = m.nearest_written(int(state.snap_num), -1)
        scene.set_snapshot(n)
        n = scene.current_snap
        state.snap_num = n
        state.snap_label = scene.snap_label
        state.flush()
        _push()

    @ctrl.set("snap_next")
    def on_snap_next():
        if _play_task[0] is not None and not _play_task[0].done():
            return
        n = min(_snap_hi[0], int(state.snap_num) + 1)
        m = scene.active_model
        if hasattr(m, "nearest_written"):  # the next snapshot the run wrote
            n = m.nearest_written(int(state.snap_num), 1)
        scene.set_snapshot(n)
        n = scene.current_snap
        state.snap_num = n
        state.snap_label = scene.snap_label
        state.flush()
        _push()

    @ctrl.set("sync_active_snap_count")
    def on_sync_active_snap_count():
        """Update the toolbar's snap-count cache to the active box.

        Called after an active-box switch so step/play use the correct range
        for whichever model is currently selected.
        """
        _snap_count[0] = scene.active_model.snap_count
        _snap_lo[0] = int(getattr(scene.active_model, "snap_min", 0))
        _snap_hi[0] = int(
            getattr(scene.active_model, "snap_max", _snap_count[0] - 1)
        )
        state.snap_min = _snap_lo[0]
        state.snap_max = _snap_hi[0]
        _frames["key"] = None
        _frames["data"] = {}
        _drop_full_frames()

    @ctrl.set("refresh_snap_range")
    def on_refresh_snap_range():
        """Update slider bounds + current snap after a model switch."""
        new_count = scene._snap_table.count
        _snap_count[0] = new_count
        _snap_lo[0] = int(getattr(scene.active_model, "snap_min", 0))
        _snap_hi[0] = int(
            getattr(scene.active_model, "snap_max", new_count - 1)
        )
        state.snap_min = _snap_lo[0]
        state.snap_max = _snap_hi[0]
        state.snap_num = scene.current_snap
        state.snap_label = scene.snap_label
        # Invalidate pre-rendered frame cache; reset preload so it reruns
        _frames["key"] = None
        _frames["data"] = {}
        _drop_full_frames()
        _preload_started[0] = False
        _preload_done[0] = False
        state.flush()

    @ctrl.set("toggle_reverse")
    def on_toggle_reverse():
        _ctl["reverse"] = not _ctl["reverse"]
        state.is_reverse = _ctl["reverse"]

    @ctrl.set("toggle_repeat")
    def on_toggle_repeat():
        _ctl["repeat"] = not _ctl["repeat"]
        state.is_repeat = _ctl["repeat"]

    # ------------------------------------------------------------------
    # Rotation — smaller per-frame angle for smoothness
    # ------------------------------------------------------------------

    async def _rotate_loop():
        pacer = FramePacer(_ROT_RATE_FPS)
        last = pacer.elapsed()
        while _ctl["rotate_mode"] != "off":
            mode = _ctl["rotate_mode"]
            sign, deg_per_sec = _parse_rotate(mode)
            if sign == 0:
                break
            # While recording, _record_loop steps rotation at the recording
            # FPS — skip stepping here to avoid double-rotating the camera.
            # Step by the time that actually passed, so the spin rate holds
            # however long each frame takes to render.
            now = pacer.elapsed()
            dt, last = now - last, now
            if not bool(getattr(state, "recording_active", False)):
                delta = sign * deg_per_sec * dt
                cam = scene.plotter.camera
                focal = np.array(cam.focal_point, dtype=np.float64)
                pos = np.array(cam.position, dtype=np.float64)
                r = pos - focal
                angle = np.deg2rad(delta)
                c, s = np.cos(angle), np.sin(angle)
                rm = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
                cam.position = tuple(focal + rm @ r)
                cam.up = (0.0, 1.0, 0.0)
            _push()
            await pacer.wait()

    def _typed_rotation(text) -> str | None:
        """'45', '-45', 'cw 45', 'ccw 45°/s' -> 'cw_45' / 'ccw_45'."""
        s = str(text).lower().replace("°/s", "").replace("deg", "").strip()
        if s in ("", "off", "0", "stop"):
            return "off"
        sign = -1.0 if s.startswith("ccw") or s.startswith("-") else 1.0
        s = (
            s.replace("ccw", "")
            .replace("cw", "")
            .replace("-", "")
            .replace("_", "")
            .strip()
        )
        try:
            v = float(np.clip(float(s), 0.1, 720.0))
        except ValueError:
            return None
        return f"{'cw' if sign > 0 else 'ccw'}_{v:g}"

    @state.change("rotate_mode")
    def on_rotate_typed(rotate_mode, **_):
        values = [i["value"] for i in state.rotate_items]
        if rotate_mode in values:
            return
        mode = _typed_rotation(rotate_mode)
        if mode is None:
            state.rotate_mode = "off"
            return
        if mode not in values:
            sign, dps = _parse_rotate(mode)
            title = f"{'CW ' if sign > 0 else 'CCW'} {dps:g}°/s"
            state.rotate_items = state.rotate_items + [
                {"title": title, "value": mode}
            ]
        state.rotate_mode = mode

    @state.change("rotate_mode")
    def on_rotate_mode(rotate_mode, **_):
        _ctl["rotate_mode"] = rotate_mode
        if rotate_mode == "off":
            if _rotate_task[0] is not None and not _rotate_task[0].done():
                _rotate_task[0].cancel()
            return
        # Stop fly-through if rotation is engaged
        if bool(getattr(state, "flythrough_active", False)):
            state.flythrough_active = False
        if _rotate_task[0] is None or _rotate_task[0].done():
            _rotate_task[0] = asyncio.ensure_future(_rotate_loop())

    # ------------------------------------------------------------------
    # Fly-through mode — a continuous tour of every group and cluster:
    #   1. Approach : Explore Mode only — fly in from the reset view to the
    #                 box centre as an establishing shot. Lightcone Mode
    #                 skips this (see below) and goes straight to step 2.
    #   2. Tour     : fly to each group/cluster in turn, spin around it,
    #                 then move to the next — looping forever once every
    #                 target has been visited. Never zooms out to orbit
    #                 the box/cone as a whole.
    # In Lightcone Mode, targets are ordered near → far (a genuine flight
    # outward through the cone) and the tour's first move zooms straight
    # from the reset framing into the nearest group/cluster — no separate
    # approach to the observer's point (that looked wrong: the cone's
    # narrow sky angle inside a much wider FOV read as a thin sliver/bar,
    # and the transition into the first target didn't flow).
    # In Explore Mode, targets are ordered most massive → least.
    # ------------------------------------------------------------------

    _FT_FPS = MOTION_FPS  # render rate during fly-through
    _FT_APPROACH_SECS = 8.0  # fly-in duration (reset → starting viewpoint)
    _FT_GROUP_RADIUS = 15.0  # standoff radius for group spin
    _FT_CLUSTER_RADIUS = 30.0  # standoff radius for cluster spin
    _FT_GROUP_DPS = 10.0  # group spin speed deg/s
    _FT_CLUSTER_DPS = 8.0  # cluster spin speed deg/s

    async def _flythrough_loop():
        import numpy as _np

        try:
            interval = 1.0 / _FT_FPS
            cam = scene.plotter.camera
            is_lc = scene.is_lightcone

            def _active():
                return bool(getattr(state, "flythrough_active", False))

            # ── Shared camera-motion helpers (see scene/camera_motion.py) ──
            async def _smooth_move(p0, f0, p1, f1, secs):
                return await smooth_move(
                    cam,
                    p0,
                    f0,
                    p1,
                    f1,
                    secs,
                    _FT_FPS,
                    is_active=_active,
                    push=_push,
                )

            async def _orbit_around(target, radius, spin_degs, dps):
                return await orbit_around(
                    cam,
                    target,
                    radius,
                    spin_degs,
                    dps,
                    _FT_FPS,
                    is_active=_active,
                    push=_push,
                )

            # Fly to the orbit-start position around a target, keeping the
            # camera on its current bearing so there is no direction flip.
            async def _fly_to_orbit(target, radius, secs):
                t3 = _np.array(target, dtype=float)
                dest_pos = orbit_start_position(cam, t3, radius)
                return await _smooth_move(
                    _np.array(cam.position, dtype=float),
                    _np.array(cam.focal_point, dtype=float),
                    dest_pos,
                    t3,
                    secs,
                )

            # ── Load simulation data + build the continuous tour list ─────
            halos, galaxies = scene.active_model.loader.get(scene.current_snap)
            off = _np.array(scene.active_model.offset, dtype=float)

            targets = []  # [(position, standoff_radius, spin_deg_per_sec)]
            h_pos = _np.empty((0, 3))
            if halos.count > 0:
                log_m = _np.log10(
                    _np.maximum(_np.array(halos.masses, dtype=float), 1.0)
                )
                h_pos = _np.array(halos.positions, dtype=float) + off
                mask = log_m >= 12.5  # groups (12.5-14) and clusters (>=14)
                if mask.any():
                    idxs = _np.where(mask)[0]
                    if is_lc:
                        # Observer sits at the coordinate origin in a
                        # lightcone — tour near-to-far, like actually
                        # flying outward through the cone.
                        dist = _np.linalg.norm(h_pos[idxs], axis=1)
                        order = idxs[_np.argsort(dist)]
                    else:
                        order = idxs[_np.argsort(-halos.masses[idxs])]
                    for i in order:
                        if log_m[i] >= 14.0:
                            targets.append(
                                (h_pos[i], _FT_CLUSTER_RADIUS, _FT_CLUSTER_DPS)
                            )
                        else:
                            targets.append(
                                (h_pos[i], _FT_GROUP_RADIUS, _FT_GROUP_DPS)
                            )

            # ── Snap to the normal reset framing ───────────────────────────
            scene.camera.reset()
            start_pos = _np.array(cam.position, dtype=float)
            start_focal = _np.array(cam.focal_point, dtype=float)
            _push()
            await asyncio.sleep(interval)

            # ── Phase 1: Approach ──────────────────────────────────────────
            # Explore Mode: fly in from the reset view to the box centre —
            # an establishing shot before the tour begins.
            # Lightcone Mode: no separate approach — parking the camera at
            # the observer's point (the coordinate origin) looked wrong (the
            # cone's narrow sky angle inside a much wider FOV read as a thin
            # sliver/bar, and the transition into the first target didn't
            # flow). Instead, the tour's own first move (below) zooms
            # straight from the reset framing into the first group/cluster.
            if not is_lc:
                bs = scene._cfg.box_size
                half = bs / 2.0
                dest_pos = _np.array([half, half, half])
                dest_focal = dest_pos + _np.array([0.0, 0.0, -0.5])
                if not await _smooth_move(
                    start_pos,
                    start_focal,
                    dest_pos,
                    dest_focal,
                    _FT_APPROACH_SECS,
                ):
                    return

            # ── Phase 2: Continuous group/cluster tour — loops forever ────
            i = 0
            while _active():
                if not targets:
                    await asyncio.sleep(interval)
                    continue
                pos, radius, dps = targets[i % len(targets)]
                approach_secs = 8.0 if radius == _FT_CLUSTER_RADIUS else 6.5
                # Lightcone Mode skips the establishing approach, so its FIRST
                # move flies all the way from the whole-cone reset framing into
                # the nearest group — a far larger distance than any box-mode
                # move. At the fixed 6.5-8 s that reads as a fast swoop. Scale
                # the first move's duration by distance so its linear speed
                # matches box mode's gentle approach (≈ span / approach_secs).
                if is_lc and i == 0:
                    dest = orbit_start_position(
                        cam, _np.array(pos, dtype=float), radius
                    )
                    dist = float(
                        _np.linalg.norm(
                            dest - _np.array(cam.position, dtype=float)
                        )
                    )
                    span = float(getattr(scene._cfg, "box_size", 0.0)) or 1.0
                    ref_speed = span / _FT_APPROACH_SECS
                    approach_secs = float(
                        _np.clip(dist / ref_speed, _FT_APPROACH_SECS, 18.0)
                    )
                if not await _fly_to_orbit(pos, radius, approach_secs):
                    return
                # Focus ON — render one stationary frame so focus is visible
                # before any rotation starts.
                scene.set_focus_sphere(tuple(pos), radius)
                state.focus_active = True
                _push()
                await asyncio.sleep(interval)
                if not _active():
                    scene.clear_focus()
                    state.focus_active = False
                    return
                if not await _orbit_around(pos, radius, 360.0, dps):
                    scene.clear_focus()
                    state.focus_active = False
                    return
                # Focus OFF — render one stationary frame after rotation stops,
                # before clearing focus and moving on.
                _push()
                await asyncio.sleep(interval)
                if not _active():
                    scene.clear_focus()
                    state.focus_active = False
                    return
                scene.clear_focus()
                state.focus_active = False
                i += 1

        except asyncio.CancelledError:
            pass
        finally:
            if bool(getattr(state, "flythrough_active", False)):
                state.flythrough_active = False
                state.flush()

    @state.change("flythrough_active")
    def on_flythrough_active(flythrough_active, **_):
        if not flythrough_active:
            t = _flythrough_task[0]
            if t is not None and not t.done():
                t.cancel()
            return
        # Stop rotation if active
        if _ctl["rotate_mode"] != "off":
            state.rotate_mode = "off"
        if _flythrough_task[0] is None or _flythrough_task[0].done():
            _flythrough_task[0] = asyncio.ensure_future(_flythrough_loop())

    @ctrl.set("toggle_flythrough")
    def on_toggle_flythrough():
        state.flythrough_active = not bool(
            getattr(state, "flythrough_active", False)
        )

    # ------------------------------------------------------------------
    # Snapshot preloading — every snapshot is loaded into memory up front,
    # behind a card with a progress bar, so moving through time (slider,
    # playback, HD) never waits on the disk afterwards.  "Continue now"
    # lets the rest load in the background instead.
    # ------------------------------------------------------------------

    _preload_started = [False]
    _preload_done = [False]
    _load_skipped = [False]

    async def _preload_loop(loader=None, primary: bool = True):
        loader = loader if loader is not None else scene._loader
        futures = loader.preload_all()
        total = len(futures)
        if total == 0:
            if primary:
                _preload_done[0] = True
            return
        _load_skipped[0] = False
        # The user is waiting: loads run even if frames are flowing.
        with background_needed():
            while True:
                done = sum(1 for f in futures if f.done())
                if done >= total:
                    break
                if not _load_skipped[0]:
                    state.load_card_text = (
                        f"Loading snapshots…  {done}/{total}"
                    )
                    state.load_card_percent = int(100 * done / total)
                    state.load_card_skip = True
                    state.load_card_show = True
                    state.flush()
                await asyncio.sleep(0.15)
        if primary:
            _preload_done[0] = True
        state.load_card_show = False
        state.flush()

    @ctrl.set("load_card_continue")
    def _load_card_continue():
        """Close the loading card; loading carries on in the background."""
        _load_skipped[0] = True
        state.load_card_show = False
        state.flush()

    @ctrl.set("preload_snapshots")
    def _preload_snapshots(loader=None):
        """Load every snapshot of `loader` (a model just opened, overlaid
        or placed alongside) behind the loading card."""
        try:
            asyncio.ensure_future(_preload_loop(loader, primary=False))
        except RuntimeError:
            loader.preload_all()

    def _start_preload(**_):
        if _preload_started[0]:
            return
        _preload_started[0] = True
        try:
            asyncio.ensure_future(_preload_loop())
        except RuntimeError:
            # No running loop yet — fall back to first play press.
            _preload_started[0] = False

    async def _await_preload():
        """Block until every snapshot is cached so playback runs at an even
        cadence — without this, playback overtakes the background preload and
        stalls on uncached snapshots mid-run, then bursts through the rest."""
        _start_preload()
        if not _preload_started[0]:  # no loop earlier — start inline now
            _preload_started[0] = True
            asyncio.ensure_future(_preload_loop())
        # Frames still flowing (e.g. a fly-through) would otherwise hold
        # the preload back indefinitely.
        with background_needed():
            while not _preload_done[0]:
                await asyncio.sleep(0.1)

    ctrl.add("on_server_ready")(_start_preload)

    # ------------------------------------------------------------------
    # Widgets
    # ------------------------------------------------------------------

    # Single big spacer pushes the entire playback cluster to the right
    # of the toolbar, immediately adjacent to the title / hamburger on
    # the left.
    v3.VSpacer()

    # Status chip — shows "Loading galaxies..." during model switch/load/
    # overlay (snapshot loading has its own card over the view).
    v3.VChip(
        "Loading galaxies...",
        v_show=("model_loading",),
        size="small",
        color="#FFD700",
        prepend_icon="mdi-database-clock-outline",
        style="font-family:monospace;margin-right:10px;",
    )

    # Transport controls — leftmost of the right-hand cluster.
    with v3.VBtnGroup(
        variant="outlined",
        density="compact",
        rounded="pill",
        classes="sage-pill-group",
    ):
        v3.VBtn(
            icon="mdi-swap-horizontal",
            click=ctrl.toggle_reverse,
            color=("is_reverse ? 'cyan' : 'white'",),
            title="Reverse direction",
        )
        v3.VBtn(icon="mdi-play", click=ctrl.play, color="white")
        v3.VBtn(icon="mdi-pause", click=ctrl.pause, color="white")
        v3.VBtn(
            icon="mdi-stop",
            click=ctrl.stop,
            color="white",
            title="Stop and return to z=0",
        )
        v3.VBtn(
            icon="mdi-repeat",
            click=ctrl.toggle_repeat,
            color=("is_repeat ? 'cyan' : 'white'",),
            title="Loop",
        )

    # Snapshot step-back button + slider + step-forward button: cyan
    # chevrons in round buttons.
    with html.Button(
        click=ctrl.snap_prev,
        title="Previous snapshot",
        classes="sage-snap-step",
        style="margin-left:10px;",
    ):
        html.I(classes="mdi mdi-chevron-left")
    with v3.VCol(style="max-width:240px;padding:0 4px;"):
        v3.VSlider(
            v_model=("snap_num",),
            min=("snap_min",),
            max=("snap_max",),
            step=1,
            thumb_label=False,
            hide_details=True,
            color="cyan",
            density="compact",
        )
    with html.Button(
        click=ctrl.snap_next,
        title="Next snapshot",
        classes="sage-snap-step",
        style="margin-right:10px;",
    ):
        html.I(classes="mdi mdi-chevron-right")

    # Snapshot label chip — Mustache interpolation for reactive content
    with html.Div(classes="sage-snap-pill"):
        html.B("{{ snap_info_z }}")
        html.Span("{{ snap_info_rest }}", classes="sage-snap-rest")

    # The view: HD, Reset.
    v3.VBtn(
        "HD",
        variant=("hd_active ? 'flat' : 'outlined'",),
        density="compact",
        click=ctrl.toggle_hd_gas,
        color=("hd_active ? 'cyan' : 'white'",),
        loading=("hd_building",),
        disabled=(
            "hd_building || !hd_available "
            "|| nav_gal_idx === null || nav_gal_idx < 0",
        ),
        classes="sage-bar-btn",
        title=(
            "hd_available ? 'HD: the selected galaxy (its whole pair, group "
            "or cluster, with its surroundings) as detailed 3D models built "
            "from its SAGE properties' : hd_unavailable",
        ),
        id="btn-hd-galaxy",
    )
    v3.VBtn(
        "Reset",
        variant="outlined",
        density="compact",
        color="white",
        click=ctrl.reset_camera,
        classes="sage-bar-btn",
        title="Back to the default view",
    )

    v3.VBtn(
        icon="mdi-close",
        variant="text",
        density="compact",
        color="#ef4444",
        title="Close ViSAGE",
        click=ctrl.close_app,
        classes="sage-close",
    )

    @ctrl.set("close_app")
    def on_close_app():
        asyncio.ensure_future(server.stop())

    # (theme selector removed — DOS Blue is the only palette)
