"""Screenshots and recordings: the Record tab's controllers (PNG/JPEG
screenshots, playback and whole-window movies, track movies).

Built by build_navigation_panel, which passes in what this uses of its own."""

from __future__ import annotations

import asyncio
import os
import pathlib
import shutil

from visage.utils.gif import dithered, each_format, shared_palette
from visage.utils import recording as _rec
from visage.utils.image_files import save_image

_SCREENSHOT_SUPERSAMPLE = 2


def expand_with_crossfade(frames_dir, snap_files: list) -> None:
    """Expand snap_files into a crossfaded frame_*.jpg sequence.

    For each snap transition, frames are split into a hold section and a
    crossfade section that blends into the next snap:

        hold_n  = count - blend_n    (identical copies of this snap)
        blend_n = min(count // 2, 8) (crossfade into the next snap)

    The last snap has no following snap so all its frames are holds.
    Snap files are deleted after expansion.
    """
    from PIL import Image as _PIL
    import pathlib

    frames_dir = pathlib.Path(frames_dir)
    if not snap_files:
        return

    imgs = []
    for entry in snap_files:
        try:
            imgs.append(_PIL.open(entry["file"]).convert("RGB"))
        except Exception:
            imgs.append(None)

    frame_idx = 0
    n_snaps = len(snap_files)

    for k, (img, entry) in enumerate(zip(imgs, snap_files, strict=True)):
        if img is None:
            continue
        count = entry["count"]
        is_last = k == n_snaps - 1
        next_img = imgs[k + 1] if not is_last else None

        if is_last or next_img is None:
            blend_n = 0
        else:
            blend_n = min(max(1, count // 2), 8)
        hold_n = count - blend_n

        # The hold's frames are one image: encoded once, the rest
        # linked to it (copied where links can't be made).
        first = None
        for _ in range(hold_n):
            path = frames_dir / f"frame_{frame_idx:05d}.jpg"
            if first is None:
                img.save(str(path), "JPEG", quality=95)
                first = path
            else:
                try:
                    os.link(first, path)
                except OSError:
                    shutil.copyfile(first, path)
            frame_idx += 1

        for j in range(blend_n):
            alpha = (j + 1) / (blend_n + 1)
            _PIL.blend(img, next_img, alpha).save(
                str(frames_dir / f"frame_{frame_idx:05d}.jpg"),
                "JPEG",
                quality=95,
            )
            frame_idx += 1

    # Close PIL images and delete the unique snap files
    for img, entry in zip(imgs, snap_files, strict=True):
        try:
            if img is not None:
                img.close()
        except Exception:
            pass
        try:
            pathlib.Path(entry["file"]).unlink()
        except Exception:
            pass


def build(
    server,
    scene,
    *,
    state,
    DILUTION,
    full_frame,
    _full_detail,
    ctrl,
    _scan_library,
):
    # ------------------------------------------------------------------
    # Record / screenshot controllers
    # ------------------------------------------------------------------

    _record_state: dict = {
        "active": False,
        "dir": None,
        "frames": 0,
        "cb": None,
        "fps": 10,
        "format": "gif",
        "scale": 1,
        "movie_base": "movie",
    }
    _session_state: dict = {"dir": None}

    _RES_SCALE = {"native": 1, "hd": 2, "uhd": 4}

    def _get_session_dir() -> pathlib.Path:
        """Lazily create one session folder per app launch."""
        import datetime

        if _session_state["dir"] is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            sess = _make_outdir("sage_outputs") / f"session_{ts}"
            sess.mkdir(parents=True, exist_ok=True)
            _session_state["dir"] = sess
            from visage import procs

            # Frames of a recording still going when ViSAGE quits.
            procs.add_cleanup(
                lambda: [_remove_dir(d) for d in sess.glob("_*_frames")]
            )
        return _session_state["dir"]

    def _safe_label(label: str) -> str:
        """Sanitize a user-typed label into a safe filename fragment."""
        import re

        s = re.sub(r"[^\w\-]+", "_", str(label or "").strip())
        return s.strip("_")

    def _resolve_name(user_label: str, prefix: str) -> str:
        """Return '<prefix>_<label>' if labelled, else '<prefix>_<timestamp>'."""
        import datetime

        label = _safe_label(user_label)
        if label:
            return f"{prefix}_{label}"
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{prefix}_{ts}"

    def _capture_image(scale: int = 1):
        """Capture the current render window as a vtkImageData.

        Always renders at native resolution then PIL-upscales for scale > 1.
        Using vtkWindowToImageFilter.SetScale produces tiled rendering that
        leaves a visible grid seam at the tile boundaries in the output."""
        import vtk

        rw = scene.plotter.ren_win
        prev = rw.GetOffScreenRendering()
        rw.SetOffScreenRendering(1)
        try:
            rw.Render()
            w2i = vtk.vtkWindowToImageFilter()
            w2i.SetInput(rw)
            w2i.SetInputBufferTypeToRGB()
            w2i.ReadFrontBufferOff()
            w2i.Update()
            vimg = w2i.GetOutput()
            if scale <= 1:
                return vimg
            from vtkmodules.util.numpy_support import (
                vtk_to_numpy,
                numpy_to_vtk,
            )
            import numpy as _np2
            from PIL import Image as _PIL2

            w, h, _ = vimg.GetDimensions()
            arr = vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape(
                h, w, 3
            )[::-1]
            try:
                _resample = _PIL2.Resampling.LANCZOS
            except AttributeError:
                _resample = _PIL2.LANCZOS
            up = _PIL2.fromarray(arr).resize((w * scale, h * scale), _resample)
            up_arr = _np2.asarray(up)[::-1].ravel().astype(_np2.uint8)
            vtk_data = numpy_to_vtk(
                up_arr, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR
            )
            vtk_data.SetNumberOfComponents(3)
            out = vtk.vtkImageData()
            out.SetDimensions(w * scale, h * scale, 1)
            out.GetPointData().SetScalars(vtk_data)
            return out
        finally:
            rw.SetOffScreenRendering(prev)

    def _vtk_to_pil_ssaa(supersample: int = 2):
        """Native-size image rendered at `supersample`x and downsampled.

        True supersampling: the render window is resized, drawn once at the
        larger size and put back.  vtkWindowToImageFilter's own SetScale
        renders in tiles and leaves seams, and simply upscaling afterwards
        adds no detail at all — this is the only route to clean splat edges
        in a saved figure.
        """
        from PIL import Image as _PIL

        rw = scene.plotter.ren_win
        w, h = rw.GetSize()
        if supersample < 2 or w == 0 or h == 0:
            return _vtk_to_pil(scale=1)
        try:
            rw.SetSize(w * supersample, h * supersample)
            big = _vtk_to_pil(scale=1)
        finally:
            rw.SetSize(w, h)
            rw.Render()
        return big.resize((w, h), _PIL.LANCZOS)

    def _vtk_to_pil(scale: int = 1):
        """Return a PIL Image from the VTK render window (RGB, top-row first)."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        import numpy as _np2
        from PIL import Image as _PIL

        vimg = _capture_image(scale)
        w, h, _ = vimg.GetDimensions()
        arr = vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape(h, w, 3)[
            ::-1
        ]
        return _PIL.fromarray(arr.astype(_np2.uint8), "RGB")

    def _vtk_to_pil_rendered(scale: int = 1):
        """Render the view once and read it, leaving the render window as
        it is (switching it off-screen and back for each frame is what
        _capture_image does for screenshots; a recording must not)."""
        import vtk
        from vtkmodules.util.numpy_support import vtk_to_numpy
        import numpy as _np2
        from PIL import Image as _PIL

        rw = scene.plotter.ren_win
        rw.Render()
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(rw)
        w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.ShouldRerenderOff()
        w2i.Update()
        vimg = w2i.GetOutput()
        w, h, _ = vimg.GetDimensions()
        arr = vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape(h, w, 3)[
            ::-1
        ]
        img = _PIL.fromarray(arr.astype(_np2.uint8), "RGB")
        if scale > 1:
            img = img.resize((w * scale, h * scale), _PIL.LANCZOS)
        return img

    def _vtk_to_pil_passive(scale: int = 1):
        """Read the last rendered framebuffer without forcing a re-render.

        Used for live recording so the capture loop doesn't inject extra
        Render() calls that would compete with interactive camera use.
        Reads the back buffer (which holds the last completed render).
        """
        import vtk
        from vtkmodules.util.numpy_support import vtk_to_numpy
        import numpy as _np2
        from PIL import Image as _PIL

        rw = scene.plotter.ren_win
        w2i = vtk.vtkWindowToImageFilter()
        w2i.SetInput(rw)
        w2i.SetInputBufferTypeToRGB()
        w2i.ReadFrontBufferOff()
        w2i.ShouldRerenderOff()
        w2i.Update()
        vimg = w2i.GetOutput()
        w, h, _ = vimg.GetDimensions()
        if w == 0 or h == 0:
            return _vtk_to_pil(scale)
        arr = vtk_to_numpy(vimg.GetPointData().GetScalars()).reshape(h, w, 3)[
            ::-1
        ]
        img = _PIL.fromarray(arr.astype(_np2.uint8), "RGB")
        if scale > 1:
            try:
                rs = _PIL.Resampling.LANCZOS
            except AttributeError:
                rs = _PIL.LANCZOS
            img = img.resize((w * scale, h * scale), rs)
        return img

    def _composite_overlays(pil_img):
        """Composite all visible HTML overlays: library cards, info panels, console pop-out."""
        lib_items = list(getattr(state, "library_items", []))
        if lib_items:
            pil_img = _draw_library_cards(pil_img, lib_items)
        # The selection card.
        if bool(getattr(state, "sel_show", False)):
            items = list(getattr(state, "sel_props", []))
            if items:
                pil_img = _draw_info_panel(
                    pil_img, items, str(getattr(state, "sel_title", ""))
                )
        if bool(getattr(state, "console_popout_show", False)):
            pil_img = _draw_console_popout(pil_img)
        return pil_img

    # Backward-compat alias used by the screenshot path written earlier.
    _composite_console_overlay = _composite_overlays

    def _draw_library_cards(pil_img, items):
        """Paste open library image cards at top-right, matching the UI position."""
        import base64 as _b64, io as _bio2
        from PIL import Image as _PIL2, ImageDraw as _ID2, ImageFont as _IF2

        W, H = pil_img.size
        card_max_w = min(540, int(W * 0.50))
        right_pad = 24
        stagger = 44
        base = pil_img.convert("RGBA")
        try:
            _f = _IF2.truetype("/System/Library/Fonts/Helvetica.ttc", 11)
        except Exception:
            _f = _IF2.load_default()
        for i, item in enumerate(items):
            if item.get("kind") != "image":
                continue
            durl = item.get("data_url", "")
            if not durl.startswith("data:image"):
                continue
            try:
                raw = _b64.b64decode(durl.split(",", 1)[1])
                img = _PIL2.open(_bio2.BytesIO(raw)).convert("RGBA")
            except Exception:
                continue
            iw, ih = img.size
            if iw > card_max_w:
                ih = int(ih * card_max_w / iw)
                iw = card_max_w
                try:
                    rs = _PIL2.Resampling.LANCZOS
                except AttributeError:
                    rs = _PIL2.LANCZOS
                img = img.resize((iw, ih), rs)
            hdr, pad = 36, 8
            cw, ch = iw + pad * 2, ih + hdr + pad
            card = _PIL2.new("RGBA", (cw, ch), (17, 24, 39, 235))
            draw = _ID2.Draw(card)
            draw.rectangle(
                [0, 0, cw - 1, ch - 1], outline=(55, 65, 81), width=1
            )
            draw.rectangle([0, 0, cw - 1, hdr], fill=(26, 35, 53, 255))
            draw.text(
                (8, 10),
                (item.get("name") or "")[:50],
                fill=(226, 232, 240),
                font=_f,
            )
            card.paste(img, (pad, hdr + pad // 2), img)
            base.paste(
                card,
                (max(0, W - right_pad - cw), max(0, 32 + i * stagger)),
                card,
            )
        return base.convert("RGB")

    def _draw_console_popout(pil_img):
        """Draw the console pop-out onto *pil_img*.

        Matches the CSS: left:24, bottom:24, width≤560, height≤360."""
        from PIL import Image as _PIL, ImageDraw, ImageFont
        import platform

        W, H = pil_img.size
        pop_w = min(560, int(W * 0.60))
        pop_h = min(360, int(H * 0.55))
        pop_x = 24
        pop_y = max(0, H - 24 - pop_h)
        font_sz = 11
        try:
            if platform.system() == "Darwin":
                _font = ImageFont.truetype(
                    "/System/Library/Fonts/Supplemental/Courier New.ttf",
                    font_sz,
                )
            else:
                _font = ImageFont.truetype("DejaVuSansMono.ttf", font_sz)
        except Exception:
            _font = ImageFont.load_default()
        overlay = _PIL.new("RGBA", (pop_w, pop_h), (13, 13, 26, 235))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(
            [0, 0, pop_w - 1, pop_h - 1], outline=(6, 182, 212), width=1
        )
        title_h = 26
        draw.rectangle([1, 1, pop_w - 2, title_h], fill=(20, 20, 45, 255))
        draw.line([1, title_h, pop_w - 2, title_h], fill=(31, 41, 55, 255))
        cid = getattr(state, "console_active_id", 1)
        draw.text(
            (8, 6), f"CONSOLE  (Console {cid})", fill=(6, 182, 212), font=_font
        )
        pad_x, pad_y = 8, title_h + 6
        line_h = font_sz + 3
        max_visible = max(1, (pop_h - pad_y - 4) // line_h)
        lines = []
        for entry in list(getattr(state, "console_history", [])):
            cmd = str(entry.get("cmd", "")).strip()
            out = str(entry.get("out", "")).strip()
            if cmd:
                lines.append((cmd, (34, 211, 238)))
            for ol in out.split("\n"):
                ol = ol.rstrip()
                if ol:
                    lines.append((ol, (156, 163, 175)))
        visible = lines[-max_visible:]
        for i, (text, color) in enumerate(visible):
            draw.text(
                (pad_x, pad_y + i * line_h), text, fill=color, font=_font
            )
        base = pil_img.convert("RGBA")
        base.paste(overlay, (pop_x, pop_y), overlay)
        return base.convert("RGB")

    def _draw_info_panel(pil_img, items, title):
        """Composite a Galaxy Info or Group Info card at the top-right corner.

        Matches the UI card CSS: right:24px, top:32px, width 260-320px."""
        from PIL import Image as _PIL, ImageDraw, ImageFont
        import platform

        W, H = pil_img.size
        row_h = 18
        title_h = 30
        pad = 8
        gap = 16  # minimum gap between the label and value columns
        font_sz = 11
        try:
            if platform.system() == "Darwin":
                _lf = ImageFont.truetype(
                    "/System/Library/Fonts/Helvetica.ttc", font_sz
                )
                _vf = ImageFont.truetype(
                    "/System/Library/Fonts/Supplemental/Courier New.ttf",
                    font_sz,
                )
            else:
                try:
                    _lf = ImageFont.truetype("DejaVuSans.ttf", font_sz)
                    _vf = ImageFont.truetype("DejaVuSansMono.ttf", font_sz)
                except Exception:
                    _lf = ImageFont.load_default()
                    _vf = _lf
        except Exception:
            _lf = ImageFont.load_default()
            _vf = _lf
        # Size the panel to its content so nothing collides or gets clipped
        # in recordings (the label is left-aligned, the value right-aligned,
        # so a fixed width let long rows overlap). Width = widest
        # label+gap+value row, capped to the frame; height grows with rows.
        _meas = ImageDraw.Draw(_PIL.new("RGB", (1, 1)))

        def _text_w(text, font):
            try:
                b = _meas.textbbox((0, 0), text, font=font)
                return b[2] - b[0]
            except (AttributeError, TypeError):
                return int(len(text) * font_sz * 0.6)

        content_w = _text_w("i  " + title, _lf)
        for row in items:
            lw = _text_w(str(row.get("label", "")), _lf)
            vw = _text_w(str(row.get("value", "")), _vf)
            content_w = max(content_w, lw + gap + vw)
        pan_w = int(min(W - 48, max(260, content_w + pad * 2)))
        n_rows = max(1, len(items))
        pan_h = title_h + pad // 2 + n_rows * row_h + pad
        pan_x = W - 24 - pan_w
        pan_y = 32
        overlay = _PIL.new("RGBA", (pan_w, pan_h), (17, 24, 39, 216))
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(
            [0, 0, pan_w - 1, pan_h - 1], outline=(55, 65, 81), width=1
        )
        draw.rectangle([1, 1, pan_w - 2, title_h - 1], fill=(20, 20, 45, 255))
        draw.line(
            [1, title_h - 1, pan_w - 2, title_h - 1], fill=(31, 41, 55, 255)
        )
        ty = (title_h - font_sz) // 2
        draw.text((pad, ty), "i", fill=(6, 182, 212), font=_lf)
        draw.text((pad + 14, ty), title, fill=(6, 182, 212), font=_lf)
        y = title_h + pad // 2
        for row in items:
            label = str(row.get("label", ""))
            value = str(row.get("value", ""))
            draw.text((pad, y), label, fill=(156, 163, 175), font=_lf)
            try:
                bbox = draw.textbbox((0, 0), value, font=_vf)
                val_w = bbox[2] - bbox[0]
            except AttributeError:
                val_w = int(len(value) * font_sz * 0.6)
            draw.text(
                (pan_w - pad - val_w, y), value, fill=(226, 232, 240), font=_vf
            )
            y += row_h
            if y + row_h > pan_h:
                break
        base = pil_img.convert("RGBA")
        base.paste(overlay, (pan_x, pan_y), overlay)
        return base.convert("RGB")

    def _make_outdir(sub: str) -> pathlib.Path:
        outdir = pathlib.Path.cwd() / sub
        outdir.mkdir(parents=True, exist_ok=True)
        return outdir

    def _provenance_note(media) -> None:
        """Write <media>.provenance.txt beside a saved screenshot or
        recording: what it shows and what made it (never fails the save)."""
        try:
            import datetime

            from visage import _version

            media = pathlib.Path(str(media))
            if not media.exists():
                return
            model = scene.active_model
            path = getattr(model, "path", None) or getattr(
                getattr(model, "cfg", None), "par_path", ""
            )
            lines = [
                f"ViSAGE {_version.__version__}, "
                f"{datetime.datetime.now().isoformat(timespec='seconds')}",
                f"Model: {getattr(model, 'name', '?')} ({path})",
                f"Snapshot: {scene.current_snap} ({scene.snap_label})",
                "Drawn with every galaxy and halo"
                + (
                    " (the live view was showing a sample)"
                    if DILUTION.enabled
                    else ""
                )
                + ".",
                "",
                *list(state.prov_warnings or []),
                *list(state.prov_lines or []),
            ]
            stem = media.with_suffix("") if media.suffix else media
            note = stem.with_name(stem.name + ".provenance.txt")
            note.write_text("\n".join(lines) + "\n")
        except Exception:
            pass

    def _take_screenshot(ext: str) -> None:
        try:
            sess = _get_session_dir()
            name = _resolve_name(state.screenshot_label, "screenshot")
            path = sess / f"{name}.{ext}"
            if path.exists():
                import datetime

                ts = datetime.datetime.now().strftime("%H%M%S")
                path = sess / f"{name}_{ts}.{ext}"
            pb_active = bool(getattr(state, "playback_active", False))
            pf = full_frame(str(getattr(state, "playback_frame", "") or ""))
            if pb_active and pf.startswith("data:image"):
                import base64
                import io as _io
                from PIL import Image as _PIL

                raw = base64.b64decode(pf.split(",", 1)[1])
                pil = _PIL.open(_io.BytesIO(raw)).convert("RGB")
            else:
                with _full_detail():
                    pil = _vtk_to_pil_ssaa(_SCREENSHOT_SUPERSAMPLE)
            pil = _composite_console_overlay(pil)
            save_image(pil, path)
            _provenance_note(path)
            state.last_screenshot = str(path)
        except Exception as e:
            state.last_screenshot = f"ERROR: {e!s}"
        state.flush()

    @ctrl.set("take_screenshot")
    def on_take_screenshot():
        for ext in list(state.screenshot_formats) or ["png"]:
            _take_screenshot(ext)

    # ------------------------------------------------------------------
    # Recording — PNG frames during playback, finalized to GIF/MOV at stop
    # ------------------------------------------------------------------

    _record_task: list = [None]  # asyncio.Task | None

    async def _record_loop():
        """Capture frames for recording.

        PLAYBACK MODE
        -------------
        Reads state.playback_frame — the pre-rendered JPEG the overlay is
        already showing — and writes frames_per_snap copies each time the
        snap advances.  No VTK rendering, no scene.set_snapshot(), zero
        asyncio blocking.  Speed and FPS settings produce exact frame counts:

            frames_per_snap = round(movie_fps / (3.0 * play_speed))

        The pre-rendered frames already have rotation baked in by
        _render_frames(), so rotation is consistent with the overlay.

        LIVE MODE  (no playback active)
        --------------------------------
        Unchanged: passive capture with no rotation, or force-render with
        rotation.  This path is confirmed smooth and is not modified.
        """
        import asyncio, base64 as _b64, io as _io
        import numpy as _np_rec

        movie_fps = max(1, int(_record_state["fps"]))
        record_interval = 1.0 / movie_fps

        def _step_rotation(mode: str, dt: float) -> None:
            parts = mode.split("_")
            sign = 1.0 if parts[0] == "cw" else -1.0
            dps = float(parts[1])
            delta = sign * dps * dt
            cam = scene.plotter.camera
            focal = _np_rec.array(cam.focal_point, dtype=_np_rec.float64)
            pos = _np_rec.array(cam.position, dtype=_np_rec.float64)
            r = pos - focal
            ang = _np_rec.deg2rad(delta)
            c, s = _np_rec.cos(ang), _np_rec.sin(ang)
            rm = _np_rec.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            cam.position = tuple(focal + rm @ r)
            cam.up = (0.0, 1.0, 0.0)

        # Playback-recording state
        _last_pb_snap: list[int | None] = [None]
        _pb_end_snap: list[int | None] = [None]
        _pb_at_end: list[bool] = [False]
        _pb_done: bool = False

        # ── Live-mode frame writer (VTK capture) ──────────────────────────
        def _save_live_frame(force_render: bool = False) -> None:
            # View only: the 3D view as it sits on screen, without the
            # panels (Whole window records those as they are).
            sc = _record_state["scale"]
            q = _record_state["quality"]
            if DILUTION.active:
                # The frame buffer holds the sample: draw everything.
                with _full_detail():
                    raw = _vtk_to_pil_rendered(scale=sc)
            else:
                raw = (
                    _vtk_to_pil_rendered(scale=sc)
                    if force_render
                    else _vtk_to_pil_passive(scale=sc)
                )
            raw = _rec.clear_view(raw, scene.camera.cover_px() * sc)
            if q["scale"] != 1.0:
                raw = _rec.half_size(raw)
            outpath = (
                _record_state["dir"]
                / f"frame_{_record_state['frames']:05d}.jpg"
            )
            raw.save(str(outpath), "JPEG", quality=q["jpeg"])
            _record_state["frames"] += 1
            state.recording_frames = _record_state["frames"]
            state.flush()

        # ── Playback-mode frame writer (pre-rendered JPEG) ─────────────────
        def _save_pb_frames(data_url: str, n: int) -> None:
            """Write ONE unique snap file and record it in snap_files.

            Duplicates are generated later in _finalize_movie with crossfade
            transitions between snaps — no identical-frame runs in the output.

            Fast path (no overlays, no upscale): writes raw JPEG bytes.
            Slow path: decode once, composite overlays, upscale if needed.
            """
            from PIL import Image as _PIL

            sc = _record_state["scale"]
            q = _record_state["quality"]
            raw_bytes = _b64.b64decode(data_url.split(",", 1)[1])
            snap_idx = len(_record_state["snap_files"])
            snap_path = _record_state["dir"] / f"snap_{snap_idx:05d}.jpg"

            img = _PIL.open(_io.BytesIO(raw_bytes)).convert("RGB")
            if sc > 1:
                w, h = img.size
                try:
                    _rs = _PIL.Resampling.LANCZOS
                except AttributeError:
                    _rs = _PIL.LANCZOS
                img = img.resize((w * sc, h * sc), _rs)
            # Playback frames are the full view, panel side included.
            img = _rec.clear_view(
                img,
                scene.camera.cover_px()
                * img.size[0]
                / max(1, scene.plotter.ren_win.GetSize()[0]),
            )
            if q["scale"] != 1.0:
                img = _rec.half_size(img)
            img.save(str(snap_path), "JPEG", quality=q["jpeg"])

            _record_state["snap_files"].append(
                {"file": str(snap_path), "count": n}
            )
            _record_state["frames"] += n
            state.recording_frames = _record_state["frames"]
            state.flush()

        try:
            while _record_state["active"]:
                t0 = asyncio.get_event_loop().time()
                try:
                    pb_active = bool(getattr(state, "playback_active", False))
                    prerender = bool(getattr(state, "prerender_busy", False))
                    rot_mode = str(getattr(state, "rotate_mode", "off"))

                    if pb_active and not _pb_done:
                        if prerender:
                            # Pre-render in progress — wait; don't capture yet
                            pass
                        else:
                            # ── Image-playback: read overlay frames ────────
                            current_snap = int(getattr(state, "snap_num", 0))
                            # (its full-detail copy, with dilution on)
                            pb_frame = full_frame(
                                str(getattr(state, "playback_frame", ""))
                            )

                            # Lazy-init end-snap for one-pass detection
                            if _pb_end_snap[0] is None:
                                snap_max = int(getattr(state, "snap_max", 63))
                                reverse = bool(
                                    getattr(state, "is_reverse", False)
                                )
                                _pb_end_snap[0] = 0 if reverse else snap_max

                            # On every snap change write frames_per_snap
                            # copies of the overlay frame immediately.
                            if current_snap != _last_pb_snap[
                                0
                            ] and pb_frame.startswith("data:"):
                                play_speed = float(
                                    getattr(state, "play_speed", 1)
                                )
                                snap_rate = 3.0 * play_speed
                                frames_per_snap = max(
                                    1, round(movie_fps / snap_rate)
                                )
                                _save_pb_frames(pb_frame, frames_per_snap)
                                _last_pb_snap[0] = current_snap

                            # One-pass: stop when end snap rolls over (repeat)
                            if current_snap == _pb_end_snap[0]:
                                _pb_at_end[0] = True
                            elif _pb_at_end[0]:
                                _pb_done = True

                    elif not pb_active:
                        # ── Live view recording ────────────────────────────
                        _last_pb_snap[0] = None
                        _pb_end_snap[0] = None
                        _pb_at_end[0] = False
                        _pb_done = False

                        rotating = rot_mode not in ("off", "undefined")
                        if rotating:
                            _step_rotation(rot_mode, record_interval)
                            _save_live_frame(force_render=True)
                        else:
                            _save_live_frame(force_render=False)

                except Exception as e:
                    state.last_movie = f"ERROR capturing frame: {e!s}"
                    state.flush()
                    break

                elapsed = asyncio.get_event_loop().time() - t0
                await asyncio.sleep(max(0.001, record_interval - elapsed))
        except asyncio.CancelledError:
            pass

    @ctrl.set("start_recording")
    def on_start_recording():
        # Whole window is started in the browser (visage.js), which needs
        # the click itself to ask for the tab.
        if _record_state["active"] or state.movie_capture == "window":
            return
        import asyncio

        sess = _get_session_dir()
        movie_base = _resolve_name(state.movie_label, "movie")
        # Frames go to a temp subdir prefixed with "_" inside the session.
        # On finalize (gif/mov) the temp dir is deleted; for PNG seq we rename it.
        frames_dir = sess / f"_{movie_base}_frames"
        if frames_dir.exists():
            for f in frames_dir.glob("*"):
                try:
                    f.unlink()
                except OSError:
                    pass
        frames_dir.mkdir(parents=True, exist_ok=True)

        scale = _RES_SCALE.get(str(state.movie_resolution), 1)
        fps = max(1, int(state.movie_fps))
        _record_state.update(
            {
                "active": True,
                "mode": "view",
                "token": None,
                "dir": frames_dir,
                "frames": 0,
                "fps": fps,
                "formats": list(state.movie_formats) or ["gif"],
                "scale": scale,
                "quality": _rec.quality(state.movie_quality),
                "movie_base": movie_base,
                "session": sess,
                # Playback recording: list of {"file": path, "count": n}
                # entries — one per unique snap.  Populated by _save_pb_frames
                # and consumed by _finalize_movie to generate crossfaded output.
                "snap_files": [],
            }
        )
        state.recording_active = True
        state.recording_dir = str(frames_dir)
        state.recording_frames = 0
        state.flush()
        # Schedule the capture loop as a separate task so this handler returns
        # immediately and Trame can process the Stop click while we record.
        _record_task[0] = asyncio.ensure_future(_record_loop())

    def _remove_dir(frames_dir) -> None:
        """Recursively remove a frames temp directory."""
        import pathlib
        import shutil

        try:
            shutil.rmtree(pathlib.Path(frames_dir))
        except OSError:
            pass

    def _finalize_movie(
        frames_dir,
        session_dir,
        movie_base: str,
        fps: int,
        fmt: str,
        gif_loop: bool = True,
        snap_files: list | None = None,
        crf: int = 18,
    ) -> str:
        """Convert PNG sequence in frames_dir → <session>/<movie_base>.<fmt>.
        For PNG sequence, renames the temp frames dir to <session>/<movie_base>/.
        On successful gif/mov, the temp frames dir is removed."""
        import subprocess
        import pathlib

        frames_dir = pathlib.Path(frames_dir)
        session_dir = pathlib.Path(session_dir)

        # Playback recordings: expand unique snap files into a crossfaded
        # frame sequence before encoding.  Live recordings already have
        # frame_*.jpg files and skip this step.
        if snap_files:
            try:
                expand_with_crossfade(frames_dir, snap_files)
            except Exception as exc:
                return f"ERROR (crossfade): {exc!s}"

        if fmt == "png":
            target = session_dir / movie_base
            if target.exists():
                import datetime

                target = (
                    session_dir
                    / f"{movie_base}_{datetime.datetime.now():%H%M%S}"
                )
            frames_dir.rename(target)
            return str(target)

        out_path = session_dir / f"{movie_base}.{fmt}"
        if out_path.exists():
            import datetime

            out_path = (
                session_dir
                / f"{movie_base}_{datetime.datetime.now():%H%M%S}.{fmt}"
            )

        if fmt == "gif":
            try:
                from PIL import Image as _PilGif

                frames = sorted(frames_dir.glob("frame_*.jpg"))
                if not frames:
                    _remove_dir(frames_dir)
                    return "ERROR: no frames captured"
                # Determine even crop from the first frame (applied uniformly).
                _f0 = _PilGif.open(str(frames[0]))
                _w0, _h0 = _f0.size
                _f0.close()
                ew = _w0 if _w0 % 2 == 0 else _w0 - 1
                eh = _h0 if _h0 % 2 == 0 else _h0 - 1
                need_crop = ew != _w0 or eh != _h0
                _palette = shared_palette(frames)
                pil_frames = []
                for p in frames:
                    img = _PilGif.open(str(p)).convert("RGB")
                    if need_crop:
                        img = img.crop((0, 0, ew, eh))
                    # Resize to canonical size if a frame is unexpectedly
                    # different (e.g. live-VTK frames at 2× vs native
                    # playback frames before the scale fix took effect).
                    if img.size != (ew, eh):
                        try:
                            _gif_rs = _PilGif.Resampling.LANCZOS
                        except AttributeError:
                            _gif_rs = _PilGif.LANCZOS
                        img = img.resize((ew, eh), _gif_rs)
                    pil_frames.append(dithered(img, _palette))
                    img.close()
                duration_ms = max(1, int(1000 / fps))
                # loop=0 = infinite, loop=1 = play once
                pil_frames[0].save(
                    str(out_path),
                    save_all=True,
                    append_images=pil_frames[1:],
                    optimize=False,
                    loop=0 if gif_loop else 1,
                    duration=duration_ms,
                )
                _remove_dir(frames_dir)
                return str(out_path)
            except Exception as e:
                return f"ERROR (gif): {e!s}"

        if fmt == "mov":
            from visage.system import find_ffmpeg

            ffmpeg = find_ffmpeg()
            if ffmpeg is None:
                return (
                    "ERROR: ffmpeg not found — install it (brew install "
                    "ffmpeg / winget install ffmpeg / apt install ffmpeg) or "
                    "pip install imageio-ffmpeg"
                )
            cmd = [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(frames_dir / "frame_%05d.jpg"),
                "-c:v",
                "libx264",
                "-crf",
                str(int(crf)),
                "-preset",
                "slow",
                "-pix_fmt",
                "yuv420p",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                str(out_path),
            ]
            try:
                from visage import procs

                # Tracked: stopped with ViSAGE if it closes mid-encode.
                proc = procs.track(
                    subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        start_new_session=not procs.IS_WINDOWS,
                    )
                )
                try:
                    _, err = proc.communicate(timeout=300)
                except subprocess.TimeoutExpired:
                    procs.stop_group(proc)
                    raise
                procs.untrack(proc)
                proc.stderr = err
                if proc.returncode != 0:
                    return f"ERROR (mov): ffmpeg returned {proc.returncode}: {proc.stderr[-300:]}"
                _remove_dir(frames_dir)
                return str(out_path)
            except FileNotFoundError:
                return "ERROR: ffmpeg not found in PATH"
            except Exception as e:
                return f"ERROR (mov): {e!s}"

        return f"ERROR: unknown format {fmt!r}"

    @ctrl.set("stop_recording")
    def on_stop_recording():
        if (
            not _record_state["active"]
            or _record_state.get("mode") == "window"
        ):
            return
        _record_state["active"] = False
        state.recording_active = False
        state.last_movie = "Encoding…"
        state.flush()
        # Cancel the capture task so no new frames get written before finalize.
        if _record_task[0] is not None and not _record_task[0].done():
            _record_task[0].cancel()
        # Finalize (imageio / ffmpeg) can take seconds — run in a thread so
        # the event loop stays responsive while encoding.
        import threading

        snap = dict(_record_state)  # copy current state before thread starts
        # State pushed from the worker thread never reaches the browser
        # (it would stay on "Encoding…"): hand the result back to the loop.
        loop = asyncio.get_running_loop()

        def _publish(result):
            state.last_movie = result
            if result and not str(result).startswith("ERROR"):
                _provenance_note(result)
            state.flush()

        def _do_finalize():
            try:
                result = each_format(
                    snap["formats"],
                    snap["dir"],
                    snap.get("snap_files") or [],
                    lambda fmt, here, files: _finalize_movie(
                        frames_dir=here,
                        session_dir=snap["session"],
                        movie_base=snap["movie_base"],
                        fps=snap["fps"],
                        fmt=fmt,
                        gif_loop=bool(state.movie_loop),
                        snap_files=files,
                        crf=snap["quality"]["crf"],
                    ),
                )
            except Exception as exc:
                result = f"ERROR (finalize): {exc!s}"
            loop.call_soon_threadsafe(_publish, result)

        threading.Thread(target=_do_finalize, daemon=True).start()

    # ── Whole window: the browser records the tab (visage.js) ──────────
    # Start/stop come as triggers; the video arrives over HTTP at
    # /visage/record_upload, keyed by a one-time token, and is turned into
    # frames by ffmpeg, then encoded like any recording.

    @ctrl.trigger("rec_window_start")
    def on_rec_window_start():
        import secrets

        if _record_state["active"]:
            return
        sess = _get_session_dir()
        movie_base = _resolve_name(state.movie_label, "movie")
        frames_dir = sess / f"_{movie_base}_frames"
        _remove_dir(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        _record_state.update(
            {
                "active": True,
                "mode": "window",
                "dir": frames_dir,
                "frames": 0,
                "fps": max(1, int(state.movie_fps)),
                "formats": list(state.movie_formats) or ["gif"],
                "scale": 1,
                "quality": _rec.quality(state.movie_quality),
                "movie_base": movie_base,
                "session": sess,
                "snap_files": [],
                "token": secrets.token_urlsafe(16),
            }
        )
        state.rec_token = _record_state["token"]
        state.recording_active = True
        state.recording_dir = str(frames_dir)
        state.last_movie = ""
        state.flush()

    @ctrl.trigger("rec_window_stop")
    def on_rec_window_stop():
        if not _record_state["active"]:
            return
        _record_state["active"] = False
        state.recording_active = False
        state.last_movie = "Saving…"
        state.flush()

    @ctrl.trigger("rec_window_failed")
    def on_rec_window_failed(message=""):
        """The tab could not be recorded (permission refused, no
        support): nothing is kept."""
        if _record_state.get("mode") == "window" and _record_state.get("dir"):
            _remove_dir(_record_state["dir"])
        _record_state["active"] = False
        _record_state["token"] = None
        state.recording_active = False
        state.rec_token = ""
        state.last_movie = f"ERROR: {message or 'the window was not recorded'}"
        state.flush()

    def _window_frames(snap, video) -> str | None:
        """Frames from the recorded window video; an error, or None."""
        import subprocess

        from visage import procs
        from visage.system import find_ffmpeg

        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            return (
                "ffmpeg not found — install it (brew install ffmpeg / winget "
                "install ffmpeg / apt install ffmpeg) or pip install "
                "imageio-ffmpeg"
            )
        q = snap["quality"]
        cmd = _rec.frames_command(
            ffmpeg, video, snap["dir"], snap["fps"], q["scale"], q["jpeg"]
        )
        proc = procs.track(
            subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=not procs.IS_WINDOWS,
            )
        )
        try:
            _, err = proc.communicate(timeout=600)
        except subprocess.TimeoutExpired:
            procs.stop_group(proc)
            return "ffmpeg took too long reading the recording"
        procs.untrack(proc)
        if proc.returncode != 0:
            return f"ffmpeg returned {proc.returncode}: {err[-300:]}"
        if not any(pathlib.Path(snap["dir"]).glob("frame_*.jpg")):
            return "the recording had no frames"
        return None

    async def _rec_upload(request):
        from aiohttp import web

        token = request.query.get("token", "")
        if (
            not token
            or token != _record_state.get("token")
            or _record_state.get("mode") != "window"
        ):
            return web.Response(status=403, text="no recording expected")
        _record_state["token"] = None  # one upload per recording
        snap = dict(_record_state)
        video = pathlib.Path(snap["dir"]) / "window.webm"
        # Streamed to disk: a long recording is far over aiohttp's 1 MB
        # body limit, which only applies to reading it whole.
        with open(video, "wb") as fh:
            async for chunk in request.content.iter_chunked(1 << 20):
                fh.write(chunk)
        state.last_movie = "Encoding…"
        state.rec_token = ""
        state.flush()
        loop = asyncio.get_running_loop()

        def _publish(result):
            state.last_movie = result
            if result and not str(result).startswith("ERROR"):
                _provenance_note(result)
            state.library_files = _scan_library()
            state.flush()

        def _do_finalize():
            try:
                err = _window_frames(snap, video)
                if err:
                    _remove_dir(snap["dir"])
                    result = f"ERROR: {err}"
                else:
                    video.unlink(missing_ok=True)
                    result = each_format(
                        snap["formats"],
                        snap["dir"],
                        [],
                        lambda fmt, here, files: _finalize_movie(
                            frames_dir=here,
                            session_dir=snap["session"],
                            movie_base=snap["movie_base"],
                            fps=snap["fps"],
                            fmt=fmt,
                            gif_loop=bool(state.movie_loop),
                            snap_files=files,
                            crf=snap["quality"]["crf"],
                        ),
                    )
            except Exception as exc:
                result = f"ERROR (finalize): {exc!s}"
            loop.call_soon_threadsafe(_publish, result)

        import threading

        threading.Thread(target=_do_finalize, daemon=True).start()
        return web.Response(text="ok")

    @ctrl.add("on_server_bind")
    def _bind_rec_upload(wslink_server):
        wslink_server.app.router.add_post("/visage/record_upload", _rec_upload)

    @ctrl.set("track_save")
    def on_track_save():
        """A built track as a movie, encoded like a playback recording."""
        import threading

        images = ctrl.track_images()
        if not images or state.track_saving:
            return
        sess = _get_session_dir()
        movie_base = _resolve_name(state.movie_label, "track")
        frames_dir = sess / f"_{movie_base}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        snap_files = []
        for i, image in enumerate(images):
            path = frames_dir / f"snap_{i:05d}.jpg"
            path.write_bytes(image)
            snap_files.append({"file": str(path), "count": 6})
        formats = list(state.movie_formats) or ["gif"]
        fps = max(1, int(state.movie_fps))
        loop_flag = bool(state.movie_loop)
        state.track_saving = True
        state.track_saved = "Encoding…"
        state.flush()
        loop = asyncio.get_running_loop()

        def _publish(result):
            state.track_saving = False
            state.track_saved = result
            state.library_files = _scan_library()
            state.flush()

        def _do_finalize():
            try:
                result = each_format(
                    formats,
                    frames_dir,
                    snap_files,
                    lambda fmt, here, files: _finalize_movie(
                        frames_dir=here,
                        session_dir=sess,
                        movie_base=movie_base,
                        fps=fps,
                        fmt=fmt,
                        gif_loop=loop_flag,
                        snap_files=files,
                    ),
                )
            except Exception as exc:
                result = f"ERROR (finalize): {exc!s}"
            loop.call_soon_threadsafe(_publish, result)

        threading.Thread(target=_do_finalize, daemon=True).start()

    return {
        "_get_session_dir": _get_session_dir,
        "_safe_label": _safe_label,
    }
