"""Render a story to an MP4, with no one clicking.

The story plays as Story Mode plays it (the same StoryPlayer, scenes and
motions), but on a frame clock (visage.scene.camera_motion.set_clock):
time moves one frame at a time and every frame is drawn, so the movie is
smooth however slowly the machine draws.  Each scene's text (titles,
headings, citations, equations, images, and its title and caption as the
Story card shows them) is drawn onto the frames, and the frames go
straight to ffmpeg (H.264).

A scene whose motion never ends by itself (a fly-through, a looping
sweep) runs for its ``dwell_secs``; ``hold`` is ignored.  Video and audio
overlays and the scene-selector grid are left out.

From the command line (``visage --render``) or Story Mode's "Render
movie" (both call render_story).
"""

from __future__ import annotations

import asyncio
import base64
import io
import re
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np

from visage.scene import camera_motion

STATIC = Path(__file__).resolve().parent.parent / "static"
FONT = STATIC / "fonts" / "SpaceGrotesk-wght.woff2"
# The canvas stories are authored against (visage.js's overlay stage,
# story_mode.build_story_overlays' data-stage-w/h): 1 rem is 16 of its px.
STAGE = (2393, 1133)
REM = 16.0
# The Story card is drawn as it looks in a window this wide.
CARD_WINDOW_W = 1600
DEFAULT_SIZE = (1920, 1080)
DEFAULT_FPS = 30


class Stopped(Exception):
    """The render was stopped."""


class RenderError(RuntimeError):
    """The movie couldn't be made (no ffmpeg, ffmpeg failed)."""


# ── The frame clock ──────────────────────────────────────────────────────


class FrameClock:
    """Story time that moves one frame at a time.  ``sleep(secs)`` makes
    every frame whose moment falls in those seconds (``on_frame``), then
    moves on.  A ``deadline`` cuts the current scene's motion off there
    (``on_deadline``), for motions that never end by themselves."""

    rendering = True

    def __init__(self, fps: float, on_frame) -> None:
        self.fps = float(fps)
        self.t = 0.0
        self.frames = 0
        self.on_frame = on_frame
        self.deadline: float | None = None
        self.on_deadline = None

    def now(self) -> float:
        return self.t

    async def sleep(self, secs: float) -> None:
        end = self.t + max(0.0, float(secs))
        cut = self.deadline is not None and end >= self.deadline - 1e-9
        if cut:
            end = max(self.t, self.deadline)
        while self.frames / self.fps < end - 1e-9:
            self.on_frame()
            self.frames += 1
        self.t = max(self.t, end)
        if cut and self.on_deadline is not None:
            self.on_deadline()
        await asyncio.sleep(0)  # loads and the like carry on


def endless(sc) -> bool:
    """A scene whose motion runs until Next in Story Mode."""
    m = sc.motion or {}
    kind = m.get("kind", "still")
    return kind == "flythrough" or (
        kind == "snapshot_sweep" and bool(m.get("loop", False))
    )


# ── Story text ───────────────────────────────────────────────────────────

_fonts: dict = {}
_DEFAULTS = {  # as engine._OVERLAY_DEFAULTS
    "title": (2.2, 800, False, "#ffffff"),
    "heading": (1.6, 700, False, "#ffffff"),
    "text": (1.15, 400, False, "#e2e8f0"),
    "citation": (0.85, 400, True, "#94a3b8"),
    "equation": (1.6, 400, False, "#ffffff"),
}


def _font(px: float, weight: int):
    from PIL import ImageFont

    key = (max(1, int(round(px))), int(weight))
    if key not in _fonts:
        try:
            f = ImageFont.truetype(str(FONT), key[0])
            f.set_variation_by_axes([min(700, max(300, key[1]))])
        except Exception:  # no woff2 support: matplotlib's own font
            from matplotlib import font_manager

            bold = "bold" if key[1] >= 600 else "normal"
            path = font_manager.findfont(
                font_manager.FontProperties(family="DejaVu Sans", weight=bold)
            )
            f = ImageFont.truetype(path, key[0])
        _fonts[key] = f
    return _fonts[key]


def _rgba(colour: str, alpha: float = 1.0) -> tuple:
    from PIL import ImageColor

    try:
        rgb = ImageColor.getrgb(str(colour))[:3]
    except ValueError:
        rgb = (255, 255, 255)
    return (*rgb, int(round(255 * alpha)))


def _wrap(text: str, font, width: float) -> list[str]:
    """Lines of ``text`` no wider than ``width`` (newlines kept)."""
    lines: list[str] = []
    for para in str(text).split("\n"):
        words, line = para.split(" "), ""
        for w in words:
            trial = f"{line} {w}" if line else w
            if line and font.getlength(trial) > width:
                lines.append(line)
                line = w
            else:
                line = trial
        lines.append(line)
    return lines


def _text_block(text, px, weight, italic, colour, align, width):
    """The text as an RGBA image, wrapped to ``width``."""
    from PIL import Image, ImageDraw

    font = _font(px, weight)
    lines = _wrap(text, font, width)
    step = 1.25 * px
    w = int(np.ceil(max([font.getlength(t) for t in lines] + [1])))
    h = int(np.ceil(step * len(lines)))
    img = Image.new("RGBA", (w + 2, h + 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for k, t in enumerate(lines):
        lw = font.getlength(t)
        x = {"center": (w - lw) / 2, "right": w - lw}.get(align, 0.0)
        # Each line centred in its 1.25 line height, as the browser does.
        d.text((x, k * step + 0.125 * px), t, font=font, fill=_rgba(colour))
    if italic:  # the font has no italic: slant it
        k = 0.2
        img = img.transform(
            (img.width + int(k * img.height), img.height),
            Image.Transform.AFFINE,
            (1, k, -k * img.height, 0, 1, 0),
            resample=Image.Resampling.BICUBIC,
        )
    return img


def _equation(latex: str, px: float, colour: str):
    """A LaTeX equation drawn by matplotlib's mathtext (None if it can't)."""
    from matplotlib.figure import Figure
    from PIL import Image

    tex = str(latex).strip().strip("$")
    for a, b in (("\\[", ""), ("\\]", ""), ("\\(", ""), ("\\)", "")):
        tex = tex.replace(a, b)
    try:
        fig = Figure(dpi=100)
        fig.text(0, 0, f"${tex}$", fontsize=px * 0.72, color=colour)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, bbox_inches="tight")
        return Image.open(buf).convert("RGBA")
    except Exception:
        return None


def _image(src: str):
    from PIL import Image

    s = str(src)
    path = (
        STATIC / s.split("/sage_static/", 1)[1]
        if "/sage_static/" in s
        else Path(s)
    )
    try:
        return Image.open(path).convert("RGBA")
    except Exception:
        return None


def _length(v, whole: float, scale: float) -> float:
    """A CSS length on the stage: a number is a percentage, "150px" pixels."""
    if isinstance(v, (int, float)):
        return float(v) / 100 * whole
    m = re.match(r"\s*(-?[\d.]+)\s*(px|%)?", str(v))
    if not m:
        return 0.0
    if m.group(2) == "%":
        return float(m.group(1)) / 100 * whole
    return float(m.group(1)) * scale


def _shadowed(img, s: float):
    """``img`` with the overlays' text shadow (0 2px 8px black 80%)."""
    from PIL import Image, ImageFilter

    pad = int(np.ceil(10 * s))
    out = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad))
    shadow = Image.new("RGBA", out.size, (0, 0, 0, 0))
    alpha = img.getchannel("A").point(lambda a: int(a * 0.8))
    black = Image.new("RGBA", img.size, (0, 0, 0, 255))
    black.putalpha(alpha)
    shadow.paste(black, (pad, pad + int(round(2 * s))))
    shadow = shadow.filter(ImageFilter.GaussianBlur(4 * s))
    out.alpha_composite(shadow)
    out.alpha_composite(img, (pad, pad))
    return out, pad


def text_layer(sc, size: tuple[int, int]):
    """Everything Story Mode draws over the view in scene ``sc``, as one
    transparent image of ``size``: its overlays on the stage (scaled to
    fit and centred, as in the browser) and its Story card."""
    from PIL import Image

    W, H = size
    s = min(W / STAGE[0], H / STAGE[1])
    ox, oy = (W - STAGE[0] * s) / 2, (H - STAGE[1] * s) / 2
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for o in sc.overlays or []:
        kind = o.get("kind", "text")
        if kind in ("video", "audio", "scene_menu"):
            continue
        if kind == "image":
            img = _image(o.get("src", ""))
            if img is None:
                continue
            w = o.get("width", 140)  # a bare number is px (engine)
            w = (
                float(w)
                if isinstance(w, (int, float))
                else _length(w, STAGE[0], 1.0)
            )
            w = max(1, int(round(w * s)))
            img = img.resize(
                (w, max(1, int(round(img.height * w / img.width))))
            )
            op = float(o.get("opacity", 1.0))
            if op < 1:
                a = np.asarray(img.getchannel("A"), dtype=np.float32) * op
                img.putalpha(Image.fromarray(a.astype(np.uint8), "L"))
            pad = 0
        else:
            size_rem, weight, italic, colour = _DEFAULTS.get(
                kind, _DEFAULTS["text"]
            )
            px = float(o.get("size", size_rem)) * REM * s
            colour = o.get("color", colour)
            img = None
            if kind == "equation":
                img = _equation(o.get("latex", ""), px, colour)
            if img is None:
                text = (
                    o.get("latex", "")
                    if kind == "equation"
                    else o.get("text", "")
                )
                if not str(text).strip():
                    continue
                img = _text_block(
                    text,
                    px,
                    int(o.get("weight", weight)),
                    bool(o.get("italic", italic)),
                    colour,
                    o.get("align", "left"),
                    float(o.get("max_width", 60)) / 100 * STAGE[0] * s,
                )
            img, pad = _shadowed(img, s)
        anchor = str(o.get("anchor", "top-left"))
        x = _length(o.get("x", 6.0), STAGE[0], 1.0) * s
        y = _length(o.get("y", 6.0), STAGE[1], 1.0) * s
        bw, bh = img.width - 2 * pad, img.height - 2 * pad
        if anchor.endswith("left"):
            left = ox + x
        elif anchor.endswith("right"):
            left = ox + STAGE[0] * s - x - bw
        else:
            left = ox + (STAGE[0] * s - bw) / 2
        if anchor.startswith("top"):
            top = oy + y
        elif anchor.startswith("bottom"):
            top = oy + STAGE[1] * s - y - bh
        else:
            top = oy + (STAGE[1] * s - bh) / 2
        layer.alpha_composite(
            img, (int(round(left - pad)), int(round(top - pad)))
        )
    card = _card(sc.title, sc.caption, W)
    if card is not None:
        k = W / CARD_WINDOW_W
        layer.alpha_composite(
            card,
            (int(W - 16 * k - card.width), int(H - 18 * k - card.height)),
        )
    return layer


def _card(title: str, caption: str, W: int):
    """The Story card (lower right) with the scene's title and caption, as
    Story Mode shows it, without its buttons."""
    from PIL import Image, ImageDraw

    title, caption = str(title or "").strip(), str(caption or "").strip()
    if not (title or caption):
        return None
    k = W / CARD_WINDOW_W
    width, px, py = 320 * k, 12 * k, 8 * k
    inner = width - 2 * px
    tf, cf = _font(0.92 * REM * k, 700), _font(0.82 * REM * k, 400)
    tlines = _wrap(title, tf, inner) if title else []
    clines = _wrap(caption, cf, inner) if caption else []
    tstep, cstep = 1.3 * 0.92 * REM * k, 1.35 * 0.82 * REM * k
    h = 2 * py + tstep * len(tlines) + (4 * k if tlines and clines else 0)
    h += cstep * len(clines)
    img = Image.new(
        "RGBA", (int(np.ceil(width)), int(np.ceil(h))), (0, 0, 0, 0)
    )
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        (0, 0, img.width - 1, img.height - 1),
        radius=6 * k,
        fill=(8, 12, 20, 219),
        outline=(34, 211, 238, 255),
        width=max(1, int(round(k))),
    )
    yy = py
    for t in tlines:
        d.text((px, yy), t, font=tf, fill=(255, 255, 255, 255))
        yy += tstep
    if tlines and clines:
        yy += 4 * k
    for t in clines:
        d.text((px, yy), t, font=cf, fill=_rgba("#cbd5e1"))
        yy += cstep
    return img


# ── The movie ────────────────────────────────────────────────────────────


def even_size(text: str | None) -> tuple[int, int]:
    """'1920x1080' as (width, height), each made even (H.264 needs it)."""
    if not text:
        return DEFAULT_SIZE
    m = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", str(text))
    if not m:
        raise ValueError(
            f"size {text!r}: give it as WIDTHxHEIGHT, e.g. 1920x1080"
        )
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64:
        raise ValueError(f"size {text!r} is too small")
    return w - w % 2, h - h % 2


class _Encoder:
    """Frames (RGB arrays) into ffmpeg, H.264, as they are made."""

    def __init__(self, out: Path, size, fps: float, crf: int) -> None:
        from visage import procs
        from visage.system import find_ffmpeg

        ffmpeg = find_ffmpeg()
        if ffmpeg is None:
            raise RenderError(
                "ffmpeg not found: install it (brew install ffmpeg / "
                "apt install ffmpeg / module load ffmpeg) or "
                "pip install imageio-ffmpeg"
            )
        self.out = out
        self.log = out.with_suffix(".ffmpeg.log")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out),
        ]  # fmt: skip
        self._err = open(self.log, "wb")
        self.proc = procs.track(
            subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._err,
                start_new_session=not procs.IS_WINDOWS,
            )
        )

    def write(self, rgb: np.ndarray) -> None:
        try:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        except (BrokenPipeError, OSError) as exc:
            raise RenderError(self._failure()) from exc

    def _failure(self) -> str:
        self._err.flush()
        try:
            tail = self.log.read_text(errors="replace").strip()[-400:]
        except OSError:
            tail = ""
        return f"ffmpeg failed: {tail or 'no message'}"

    def finish(self) -> None:
        from visage import procs

        try:
            self.proc.stdin.close()
        except OSError:
            pass
        code = self.proc.wait()
        procs.untrack(self.proc)
        self._err.close()
        if code != 0:
            raise RenderError(self._failure())
        self.log.unlink(missing_ok=True)

    def abandon(self) -> None:
        from visage import procs

        try:
            self.proc.stdin.close()
        except OSError:
            pass
        procs.stop_group(self.proc)
        procs.untrack(self.proc)
        self._err.close()
        self.out.unlink(missing_ok=True)
        self.log.unlink(missing_ok=True)


def _decode(data_url: str):
    from PIL import Image

    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def grab(scene, size: tuple[int, int]):
    """The view as it is now, drawn off-screen at ``size`` in full detail
    and without the side panel's offset, as a PIL image; the window is put
    back as it was."""
    from PIL import Image

    from visage.scene.dilution import full_detail
    from visage.story.engine import capture_window

    rw = scene.plotter.ren_win
    was = (tuple(rw.GetSize()), rw.GetOffScreenRendering())
    panel = getattr(scene.camera, "_panel_open", False)
    try:
        rw.SetOffScreenRendering(1)
        rw.SetSize(*size)
        scene.camera.set_panel(False)
        with full_detail(scene):
            arr = capture_window(rw)
    finally:
        rw.SetSize(*was[0])
        rw.SetOffScreenRendering(was[1])
        scene.camera.set_panel(panel)
    return Image.fromarray(arr[:, :, :3], "RGB")


@asynccontextmanager
async def _staged(player, story, size):
    """The viewer set up to play ``story`` at ``size`` off-screen (the
    user's state kept, the sandbox loaded, motions pre-rendered, every
    point drawn), then put back as it was."""
    if not story.scenes:
        raise RenderError("the story has no scenes")
    if player._story is not None:
        raise RenderError("this player has a story open: exit it first")
    from visage.scene.dilution import full_detail

    W, H = size
    scene, st = player._scene, player.state
    rw = scene.plotter.ren_win
    was = dict(
        size=tuple(rw.GetSize()),
        off=rw.GetOffScreenRendering(),
        panel=getattr(scene.camera, "_panel_open", False),
    )
    player._push = lambda: None  # no frames to a browser meanwhile
    try:
        rw.SetOffScreenRendering(1)
        rw.SetSize(W, H)
        scene.camera.set_panel(False)
        player._story, player._index = story, 0
        player._playing, player._paused = True, False
        player._save_user_state()
        if hasattr(scene, "set_labels_enabled"):
            scene.set_labels_enabled(False)
        st.panels_hidden = True
        st.flush()
        with full_detail(scene):
            await player._preload_sandbox(story)
            await player._prerender_motions(story)
            st.playback_active = False
            yield
    finally:
        camera_motion.set_clock(None)
        del player._push  # the class's own again
        player._playing = False
        player._story = None
        st.story_active = False
        st.story_playing = False
        st.story_overlays_json = "[]"
        st.playback_active = False
        player._frame_cache.clear()
        if hasattr(scene, "set_labels_enabled"):
            scene.set_labels_enabled(True)
        try:
            await player._restore_models()
            player._restore_user_state()
        finally:
            rw.SetSize(*was["size"])
            rw.SetOffScreenRendering(was["off"])
            scene.camera.set_panel(was["panel"])
            st.flush()


def _picture(player, size, layers, shown):
    """What is on screen now, with the scene's text: the playback overlay
    (a pre-rendered frame) when it is up, else the view."""
    from PIL import Image

    W, H = size
    st = player.state
    rw = player._scene.plotter.ren_win
    if tuple(rw.GetSize()) != (W, H):
        rw.SetSize(W, H)
    if getattr(st, "playback_active", False) and st.playback_frame:
        if shown.get("url") is not st.playback_frame:
            shown["url"] = st.playback_frame
            shown["img"] = _decode(st.playback_frame)
        img = shown["img"]
        if img.size != (W, H):
            img = img.resize((W, H), Image.Resampling.LANCZOS)
    else:
        arr = player._capture_image()
        if arr is None:
            raise RenderError("couldn't read the view back")
        img = Image.fromarray(arr[:, :, :3], "RGB")
    i = player._index
    if i not in layers:
        layers[i] = text_layer(player._story.scenes[i], size)
    img = img.convert("RGBA")
    img.alpha_composite(layers[i])
    return img.convert("RGB")


async def render_story(
    player,
    story,
    out: str | Path,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    fps: float = DEFAULT_FPS,
    quality: str = "high",
    progress=None,
    stopped=lambda: False,
) -> Path:
    """Play ``story`` on ``player`` (a StoryPlayer) frame by frame into the
    MP4 ``out``.  ``progress(scene, scenes, frames, fps)`` is told at each
    scene and each second of movie; ``stopped()`` true stops it (Stopped;
    no file is left).  The viewer is put back as it was afterwards."""
    from visage.utils import recording as rec

    if not story.scenes:
        raise RenderError("the story has no scenes")
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = _Encoder(out, size, fps, rec.quality(quality)["crf"])
    layers: dict = {}
    shown: dict = {}
    n = len(story.scenes)

    def frame() -> None:
        if stopped():
            raise Stopped()
        enc.write(np.asarray(_picture(player, size, layers, shown)))
        if progress is not None and clock.frames % max(1, int(fps)) == 0:
            progress(player._index, n, clock.frames, fps)

    clock = FrameClock(fps, frame)

    def cut() -> None:
        player._playing = False

    clock.on_deadline = cut
    ok = False
    try:
        async with _staged(player, story, size):
            camera_motion.set_clock(clock)
            for i, sc in enumerate(story.scenes):
                if progress is not None:
                    progress(i, n, clock.frames, fps)
                clock.deadline = None
                player._playing = True
                await player.apply_scene(i, transition=i > 0)
                if endless(sc):
                    clock.deadline = clock.t + max(0.0, float(sc.dwell_secs))
                await player._run_motion(sc)
                if stopped():
                    raise Stopped()
            clock.deadline = None
            if progress is not None:
                progress(n, n, clock.frames, fps)
        if clock.frames == 0:
            raise RenderError(
                "the story has no time in it (no dwell or motion)"
            )
        enc.finish()
        ok = True
        return out
    finally:
        if not ok:
            enc.abandon()


async def render_stills(
    player,
    story,
    folder: str | Path,
    *,
    size: tuple[int, int] = DEFAULT_SIZE,
    progress=None,
    stopped=lambda: False,
) -> list[Path]:
    """One PNG of each scene of ``story`` into ``folder``: the scene as it
    stands once staged (its camera, snapshot and settings), with its text.
    Files are named <story>_<NN>_<scene id>.png.  The viewer is put back
    as it was afterwards."""
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(story.source_path).stem if story.source_path else "story"
    made: list[Path] = []
    layers: dict = {}
    n = len(story.scenes)
    try:
        async with _staged(player, story, size):
            for i, sc in enumerate(story.scenes):
                if stopped():
                    raise Stopped()
                if progress is not None:
                    progress(i, n, len(made), 1)
                await player.apply_scene(i, transition=False)
                safe = (
                    re.sub(r"[^\w.-]+", "_", str(sc.id)).strip("_") or "scene"
                )
                path = folder / f"{stem}_{i + 1:02d}_{safe}.png"
                _picture(player, size, layers, {}).save(path)
                made.append(path)
            if progress is not None:
                progress(n, n, len(made), 1)
    except BaseException:
        for p in made:  # stopped or failed: none left half-done
            p.unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass
        raise
    return made
