"""Fast JPEG encoding for the frames trame sends to the browser.

trame-vtk renders each frame and hands it to VTK's built-in JPEG encoder.
That encoder is built without SIMD.  At quality 100 it needs ~35 ms for a
typical ViSAGE frame, three to four times longer than the GPU takes to draw
it, which caps the frame rate and makes the view lag a frame behind input.
Pillow's libjpeg-turbo produces the same quality-100 JPEG in ~3 ms.

``install()`` swaps trame's frame step for render, read back, encode with
Pillow, at the same resolution and quality.  Encoding finishes before the
frame is sent, so each push carries the image just drawn and none are
dropped.

During a mouse drag trame asks for frames on a timer, capped at 30 fps;
the cap is raised to MAX_FPS, and a tick with no input since the last frame
(the mouse held still) sends nothing instead of drawing the same frame
again.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import os
import io
import itertools
import time

from PIL import Image

from visage.scene.camera_motion import MOTION_FPS

# Highest frame rate trame's interaction timer may reach.
MAX_FPS = MOTION_FPS

_installed: list[bool] = []
_mtime = itertools.count(1)
# Set by anything that may change the picture; cleared by each render.
_dirty = [True]
_in_timer = [False]
# Called after every frame sent (e.g. to hold back background work).
on_frame: list = []
# How many frames are still on their way to the browser (set by the app
# from the websocket's network monitor), and the most a mouse drag may
# have in flight: a drag tick beyond it skips its frame, so a slow link or
# a slow machine drops frames instead of queueing them -- the view keeps
# up with the mouse and stops when it stops, rather than replaying a
# backlog of old frames.
backlog = [lambda: 0]
MAX_IN_FLIGHT = 2

# End-to-end flow control.  Frames leave the server at once on a local
# link, so a slow *browser* (decoding large JPEGs) falls behind without the
# server seeing a backlog: frames pile up in the browser, and clicks wait
# behind them.  So after a frame the server sends a tiny ping that the page
# answers once it has worked through everything before it (visage.js);
# while a ping is unanswered for longer than BROWSER_SLACK, drag frames are
# skipped, keeping the browser within a frame or two of now.  An answer
# that never comes (a closed or old page) stops holding after PING_GIVEUP.
BROWSER_SLACK = 0.06  # s
PING_GIVEUP = 2.0  # s
_ping = {"id": 0, "sent": None}
# Sends ping `id` to the page (set by the app).
ping_sender: list = [None]
last_frame = [0.0]  # monotonic time of the last frame sent
last_render_s = [0.0]  # how long the last frame sent took to render
# Counters for `visage --diagnose`: frames sent, drag frames skipped (the
# browser or the link behind), and how long the page took to catch up to
# each ping (s).  Reset by whoever reads them.
stats = {"sent": 0, "skipped": 0, "catch_up": []}
# For `visage --diagnose`: send frames at this JPEG quality instead of the
# view's (None: the view's own).
quality_override: list = [None]
# Frames are rendered at the browser's size times this (HD's Standard
# render resolution on a Retina screen: 1 / the pixel ratio).  The page
# stretches a smaller frame to fill the view.
render_scale: list = [1.0]


def pong(ping_id) -> None:
    """The page has caught up to ping `ping_id`."""
    try:
        if int(ping_id) == _ping["id"] and _ping["sent"] is not None:
            stats["catch_up"].append(time.monotonic() - _ping["sent"])
            _ping["sent"] = None
    except (TypeError, ValueError):
        pass


def browser_behind() -> bool:
    if os.environ.get("VISAGE_BROWSER_FLOW", "1") == "0":
        return False
    sent = _ping["sent"]
    if sent is None:
        return False
    late = time.monotonic() - sent
    if late > PING_GIVEUP:
        _ping["sent"] = None  # no answer coming: stop holding back
        return False
    return late > BROWSER_SLACK


def _send_ping() -> None:
    if ping_sender[0] is None or _ping["sent"] is not None:
        return
    _ping["id"] += 1
    _ping["sent"] = time.monotonic()
    try:
        ping_sender[0](_ping["id"])
    except Exception:
        _ping["sent"] = None


def _mark_dirty(*_args) -> None:
    _dirty[0] = True


def _quiet_closed_sockets() -> None:
    """Drop the error a frame raises when it is sent just as a browser tab
    closes.  wslink still lists the closing socket, the send fails inside
    a task nobody awaits, and asyncio prints a traceback, almost every time
    a tab closes while the view is moving.  It is harmless."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    previous = loop.get_exception_handler()
    if getattr(previous, "_visage_quiet", False):
        return

    def handler(loop, context):
        if isinstance(context.get("exception"), ConnectionResetError):
            return
        if previous is not None:
            previous(loop, context)
        else:
            loop.default_exception_handler(context)

    handler._visage_quiet = True
    loop.set_exception_handler(handler)


def _marking(method):
    # functools.wraps keeps the attributes @export_rpc put on the method;
    # without them trame no longer routes the RPC to it.
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        _dirty[0] = True
        return method(self, *args, **kwargs)

    return wrapper


class _Grabber:
    """Reads a render window's back buffer the way vtkWebApplication does."""

    def __init__(self, view) -> None:
        from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

        self._w2i = vtkWindowToImageFilter()
        self._w2i.SetInput(view)
        self._w2i.SetScale(1)
        self._w2i.ReadFrontBufferOff()
        self._w2i.ShouldRerenderOff()
        self._w2i.SetInputBufferTypeToRGB()

    def jpeg(self, quality: int) -> tuple[bytes, tuple[int, int]]:
        self._w2i.Modified()
        self._w2i.Update()
        img = self._w2i.GetOutput()
        w, h, _ = img.GetDimensions()
        pixels = memoryview(img.GetPointData().GetScalars())
        # VTK rows run bottom-up; a -1 stride flips them without a copy.
        frame = Image.frombuffer("RGB", (w, h), pixels, "raw", "RGB", 0, -1)
        out = io.BytesIO()
        frame.save(out, "JPEG", quality=int(quality))
        return out.getvalue(), (w, h)


def render_jpeg(
    view, quality: int, grabbers: dict
) -> tuple[bytes, tuple[int, int]]:
    """Render ``view`` and return (JPEG bytes, (width, height))."""
    grabber = grabbers.get(view)
    if grabber is None:
        grabber = grabbers[view] = _Grabber(view)
    with _pixel_sizes(view, render_scale[0]):
        view.Render()
    return grabber.jpeg(quality)


@contextlib.contextmanager
def _pixel_sizes(view, scale: float):
    """Points and lines (sized in pixels) scaled with the frame while it
    renders, so they look the same at any render_scale."""
    if scale == 1.0:
        yield
        return
    props = []
    rens = view.GetRenderers()
    rens.InitTraversal()
    for _ in range(rens.GetNumberOfItems()):
        actors = rens.GetNextItem().GetActors()
        actors.InitTraversal()
        for _ in range(actors.GetNumberOfItems()):
            p = actors.GetNextActor().GetProperty()
            props.append((p, p.GetPointSize(), p.GetLineWidth()))
            p.SetPointSize(p.GetPointSize() * scale)
            p.SetLineWidth(p.GetLineWidth() * scale)
    try:
        yield
    finally:
        for p, ps, lw in props:
            p.SetPointSize(ps)
            p.SetLineWidth(lw)


def install() -> None:
    """Patch trame-vtk's image delivery (once per process)."""
    if _installed:
        return
    from trame_vtk.modules.vtk.protocols import (
        vtkWebMouseHandler,
        vtkWebPublishImageDelivery,
    )

    D = vtkWebPublishImageDelivery
    original = D.still_render
    grabbers: dict = {}
    observed: set[int] = set()

    # Input and explicit pushes mark the picture as changed.  Everything
    # else trame does to a view (camera reset/update, ...) fires the
    # application's UpdateEvent, observed below.
    D.image_push = _marking(D.image_push)
    vtkWebMouseHandler.mouse_interaction = _marking(
        vtkWebMouseHandler.mouse_interaction
    )
    vtkWebMouseHandler.update_zoomFromWheel = _marking(
        vtkWebMouseHandler.update_zoomFromWheel
    )

    animate = D.animate

    @functools.wraps(animate)
    def timed_animate(self):
        _in_timer[0] = True
        try:
            animate(self)
        finally:
            _in_timer[0] = False

    D.animate = timed_animate

    start_view_animation = D.start_view_animation

    @functools.wraps(start_view_animation)
    def faster_start(self, *args, **kwargs):
        self.max_frame_rate = max(self.max_frame_rate, MAX_FPS)
        return start_view_animation(self, *args, **kwargs)

    D.start_view_animation = faster_start

    def still_render(self, options):
        if self.decode:  # base64 delivery: not used by ViSAGE
            return original(self, options)
        begin = time.time()
        view = self.get_view(options["view"])
        if not view:
            return original(self, options)
        if id(self.app) not in observed:
            observed.add(id(self.app))
            self.app.AddObserver("UpdateEvent", _mark_dirty)
            _quiet_closed_sockets()
        if _in_timer[0] and not _dirty[0]:
            return {"image": None, "stale": False, "memsize": 0}
        if _in_timer[0]:
            try:
                behind = backlog[0]() > MAX_IN_FLIGHT or browser_behind()
            except Exception:
                behind = False
            if behind:
                # Still dirty: the next tick draws the latest view.
                stats["skipped"] += 1
                return {"image": None, "stale": False, "memsize": 0}
        _dirty[0] = False
        size = options.get("size")
        if size:
            size = [max(1, int(round(s * render_scale[0]))) for s in size]
        else:
            size = list(view.GetSize()[0:2])
        if size != list(view.GetSize()[0:2]) and size[0] > 10 and size[1] > 10:
            view.SetSize(size)
        quality = quality_override[0] or options.get("quality", 100)
        t_render = time.perf_counter()
        image, real_size = render_jpeg(view, quality, grabbers)
        last_render_s[0] = time.perf_counter() - t_render
        last_frame[0] = time.monotonic()
        stats["sent"] += 1
        _send_ping()
        for fn in on_frame:
            fn()
        return {
            "stale": False,
            "mtime": next(_mtime),
            "size": list(real_size),
            "memsize": len(image),
            "format": "jpeg",
            "global_id": str(self.get_global_id(view)),
            "localTime": options.get("localTime", 0),
            "image": image,
            "workTime": round((time.time() - begin) * 1000),
        }

    vtkWebPublishImageDelivery.still_render = still_render
    _installed.append(True)
