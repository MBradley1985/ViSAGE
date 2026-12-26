"""AI assistant access, the ViSAGE side: every running ViSAGE can be driven
by an AI assistant through ``visage --mcp`` (visage.ai.mcp_server).

Each ViSAGE serves one extra route, ``POST /visage/ai``, on its own port.
It answers only this machine (loopback) and only requests carrying the
session's token. The port and token are in a session file
(``~/.config/visage/sessions/<pid>.json``, readable by you alone) that is
written when the server starts and removed when it stops. That is how
``visage --mcp`` finds and attaches to a running ViSAGE.

The tools (TOOLS) are read-and-run only. An assistant can see and change
everything shown (the panels' settings, the camera, selections, HD,
stories, plots, exports, recordings, Launch Mode runs) and read the data.
It can't open the terminal, update ViSAGE, delete or rename files, or
close your session (DENY_*). What it makes goes into
``sage_outputs/ai/`` (never over an existing file), and stories into
``sage_stories/``.

``VISAGE_AI=0`` turns all of this off.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import io
import json
import os
import re
import secrets
import time
from pathlib import Path

import numpy as np

# Buttons an assistant may not press: a shell (the terminal), a change to
# ViSAGE itself (updates), deleting or renaming your files, closing your
# session, and the server's own hooks.
DENY_CONTROLS = {
    "check_for_updates",
    "close_app",
    "library_delete",
    "library_rename",
    "region_delete",
    "on_server_bind",
    "on_server_ready",
}
DENY_CONTROL_PREFIXES = ("console_",)  # the Console's terminal (its
# commands are the `command` tool)
DENY_STATE_PREFIXES = ("pty_", "console_", "trame__")

MAX_ROWS = 500

# The app applies a change a moment later (filters are batched, ~0.12 s),
# and some take longer (these flags): a tool that changes the view waits
# for it, so the next screenshot shows the change.
SETTLE_S = 0.3
SETTLE_MAX_S = 120.0
VIEW_BUSY = ("hd_building", "model_loading")
BUSY = (*VIEW_BUSY, "plot_busy", "export_busy", "spec_busy", "mock_busy",
        "survey_busy", "track_busy", "prerender_busy", "story_rendering")  # fmt: skip


class ToolError(Exception):
    """A request the tool refuses or can't do (shown to the assistant)."""


def enabled() -> bool:
    return os.environ.get("VISAGE_AI", "1").strip() not in ("0", "false", "no")


def sessions_dir() -> Path:
    d = os.environ.get("VISAGE_SESSIONS_DIR")
    if d:
        return Path(d)
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "visage" / "sessions"


def _denied_control(name: str) -> bool:
    return name in DENY_CONTROLS or name.startswith(DENY_CONTROL_PREFIXES)


def _denied_state(key: str) -> bool:
    return str(key).startswith(DENY_STATE_PREFIXES)


def _brief(value):
    """A value short enough to list (big ones described, not sent)."""
    if isinstance(value, str) and len(value) > 200:
        kind = "image" if value.startswith("data:image") else "text"
        return f"<{kind}, {len(value)} characters>"
    if isinstance(value, (list, tuple)) and len(value) > 20:
        return f"<list of {len(value)}>"
    if isinstance(value, dict) and len(json.dumps(value, default=str)) > 2000:
        return f"<dict of {len(value)} keys>"
    return value


def _plain(value):
    """JSON-safe."""
    return json.loads(json.dumps(value, default=lambda v: _np(v)))


def _np(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def _safe_name(name: str, default: str) -> str:
    stem = re.sub(r"[^\w.-]+", "_", str(name or "")).strip("._") or default
    return stem[:80]


def _new_path(folder: Path, name: str, ext: str) -> Path:
    """A path in ``folder`` for a new file: never one that exists."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(Path(str(name)).stem if name else "", "view")
    path = folder / f"{stem}{ext}"
    k = 2
    while path.exists():
        path = folder / f"{stem}_{k}{ext}"
        k += 1
    return path


class Tools:
    """What an assistant can do in this ViSAGE (``scene`` None in Launch
    Mode, which has no 3D view)."""

    def __init__(self, server, scene=None) -> None:
        self.server = server
        self.scene = scene
        self.cwd = Path.cwd()
        self.jobs: dict[str, dict] = {}
        self._player = None
        self._stories_written: set[Path] = set()

    @property
    def state(self):
        return self.server.state

    @property
    def ctrl(self):
        return self.server.controller

    @property
    def out(self) -> Path:
        return self.cwd / "sage_outputs" / "ai"

    def _need_scene(self):
        if self.scene is None:
            raise ToolError(
                "this ViSAGE is in Launch Mode (no run open): open a run "
                "first, e.g. start(par=...)"
            )
        return self.scene

    def _show(self) -> None:
        """Send the browser (if any) the new view."""
        try:
            self.ctrl.view_update()
        except Exception:
            pass

    def _busy(self, flags=BUSY) -> list[str]:
        return [f for f in flags if bool(getattr(self.state, f, False))]

    async def _settle(self) -> None:
        """Wait until a change has reached the view (see SETTLE_S)."""
        await asyncio.sleep(SETTLE_S)
        t0 = time.perf_counter()
        while (
            self._busy(VIEW_BUSY) and time.perf_counter() - t0 < SETTLE_MAX_S
        ):
            await asyncio.sleep(0.2)
        self._show()

    # ── the tools ───────────────────────────────────────────────────────

    async def call(self, name: str, args: dict):
        fn = TOOLS.get(name)
        if fn is None:
            raise ToolError(f"no tool {name!r}; tools: {', '.join(TOOLS)}")
        out = fn(self, **(args or {}))
        if asyncio.iscoroutine(out):
            out = await out
        return out

    def status(self) -> dict:
        from visage._version import __version__

        st = self.state
        d = {
            "visage": __version__,
            "folder": str(self.cwd),
            "mode": "launch" if self.scene is None else "viewer",
            "story_open": bool(getattr(st, "story_active", False)),
            "hd_on": bool(getattr(st, "hd_active", False)),
            "outputs": str(self.out),
            "busy": self._busy(),
        }
        sc = self.scene
        if sc is not None:
            try:
                d["run"] = sc.primary_name
                d["snapshot"] = int(sc.current_snap)
                d["snapshot_label"] = sc.snap_label
                d["snapshots"] = int(sc.snap_count)
                halos, gals = sc.active_model.loader.get(sc.current_snap)
                d["galaxies"] = int(gals.count)
                d["halos"] = int(halos.count)
            except Exception as exc:  # a cone, or loading
                d["note"] = f"no box snapshot to report ({exc})"
            d["camera"] = self.camera()
            d["selection"] = self._said("what's selected")
        return d

    def _said(self, text: str) -> str:
        """What a read-only Console command answers (no waiting)."""
        from visage.utils.command_parser import CommandContext, execute_command

        return execute_command(
            text, CommandContext(self.scene, self.state, self.ctrl)
        )

    async def command(self, text: str) -> str:
        """A Console command (``help`` lists them)."""
        from visage.utils.command_parser import CommandContext, execute_command

        self._need_scene()
        t = str(text).strip()
        if t.lower() in ("exit", "quit", "terminal"):
            raise ToolError("the terminal isn't available to assistants")
        out = execute_command(
            t, CommandContext(self.scene, self.state, self.ctrl)
        )
        self.state.flush()
        await self._settle()
        return out or "(ok)"

    def get_state(self, keys: list[str] | None = None) -> dict:
        st = self.state.to_dict()
        if not keys:
            return {
                k: _plain(_brief(v))
                for k, v in sorted(st.items())
                if not _denied_state(k)
            }
        out = {}
        for k in keys:
            if _denied_state(k):
                raise ToolError(f"{k!r} isn't available to assistants")
            if k not in st:
                raise ToolError(f"no setting {k!r} (get_state() lists them)")
            v = st[k]
            out[k] = _plain(
                v if not (isinstance(v, str) and len(v) > 20000) else _brief(v)
            )
        return out

    async def set_state(self, values: dict) -> dict:
        st = self.state
        bad = [k for k in values if _denied_state(k)]
        if bad:
            raise ToolError(f"not available to assistants: {', '.join(bad)}")
        missing = [k for k in values if not st.has(k)]
        if missing:
            raise ToolError(
                f"no setting {', '.join(map(repr, missing))} "
                "(get_state() lists them)"
            )
        for k, v in values.items():
            st[k] = v
        st.flush()
        await self._settle()
        return self.get_state(list(values))

    def controls(self) -> list[str]:
        names = self.ctrl._func_dict
        return sorted(
            n
            for n, f in names.items()
            if f.exists() and not _denied_control(n)
        )

    async def press(self, name: str, args: list | None = None) -> str:
        if _denied_control(name):
            raise ToolError(f"{name!r} isn't available to assistants")
        f = self.ctrl._func_dict.get(name)
        if f is None or not f.exists():
            raise ToolError(f"no control {name!r} (controls() lists them)")
        res = f(*(args or []))
        if asyncio.iscoroutine(res) or isinstance(res, asyncio.Future):
            res = await res
        self.state.flush()
        await self._settle()
        out = "(ok)" if res is None else str(res)[:2000]
        busy = self._busy()
        return out + (f" (still working: {', '.join(busy)})" if busy else "")

    def camera(
        self,
        position: list[float] | None = None,
        focal_point: list[float] | None = None,
        up: list[float] | None = None,
        view_angle: float | None = None,
        zoom: float | None = None,
        reset: bool = False,
    ) -> dict:
        sc = self._need_scene()
        cam = sc.plotter.camera
        if reset:
            self.ctrl.reset_camera()
        if position is not None:
            cam.position = tuple(float(v) for v in position)
        if focal_point is not None:
            cam.focal_point = tuple(float(v) for v in focal_point)
        if up is not None:
            cam.up = tuple(float(v) for v in up)
        if view_angle is not None:
            cam.view_angle = float(view_angle)
        if zoom is not None:  # closer to (or further from) the focal point
            if float(zoom) <= 0:
                raise ToolError("zoom: a positive factor (2 = twice as close)")
            f = np.asarray(cam.focal_point, dtype=float)
            p = np.asarray(cam.position, dtype=float)
            cam.position = tuple(f + (p - f) / float(zoom))
        if any(
            v is not None
            for v in (position, focal_point, up, view_angle, zoom)
        ):
            sc.plotter.render()
            self._show()
        return {
            "position": [float(v) for v in cam.position],
            "focal_point": [float(v) for v in cam.focal_point],
            "up": [float(v) for v in cam.up],
            "view_angle": float(cam.view_angle),
        }

    async def screenshot(
        self, width: int = 1280, height: int = 720, save_as: str | None = None
    ) -> dict:
        from visage.story.render import grab

        sc = self._need_scene()
        await self._settle()
        w = max(64, min(7680, int(width)))
        h = max(64, min(4320, int(height)))
        img = grab(sc, (w - w % 2, h - h % 2))
        buf = io.BytesIO()
        img.save(buf, "PNG")
        out = {"png": base64.b64encode(buf.getvalue()).decode("ascii")}
        if save_as:
            path = _new_path(self.out, save_as, ".png")
            img.save(path)
            out["saved"] = str(path)
        return out

    def table(
        self,
        kind: str = "galaxies",
        fields: list[str] | None = None,
        where: list[list] | None = None,
        sort_by: str | None = None,
        descending: bool = True,
        limit: int = 50,
        snapshot: int | None = None,
    ) -> dict:
        sc = self._need_scene()
        snap = sc.current_snap if snapshot is None else int(snapshot)
        try:
            halos, gals = sc.active_model.loader.get(snap)
        except Exception as exc:
            raise ToolError(f"no box data at snapshot {snap}: {exc}") from exc
        obj = gals if str(kind).startswith("gal") else halos
        n = int(obj.count)
        names = [
            f.name
            for f in dataclasses.fields(obj)
            if f.name not in ("count", "extra")
        ]

        def column(name):
            base, _, axis = name.rpartition("_")
            if name not in names and axis in ("x", "y", "z") and base in names:
                v = np.asarray(getattr(obj, base))
                return v[:, "xyz".index(axis)]
            if name not in names:
                raise ToolError(
                    f"no field {name!r}; fields: {', '.join(names)} "
                    "(an (N, 3) field also as <name>_x/_y/_z)"
                )
            v = getattr(obj, name)
            if not isinstance(v, np.ndarray) or len(v) != n:
                raise ToolError(f"{name!r} isn't a per-object column")
            return v

        if fields is None:
            fields = [
                f
                for f in (
                    "galaxy_id",
                    "stellar_mass",
                    "sfr",
                    "gal_type",
                    "central_mvir",
                    "masses",
                )
                if f in names
            ]
        keep = np.ones(n, dtype=bool)
        ops = {
            "<": np.less,
            "<=": np.less_equal,
            ">": np.greater,
            ">=": np.greater_equal,
            "==": np.equal,
            "!=": np.not_equal,
        }
        for cond in where or []:
            if len(cond) != 3 or cond[1] not in ops:
                raise ToolError(
                    f"where: [field, one of {list(ops)}, value], not {cond}"
                )
            keep &= ops[cond[1]](column(cond[0]), cond[2])
        idx = np.flatnonzero(keep)
        if sort_by:
            order = np.argsort(column(sort_by)[idx], kind="stable")
            idx = idx[order[::-1] if descending else order]
        idx = idx[: max(0, min(MAX_ROWS, int(limit)))]
        cols = [column(f)[idx] for f in fields]
        return {
            "kind": "galaxies" if obj is gals else "halos",
            "snapshot": snap,
            "matching": int(keep.sum()),
            "of": n,
            "fields": ["index", *fields],
            "rows": _plain(
                [[int(i), *[c[k] for c in cols]] for k, i in enumerate(idx)]
            ),
            "all_fields": names,
            "note": "index is the row the viewer uses (e.g. nav_gal_idx)",
        }

    def stories(self) -> list[dict]:
        from visage.story import discover_stories

        return [
            {
                "title": s.title,
                "file": s.source_path,
                "scenes": len(s.scenes),
                "description": s.description,
            }
            for s in discover_stories()
        ]

    def save_story(self, name: str, story: dict) -> str:
        """Write a story (Story Mode's JSON) into sage_stories/."""
        from visage.story.io import save_story, stories_dir
        from visage.story.model import Story

        try:
            obj = Story.from_dict(story)
        except Exception as exc:
            raise ToolError(f"not a valid story: {exc}") from exc
        path = stories_dir() / f"{_safe_name(name, 'ai_story')}.json"
        if path.exists() and path.resolve() not in self._stories_written:
            raise ToolError(
                f"{path.name} exists (not written by you): pick a new name"
            )
        save_story(obj, path)
        self._stories_written.add(path.resolve())
        return str(path)

    def _story(self, story):
        from visage.story.io import find_story
        from visage.story.model import Story

        if isinstance(story, dict):
            try:
                return Story.from_dict(story)
            except Exception as exc:
                raise ToolError(f"not a valid story: {exc}") from exc
        found = find_story(str(story))
        if found is None:
            raise ToolError(f"no story {story!r} (stories() lists them)")
        return found

    def render(
        self,
        story,
        kind: str = "movie",
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        quality: str = "high",
        name: str | None = None,
    ) -> dict:
        """Start rendering a story (a movie or one still a scene); job()
        reports how it goes."""
        from visage.story.engine import StoryPlayer
        from visage.story.render import even_size, render_stills, render_story

        sc = self._need_scene()
        st = self.state
        if getattr(st, "story_active", False) or getattr(
            st, "story_rendering", False
        ):
            raise ToolError(
                "Story Mode is in use in this ViSAGE: exit it first"
            )
        if any(j["state"] == "running" for j in self.jobs.values()):
            raise ToolError("a render is already running (job() for it)")
        if kind not in ("movie", "stills"):
            raise ToolError("kind: 'movie' or 'stills'")
        obj = self._story(story)
        size = even_size(f"{int(width)}x{int(height)}")
        stem = name or (
            Path(obj.source_path).stem if obj.source_path else "story"
        )
        if self._player is None:
            self._player = StoryPlayer(self.server, sc)
        job_id = f"r{len(self.jobs) + 1}"
        job = {"id": job_id, "kind": kind, "state": "running", "progress": ""}
        self.jobs[job_id] = job

        def progress(i, n, frames, fps_):
            job["progress"] = f"scene {min(i + 1, n)} of {n}" + (
                f", {frames / fps_:.1f} s of movie" if kind == "movie" else ""
            )

        async def run():
            t0 = time.perf_counter()
            try:
                if kind == "movie":
                    out = _new_path(self.out, stem, ".mp4")
                    made = await render_story(
                        self._player, obj, out, size=size, fps=int(fps),
                        quality=quality, progress=progress,
                    )  # fmt: skip
                    job["result"] = str(made)
                else:
                    folder = _new_path(self.out, f"{stem}_stills", "")
                    made = await render_stills(
                        self._player, obj, folder, size=size, progress=progress
                    )
                    job["result"] = [str(p) for p in made]
                job["state"] = "done"
            except Exception as exc:
                job["state"] = "failed"
                job["error"] = str(exc)
            job["seconds"] = round(time.perf_counter() - t0, 1)
            self._show()

        job["task"] = asyncio.ensure_future(run())
        return {
            "job": job_id,
            "note": "job(id) reports progress and the result",
        }

    def job(self, id: str) -> dict:  # noqa: A002
        j = self.jobs.get(str(id))
        if j is None:
            raise ToolError(
                f"no job {id!r}; jobs: {', '.join(self.jobs) or 'none'}"
            )
        return {k: v for k, v in j.items() if k != "task"}

    def help(self) -> str:
        from visage.utils.command_parser import _HELP_TEXT

        return (
            GUIDE + "\n\nConsole commands (the `command` tool):\n" + _HELP_TEXT
        )


GUIDE = """\
ViSAGE: a 3D viewer for SAGE26 semi-analytic galaxy models (boxes and
lightcones).  You can see and change everything the viewer shows; you
can't open its terminal, update it, delete files or close the session.

Start with status().  Then:
- command(text): the Console's commands ("show only clusters", ...).
- get_state() lists every setting (panels, filters, colours, snapshot
  `snap_num`, selection `nav_gal_idx`, HD, Story Mode...); set_state({...})
  changes them as the panels do.  controls() lists the buttons; press(name).
- camera(...) reads or moves the camera; screenshot() shows you the view.
- table(...) reads galaxy or halo properties of a snapshot.
- Stories (Story Mode's JSON: scenes with snapshot, camera, settings,
  text overlays, motion): stories(), save_story(name, story),
  render(story, kind="movie"|"stills") then job(id).
Files you make go to sage_outputs/ai/ (never over an existing file)."""


TOOLS = {
    name: getattr(Tools, name)
    for name in (
        "help",
        "status",
        "command",
        "get_state",
        "set_state",
        "controls",
        "press",
        "camera",
        "screenshot",
        "table",
        "stories",
        "save_story",
        "render",
        "job",
    )
}


# ── the endpoint and the session file ────────────────────────────────────


def setup(server, scene=None) -> Tools | None:
    """Give this ViSAGE the assistant endpoint and, once it is serving,
    its session file."""
    if not enabled():
        return None
    tools = Tools(server, scene)
    token = secrets.token_urlsafe(24)
    ctrl = server.controller
    written: list[Path] = []

    async def handle(request):
        from aiohttp import web

        if request.remote not in ("127.0.0.1", "::1", "localhost"):
            return web.json_response(
                {"ok": False, "error": "local only"}, status=403
            )
        if not secrets.compare_digest(
            request.headers.get("X-Visage-Token", ""), token
        ):
            return web.json_response(
                {"ok": False, "error": "bad token"}, status=403
            )
        try:
            body = await request.json()
            result = await tools.call(
                str(body.get("tool")), body.get("args") or {}
            )
            return web.json_response({"ok": True, "result": _plain(result)})
        except ToolError as exc:
            return web.json_response({"ok": False, "error": str(exc)})
        except TypeError as exc:  # wrong arguments
            return web.json_response(
                {"ok": False, "error": f"arguments: {exc}"}
            )
        except Exception as exc:
            return web.json_response(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            )

    @ctrl.add("on_server_bind")
    def _bind(wslink_server):
        wslink_server.app.router.add_post("/visage/ai", handle)

    def remove() -> None:
        for p in written:
            try:
                p.unlink()
            except OSError:
                pass

    @ctrl.add("on_server_ready")
    def _ready(**_):
        port = int(server.port or 0)
        if not port:
            return
        d = sessions_dir()
        try:
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{os.getpid()}.json"
            info = {
                "pid": os.getpid(),
                "port": port,
                "token": token,
                "url": f"http://localhost:{port}/",
                "folder": str(tools.cwd),
                "mode": "launch" if scene is None else "viewer",
                "run": getattr(scene, "primary_name", None) if scene else None,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(info, f)
            written.append(path)
        except OSError:
            return
        from visage import procs

        procs.add_cleanup(remove)
        import atexit

        atexit.register(remove)

    tools.remove_session = remove
    return tools
