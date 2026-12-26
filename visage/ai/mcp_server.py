"""``visage --mcp``: lets an AI assistant drive ViSAGE, over MCP (the Model
Context Protocol, the open standard AI apps use for local tools).

An AI app starts this (stdio).  It then either attaches to a ViSAGE that
is already running (yours, in your browser: ``sessions``, ``attach``), or
starts its own (``start``: with a browser window you can watch, or none),
and passes every other tool to that ViSAGE (visage.ai.control), which
does the work.  A ViSAGE it started is stopped with it (or by ``stop``);
yours is never stopped.

Needs the ``mcp`` package: ``pip install "sage-viewer[ai]"``.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from visage.ai.control import GUIDE, sessions_dir

START_TIMEOUT_S = 900  # a big run's first snapshot can take minutes


def _alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, ValueError):
        return False
    return True


def running_sessions() -> list[dict]:
    """Every ViSAGE running on this machine (stale files skipped)."""
    out = []
    d = sessions_dir()
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            info = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if _alive(info.get("pid", -1)):
            out.append(info)
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Link:
    """The ViSAGE the assistant is driving."""

    def __init__(self) -> None:
        self.session: dict | None = None
        self.own = None  # the ViSAGE process this started (Popen)
        self.log: Path | None = None

    def post(self, tool: str, args: dict, timeout: float = 600):
        if self.session is None:
            live = running_sessions()
            if len(live) == 1:
                self.session = live[0]
            else:
                raise RuntimeError(
                    "not attached to a ViSAGE: "
                    + (
                        "sessions() lists the running ones; attach(port)"
                        if live
                        else "none is running; start(par=...) starts one"
                    )
                )
        s = self.session
        req = urllib.request.Request(
            f"http://127.0.0.1:{s['port']}/visage/ai",
            data=json.dumps({"tool": tool, "args": args}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Visage-Token": s["token"],
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                reply = json.loads(r.read())
        except urllib.error.HTTPError as exc:
            reply = json.loads(exc.read() or b"{}") or {"error": str(exc)}
        except (urllib.error.URLError, ConnectionError) as exc:
            self.session = None
            raise RuntimeError(
                f"the ViSAGE on port {s['port']} doesn't answer ({exc}); "
                "sessions() lists those running"
            ) from exc
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "failed"))
        return reply["result"]

    def start(self, par, lightcone, window, folder) -> dict:
        from visage import procs

        self.stop()
        folder = Path(folder).expanduser() if folder else _default_folder()
        folder.mkdir(parents=True, exist_ok=True)
        port = _free_port()
        cmd = [sys.executable, "-m", "visage", "--port", str(port)]
        if par:
            cmd += ["--par", str(Path(par).expanduser().resolve())]
        if lightcone:
            cmd += ["--lightcone", str(Path(lightcone).expanduser().resolve())]
        logs = folder / "sage_outputs" / "ai"
        logs.mkdir(parents=True, exist_ok=True)
        self.log = logs / f"visage_{port}.log"
        with open(self.log, "wb") as log:
            self.own = procs.track(
                subprocess.Popen(
                    cmd,
                    cwd=folder,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=not procs.IS_WINDOWS,
                )
            )
        t0 = time.time()
        while time.time() - t0 < START_TIMEOUT_S:
            if self.own.poll() is not None:
                tail = self.log.read_text(errors="replace")[-1500:]
                self.own = None
                raise RuntimeError(f"ViSAGE stopped while starting:\n{tail}")
            for s in running_sessions():
                if s["pid"] == self.own.pid:
                    self.session = s
                    if window:
                        webbrowser.open(s["url"])
                    return s
            time.sleep(0.5)
        self.stop()
        raise RuntimeError(
            f"ViSAGE didn't start in {START_TIMEOUT_S} s (log {self.log})"
        )

    def stop(self) -> bool:
        from visage import procs

        if self.own is None:
            return False
        if self.session and self.session.get("pid") == self.own.pid:
            self.session = None
        procs.stop_group(self.own)
        procs.untrack(self.own)
        self.own = None
        return True


def _default_folder() -> Path:
    """Where a ViSAGE started for an assistant works (its outputs go in
    sage_outputs/ai/ there): here, unless that is the filesystem root
    (as when an app starts this), then ~/visage_ai."""
    here = Path.cwd()
    if here == Path(here.anchor) or not os.access(here, os.W_OK):
        return Path.home() / "visage_ai"
    return here


def build(link: Link | None = None):
    """The MCP server (its tools pass through ``link``)."""
    import anyio
    from mcp.server.mcpserver import Image, MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    link = link or Link()
    app = MCPServer("visage", instructions=GUIDE)

    async def in_thread(fn):
        """``fn()`` off the event loop; its failure shown to the assistant."""
        try:
            return await anyio.to_thread.run_sync(fn)
        except (RuntimeError, ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc

    async def fwd(tool: str, **args):
        args = {k: v for k, v in args.items() if v is not None}
        return await in_thread(lambda: link.post(tool, args))

    # ── which ViSAGE ────────────────────────────────────────────────────

    @app.tool()
    async def sessions() -> dict:
        """The ViSAGEs running on this machine (port, run, folder, whether
        it is the one attached)."""
        cur = link.session or {}
        return {"sessions": [
            {
                "port": s["port"],
                "run": s.get("run"),
                "mode": s.get("mode"),
                "folder": s.get("folder"),
                "url": s.get("url"),
                "started": s.get("started"),
                "attached": s.get("pid") == cur.get("pid"),
                "started_by_me": link.own is not None and s["pid"] == link.own.pid,
            }
            for s in running_sessions()
        ]}  # fmt: skip

    @app.tool()
    async def attach(port: int | None = None) -> dict:
        """Drive a running ViSAGE (its port from sessions(); the only one
        if there is just one).  The user sees everything you do in it."""
        live = running_sessions()
        pick = [s for s in live if port is None or s["port"] == int(port)]
        if not pick:
            raise ToolError(
                f"no ViSAGE on port {port}: {[s['port'] for s in live]}"
            )
        if len(pick) > 1:
            raise ToolError(
                f"several running, give a port: {[s['port'] for s in pick]}"
            )
        link.session = pick[0]
        return await fwd("status")

    @app.tool()
    async def start(
        par: str | None = None,
        lightcone: str | None = None,
        window: bool = True,
        folder: str | None = None,
    ) -> dict:
        """Start a ViSAGE of your own and drive it: a SAGE run (its .par
        file), a lightcone (its file), or neither (Launch Mode).  window:
        open it in the browser so the user can watch; False works with no
        display (e.g. an HPC node).  folder: where it works and writes
        (default here, or ~/visage_ai).  Stops one you started before."""
        s = await in_thread(lambda: link.start(par, lightcone, window, folder))
        return {"port": s["port"], "url": s["url"], "folder": s["folder"],
                "window": window, "status": await fwd("status")}  # fmt: skip

    @app.tool()
    async def stop() -> str:
        """Stop the ViSAGE you started (never the user's own)."""
        return "stopped" if link.stop() else "you haven't started one"

    # ── the ViSAGE tools (visage.ai.control) ────────────────────────────

    @app.tool()
    async def help() -> str:  # noqa: A001
        """How to drive ViSAGE, and its Console commands."""
        return await fwd("help")

    @app.tool()
    async def status() -> dict:
        """What ViSAGE shows: run, snapshot, counts, camera, selection."""
        return await fwd("status")

    @app.tool()
    async def command(text: str) -> str:
        """Run a Console command, e.g. 'show only clusters' (help() lists them)."""
        return await fwd("command", text=text)

    @app.tool()
    async def get_state(keys: list[str] | None = None) -> dict:
        """Every setting with its value (no keys), or the given ones in full."""
        return await fwd("get_state", keys=keys)

    @app.tool()
    async def set_state(values: dict) -> dict:
        """Change settings as the panels do, e.g. {"snap_num": 40}."""
        return await fwd("set_state", values=values)

    @app.tool()
    async def controls() -> dict:
        """The buttons you can press."""
        return {"controls": await fwd("controls")}

    @app.tool()
    async def press(name: str, args: list | None = None) -> str:
        """Press a button (controls() lists them), with its arguments if any."""
        return await fwd("press", name=name, args=args)

    @app.tool()
    async def camera(
        position: list[float] | None = None,
        focal_point: list[float] | None = None,
        up: list[float] | None = None,
        view_angle: float | None = None,
        zoom: float | None = None,
        reset: bool = False,
    ) -> dict:
        """Read the camera, or move it (world coordinates, Mpc/h; zoom 2
        moves twice as close to the focal point; reset frames the box)."""
        return await fwd(
            "camera", position=position, focal_point=focal_point, up=up,
            view_angle=view_angle, zoom=zoom, reset=reset or None,
        )  # fmt: skip

    @app.tool()
    async def screenshot(
        width: int = 1280, height: int = 720, save_as: str | None = None
    ):
        """See the view (drawn at width x height, every point); save_as
        also keeps it as a PNG in sage_outputs/ai/."""
        r = await fwd(
            "screenshot", width=width, height=height, save_as=save_as
        )
        img = Image(data=base64.b64decode(r["png"]), format="png")
        return [img, f"saved: {r['saved']}"] if r.get("saved") else img

    @app.tool()
    async def table(
        kind: str = "galaxies",
        fields: list[str] | None = None,
        where: list[list] | None = None,
        sort_by: str | None = None,
        descending: bool = True,
        limit: int = 50,
        snapshot: int | None = None,
    ) -> dict:
        """Galaxy or halo properties of a snapshot (default the one shown).
        where: [[field, op, value], ...] with op one of < <= > >= == !=.
        Rows carry the index the viewer uses (nav_gal_idx selects it)."""
        return await fwd(
            "table", kind=kind, fields=fields, where=where, sort_by=sort_by,
            descending=descending, limit=limit, snapshot=snapshot,
        )  # fmt: skip

    @app.tool()
    async def stories() -> dict:
        """The stories ViSAGE finds (sage_stories/ and the examples)."""
        return {"stories": await fwd("stories")}

    @app.tool()
    async def save_story(name: str, story: dict) -> str:
        """Write a story (Story Mode's JSON) into sage_stories/<name>.json."""
        return await fwd("save_story", name=name, story=story)

    @app.tool()
    async def render(
        story: str | dict,
        kind: str = "movie",
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        quality: str = "high",
        name: str | None = None,
    ) -> dict:
        """Render a story (a title, a file, or the JSON itself) frame by
        frame: kind 'movie' (MP4) or 'stills' (one PNG a scene).  Returns
        a job id: job(id) reports progress and the files."""
        return await fwd(
            "render", story=story, kind=kind, width=width, height=height,
            fps=fps, quality=quality, name=name,
        )  # fmt: skip

    @app.tool()
    async def job(id: str) -> dict:  # noqa: A002
        """How a render is going, and its files when done."""
        return await fwd("job", id=id)

    return app


def main() -> None:
    try:
        import mcp  # noqa: F401
    except ImportError:
        print(
            'visage --mcp needs the mcp package: pip install "sage-viewer[ai]"',
            file=sys.stderr,
        )
        sys.exit(1)
    from visage import procs

    procs.install()
    link = Link()
    try:
        build(link).run("stdio")
    finally:
        link.stop()
        procs.cleanup()
