"""AI assistant access: a running ViSAGE lists itself (port, token) for
``visage --mcp``, answers only with its token, does what the tools say
(the view changes before a screenshot is taken), and refuses the
terminal, updates, deleting files and closing the session.  Through MCP,
the same tools reach it."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import stat
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from visage.ai import control


def _post(session, tool, args=None, token=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{session['port']}/visage/ai",
        data=json.dumps({"tool": tool, "args": args or {}}).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Visage-Token": token or session["token"],
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _lit(png_b64) -> int:
    from PIL import Image

    a = np.asarray(Image.open(io.BytesIO(base64.b64decode(png_b64))))
    return int(a.astype(np.int64).sum())  # all the light in the picture


def test_tools_refuse_what_assistants_may_not_do():
    assert control._denied_control("console_mode_terminal")
    assert control._denied_control("check_for_updates")
    assert control._denied_control("library_delete")
    assert control._denied_control("close_app")
    assert not control._denied_control("toggle_hd")
    assert control._denied_state("pty_input_raw")
    assert control._denied_state("console_input")
    assert not control._denied_state("snap_num")


def test_new_files_never_replace_old_ones(tmp_path):
    (tmp_path / "view.png").write_bytes(b"x")
    p = control._new_path(tmp_path, "view", ".png")
    assert p.name == "view_2.png"
    assert (
        control._new_path(tmp_path, "../../etc/x", ".png").parent == tmp_path
    )


def test_a_running_visage_is_driven_through_its_endpoint(
    mini_par_path, tmp_path
):
    """A real ViSAGE (its own process, as you'd start it), driven as
    ``visage --mcp`` drives it."""
    import socket
    import subprocess
    import sys
    import time

    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    sessions = tmp_path / "sessions"
    # This checkout's ViSAGE, not an installed copy (cwd is elsewhere).
    repo = str(Path(__file__).resolve().parents[1])
    pypath = os.pathsep.join(
        x for x in (repo, os.environ.get("PYTHONPATH")) if x
    )
    env = {
        **os.environ,
        "VISAGE_SESSIONS_DIR": str(sessions),
        "PYTHONPATH": pypath,
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "visage", "--par", str(mini_par_path),
         "--port", str(port)],
        cwd=tmp_path, env=env, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )  # fmt: skip
    path = sessions / f"{proc.pid}.json"
    try:
        t0 = time.time()
        while not path.exists() and time.time() - t0 < 120:
            assert proc.poll() is None, "ViSAGE stopped while starting"
            time.sleep(0.2)
        mode = stat.S_IMODE(path.stat().st_mode)
        s = json.loads(path.read_text())

        def call(*a, **k):
            return _post(s, *a, **k)

        assert mode == 0o600 and s["pid"] == proc.pid and s["port"] == port
        assert call("status", token="wrong")[0] == 403
        status = call("status")[1]["result"]
        assert status["mode"] == "viewer" and status["galaxies"] > 0
        assert call("command", {"text": "hide galaxies"})[1]["ok"]
        dark = call("screenshot", {"width": 320, "height": 180})[1]["result"]
        assert call("command", {"text": "show all"})[1]["ok"]
        lit = call("screenshot", {"width": 320, "height": 180})[1]["result"]
        # The view shows each change by the time the screenshot is taken.
        assert _lit(lit["png"]) > _lit(dark["png"])
        t = call(
            "table",
            {
                "fields": ["stellar_mass"],
                "sort_by": "stellar_mass",
                "limit": 3,
            },
        )[1]["result"]
        masses = [r[1] for r in t["rows"]]
        assert (
            masses == sorted(masses, reverse=True)
            and t["fields"][0] == "index"
        )
        refused = [
            call("press", {"name": "console_mode_terminal"})[1],
            call("set_state", {"values": {"pty_input_raw": "x"}})[1],
            call("set_state", {"values": {"no_such": 1}})[1],
            call("press", {"name": "close_app"})[1],
        ]
        assert not any(r["ok"] for r in refused)
        assert "assistants" in refused[0]["error"]
        assert call("set_state", {"values": {"galaxy_color_mode": "ssfr"}})[1][
            "result"
        ] == {"galaxy_color_mode": "ssfr"}
        names = call("controls")[1]["result"]
        assert "toggle_hd" in names and "console_mode_terminal" not in names
        assert "show only" in call("help")[1]["result"]
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    assert not path.exists()  # gone with it


def test_mcp_lists_the_tools_and_finds_no_session(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from mcp import Client

    from visage.ai.mcp_server import Link, build

    monkeypatch.setenv("VISAGE_SESSIONS_DIR", str(tmp_path))

    async def main():
        async with Client(build(Link())) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            none = await c.call_tool("sessions", {})
            status = await c.call_tool("status", {})
            return tools, none, status

    tools, none, status = asyncio.run(main())
    assert {"start", "attach", "screenshot", "render", "table"} <= tools
    assert json.loads(none.content[0].text) == {"sessions": []}
    assert status.is_error and "start(par=" in status.content[0].text
