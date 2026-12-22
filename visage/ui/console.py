"""The Console (natural-language commands and terminals) and the Library
(stored screenshots, movies and plots).

Built by build_navigation_panel, which passes in what this uses of its own."""

from __future__ import annotations

import asyncio


from visage.ui import plotting
from visage.ui import tracking


def build(
    server,
    scene,
    *,
    state,
    ctrl,
    _push,
    _resolve_export_indices,
):
    # ------------------------------------------------------------------
    # Console — natural-language command interpreter
    # ------------------------------------------------------------------

    from visage.utils.command_parser import (
        CommandContext,
        execute_command,
    )
    import os as _os
    import sys as _sys
    import base64 as _base64

    _cmd_ctx = CommandContext(scene=scene, state=state, ctrl=ctrl)

    def _python_shim_dir() -> str | None:
        from visage.utils.terminal import python_shim_dir

        return python_shim_dir()

    def _console_shell() -> list[str]:
        """The interactive shell the Console runs: the user's login shell on
        macOS / Linux, PowerShell on Windows."""
        if _sys.platform == "win32":
            import shutil as _shutil_sh

            for _sh in ("pwsh.exe", "powershell.exe"):
                if _shutil_sh.which(_sh):
                    return [_sh, "-NoLogo"]
            return [_os.environ.get("COMSPEC", "cmd.exe")]
        return [_os.environ.get("SHELL", "/bin/bash"), "-l"]

    class _PTYSession:
        """Terminal-backed shell session powering the xterm.js terminal."""

        def __init__(self, cwd: str, env: dict) -> None:
            from visage.utils import terminal as _terminal

            self._term = _terminal.spawn(
                _console_shell(), cwd=cwd, env=env, rows=24, cols=80
            )
            self._dead = False

        def read(self, timeout: float = 1.0) -> bytes | None:
            return self._term.read(timeout)

        def write(self, data: bytes) -> None:
            if not self._dead:
                try:
                    self._term.write(data)
                except (OSError, EOFError):
                    self._dead = True

        def resize(self, rows: int, cols: int) -> None:
            self._term.resize(rows, cols)

        def is_alive(self) -> bool:
            return not self._dead and self._term.is_alive()

        def close(self) -> None:
            self._dead = True
            try:
                self._term.close()
            except Exception:
                pass

    def _make_console_data() -> dict:
        """Per-session state for one console: PTY terminal + SAGE command mode."""
        return {
            "history": [],
            "input": "",
            "mode": "terminal",
            "prompt": "$",
            "pty": None,  # _PTYSession, created lazily on first keystroke
            "counter": 0,
        }

    _consoles_data: dict[int, dict] = {1: _make_console_data()}
    _active_console = [1]
    _console_id_counter = [1]

    from visage import procs as _procs

    def _kill_all_ptys() -> None:
        for d in _consoles_data.values():
            pty_sess = d.get("pty")
            if pty_sess:
                pty_sess.close()

    _procs.add_cleanup(_kill_all_ptys)

    def _truncate(text: str, n: int = 4000) -> str:
        if len(text) <= n:
            return text
        return text[:n] + f"\n… [{len(text) - n} chars truncated]"

    def _save_active() -> None:
        """Snapshot the state vars into the active console's storage."""
        cid = _active_console[0]
        d = _consoles_data.get(cid)
        if d is None:
            return
        d["history"] = list(state.console_history)
        d["input"] = state.console_input

    def _load_console(cid: int) -> None:
        """Push storage[cid] into the state vars and mark active."""
        d = _consoles_data.get(cid)
        if d is None:
            return
        state.console_history = list(d["history"])
        state.console_input = d["input"]
        state.console_mode = d["mode"]
        state.console_prompt = d["prompt"]
        state.console_active_id = cid
        _active_console[0] = cid
        state.flush()

    # Mode + prompt initialised from the default console.
    state.console_mode = _consoles_data[1]["mode"]
    state.console_prompt = _consoles_data[1]["prompt"]

    def _push_history(prompt: str, cmd: str, out: str) -> None:
        d = _consoles_data[_active_console[0]]
        d["counter"] += 1
        history = list(state.console_history)
        history.append(
            {
                "id": d["counter"],
                "SAGE": f"{prompt} {cmd}" if cmd else prompt,
                "out": _truncate(out) if out else "",
            }
        )
        if len(history) > 200:
            history = history[-200:]
        state.console_history = history
        d["history"] = list(history)

    def _start_pty_reader(cid: int, pty_sess: _PTYSession) -> None:
        """Stream PTY output to xterm.js via state updates.

        Uses an async coroutine + run_in_executor so the blocking read happens
        in a thread pool while state updates run on the event loop (same
        pattern as other blocking I/O in this file).  Each read waits at most
        1 s, so the thread exits promptly on shutdown, and returns every byte
        already buffered so rapid bursts (echo + output) arrive as one chunk
        and are not dropped between 50 ms JS polls.
        """

        async def _pump() -> None:
            loop = asyncio.get_running_loop()
            seq = 0
            while pty_sess.is_alive():
                try:
                    data = await loop.run_in_executor(None, pty_sess.read, 1.0)
                except asyncio.CancelledError:
                    break
                if data is None:
                    continue  # select timeout — loop back and check is_alive
                if not data:
                    break  # fd closed / process exited
                seq += 1
                if _active_console[0] == cid:
                    state.pty_out_data = _base64.b64encode(data).decode(
                        "ascii"
                    )
                    state.pty_out_seq = seq
                    state.flush()

        asyncio.ensure_future(_pump())

    @ctrl.set("console_mode_sage")
    def on_console_mode_sage():
        d = _consoles_data[_active_console[0]]
        d["mode"] = "command"
        d["prompt"] = "cmd>"
        state.console_mode = "command"
        state.console_prompt = "cmd>"
        _push_history(
            "$",
            "sage",
            "ViSAGE command mode. "
            "Examples: 'show only clusters', 'go to halo 42', "
            "'snap 30', 'screenshot'. Type 'help' for the full "
            "list, 'exit' to return to the terminal.",
        )
        state.flush()

    @ctrl.set("console_mode_terminal")
    def on_console_mode_terminal():
        d = _consoles_data[_active_console[0]]
        d["mode"] = "terminal"
        d["prompt"] = "$"
        state.console_mode = "terminal"
        state.console_prompt = "$"
        state.flush()
        # PTY is created by pty_ensure_trigger fired from JS after xterm.js mounts.

    @ctrl.set("console_close_pty")
    def on_console_close_pty():
        """Kill the active PTY session and switch to SAGE command mode."""
        cid = _active_console[0]
        d = _consoles_data.get(cid)
        if d is None:
            return
        pty_sess = d.get("pty")
        if pty_sess:
            pty_sess.close()
        d["pty"] = None
        d["mode"] = "command"
        d["prompt"] = "cmd>"
        state.console_mode = "command"
        state.console_prompt = "cmd>"
        state.flush()

    @ctrl.set("console_submit")
    async def on_console_submit():
        cid = _active_console[0]
        d = _consoles_data[cid]
        cmd_raw = str(state.console_input or "")

        if d["mode"] == "terminal":
            # Terminal uses xterm.js directly; text input is hidden.
            return

        # Empty line is a no-op in command mode.
        if not cmd_raw.strip():
            return

        cmd = cmd_raw.rstrip()
        low = cmd.strip().lower()
        if low in ("exit", "quit", "terminal"):
            d["mode"] = "terminal"
            d["prompt"] = "$"
            state.console_mode = "terminal"
            state.console_prompt = "$"
            _push_history("cmd>", cmd, "(back to terminal)")
        else:
            try:
                out_text = execute_command(cmd, _cmd_ctx) or "(ok)"
            except Exception as e:
                out_text = f"Error: {e}"
            _push_history("cmd>", cmd, out_text)

        state.console_input = ""
        d["input"] = ""
        state.flush()
        _push()

    @ctrl.set("console_clear")
    def on_console_clear():
        state.console_history = []
        _consoles_data[_active_console[0]]["history"] = []
        state.flush()

    @ctrl.set("console_new")
    def on_console_new():
        _save_active()
        _console_id_counter[0] += 1
        new_id = _console_id_counter[0]
        _consoles_data[new_id] = _make_console_data()
        state.consoles_list = state.consoles_list + [
            {"id": new_id, "title": f"Console {new_id}"}
        ]
        _load_console(new_id)

    @ctrl.set("console_switch")
    def on_console_switch(cid):
        cid = int(cid)
        if cid == _active_console[0]:
            return
        _save_active()
        _load_console(cid)

    @ctrl.set("console_close")
    def on_console_close(cid):
        cid = int(cid)
        if len(_consoles_data) <= 1:
            return
        _save_active()
        closing = _consoles_data.pop(cid, None)
        if closing:
            try:
                pty_sess = closing.get("pty")
                if pty_sess:
                    pty_sess.close()
            except Exception:
                pass
        state.consoles_list = [
            c for c in state.consoles_list if c["id"] != cid
        ]
        if _active_console[0] == cid:
            new_active = state.consoles_list[0]["id"]
            _load_console(new_active)
        else:
            state.flush()

    @ctrl.set("console_toggle_popout")
    def on_console_toggle_popout():
        state.console_popout_show = not bool(state.console_popout_show)
        state.flush()

    # ------------------------------------------------------------------
    # Library — browse and replay stored screenshots / movies
    # ------------------------------------------------------------------

    import pathlib as _pathlib

    _cwd = _pathlib.Path.cwd()
    _LIBRARY_DIR = _cwd / "sage_library"
    _LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

    _MEDIA_EXTS = {
        ".png": ("image", "image/png"),
        ".jpg": ("image", "image/jpeg"),
        ".jpeg": ("image", "image/jpeg"),
        ".tif": ("image", "image/tiff"),
        ".tiff": ("image", "image/tiff"),
        ".gif": ("image", "image/gif"),
        ".mov": ("video", "video/mp4"),  # MOV with H.264 ≈ MP4
        ".mp4": ("video", "video/mp4"),
    }

    def _scan_library() -> list[dict]:
        out: list[dict] = []
        roots = [_LIBRARY_DIR, _cwd / "sage_outputs"]
        for root in roots:
            if not root.exists():
                continue
            for p in sorted(root.rglob("*")):
                if not p.is_file():
                    continue
                ext = p.suffix.lower()
                if ext not in _MEDIA_EXTS:
                    continue
                kind, _mime = _MEDIA_EXTS[ext]
                try:
                    size_kb = max(1, p.stat().st_size // 1024)
                except OSError:
                    continue
                try:
                    rel = p.relative_to(_cwd)
                except ValueError:
                    rel = p
                out.append(
                    {
                        "name": p.name,
                        "rel": str(rel),
                        "path": str(p),
                        "kind": kind,
                        "ext": ext.lstrip("."),
                        "size_kb": int(size_kb),
                        "folder": str(rel.parent),
                    }
                )
        # Group by source folder first, then by file type, then
        # alphabetically within each type. Flag the first entry of each
        # folder and each type so the UI can draw section headers / dividers.
        out.sort(key=lambda e: (e["folder"], e["ext"], e["name"].lower()))
        prev_folder = None
        prev_ext = None
        for e in out:
            e["first_in_folder"] = e["folder"] != prev_folder
            # A new folder always restarts the type grouping.
            e["first_in_group"] = e["first_in_folder"] or e["ext"] != prev_ext
            prev_folder = e["folder"]
            prev_ext = e["ext"]
        return out

    @ctrl.set("library_refresh")
    def on_library_refresh():
        state.library_files = _scan_library()
        state.flush()

    _lib_id = [0]
    _lib_items: list[dict] = (
        []
    )  # authoritative list; never read back from state proxy

    @ctrl.set("library_open")
    def on_library_open(path: str):
        import base64

        p = _pathlib.Path(path)
        if not p.is_file():
            return
        ext = p.suffix.lower()
        if ext not in _MEDIA_EXTS:
            return
        kind, mime = _MEDIA_EXTS[ext]
        try:
            data = p.read_bytes()
        except OSError:
            return
        b64 = base64.b64encode(data).decode("ascii")
        _lib_id[0] += 1
        idx = len(_lib_items)
        new_item = {
            "id": _lib_id[0],
            "name": p.name,
            "kind": kind,
            "data_url": f"data:{mime};base64,{b64}{'#' + str(_lib_id[0]) if mime == 'image/gif' else ''}",
            "top_px": 32 + (idx % 6) * 50,
            "right_px": 320 + (idx % 6) * 44,  # clear of the panel
        }
        _lib_items.append(new_item)
        state.library_items = list(_lib_items)
        state.flush()
        _push()

    @ctrl.set("library_close")
    def on_library_close():
        _lib_items.clear()
        state.library_items = []
        state.flush()

    @ctrl.set("library_close_item")
    def on_library_close_item(item_id: int):
        target = int(item_id)
        _lib_items[:] = [x for x in _lib_items if x["id"] != target]
        state.library_items = list(_lib_items)
        state.flush()

    @ctrl.set("library_delete")
    def on_library_delete(path: str):
        p = _pathlib.Path(path)
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass
        state.library_files = _scan_library()
        state.flush()

    tracking.setup(server, scene)

    plotting.setup(
        server,
        scene,
        _resolve_export_indices,
        on_library_open,
        lambda: state.update({"library_files": _scan_library()}),
        _LIBRARY_DIR / "plots",
    )

    return {
        "_scan_library": _scan_library,
        "on_library_open": on_library_open,
        "_LIBRARY_DIR": _LIBRARY_DIR,
        "_consoles_data": _consoles_data,
        "_python_shim_dir": _python_shim_dir,
        "_PTYSession": _PTYSession,
        "_start_pty_reader": _start_pty_reader,
        "on_console_submit": on_console_submit,
        "on_console_switch": on_console_switch,
        "on_console_close": on_console_close,
        "on_library_delete": on_library_delete,
    }
