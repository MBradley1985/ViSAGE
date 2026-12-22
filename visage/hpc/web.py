"""The HPC start page: visage-hpc.sh's tasks in the browser.

When ViSAGE's start page opens on a cluster with Slurm (an interactive
session with a display), this page comes first.  It runs the same code as
visage-hpc.sh (visage.hpc.terminal): the same questions, the same review
of the jobs and their resources, and nothing is submitted until Submit is
pressed.  Only the way questions are asked differs: on the page, with the
default filled in, or as buttons where there are choices.  "Normal start
page" leads on to ViSAGE as usual.

A task runs in a thread of its own; each question waits there for the
page's answer.  VISAGE_HPC_PAGE=1 shows the page without Slurm (to try it).
"""

from __future__ import annotations

import asyncio
import os
import queue
import re
import threading

from visage.hpc import terminal as term

_CANCEL = object()
_MAX_LINES = 600
# A prompt offering letters, e.g. "[s]ubmit  [v]iew a script  [b]ack".
# The terminal's menu, less updating the tools: that pulls and reinstalls
# the code this page is running, and its output goes to the server's
# terminal, not here (./visage-hpc.sh install does it).
_MENU = tuple(m for m in term.MENU if not m[0].startswith("Install"))
_LETTERS = re.compile(r"\[(\w)\]([^\[]*)")


def wanted() -> bool:
    """Whether to show the page: Slurm here, or asked for."""
    if os.environ.get("VISAGE_HPC_PAGE") == "1":
        return True
    from visage.hpc import cluster as cl

    return cl._run(["sinfo", "--version"]) != ""


class _WebUI(term.UI):
    """terminal.UI answered from the page."""

    def __init__(self, page: HpcPage) -> None:
        super().__init__(ask=lambda _p: "", say=page.say)
        self._page = page

    def ask(self, prompt: str, default: str = "") -> str:
        letters = _LETTERS.findall(prompt)
        if letters:  # a choice of actions: buttons, answered by letter
            options = [(k + rest).strip() for k, rest in letters]
            got = self._page.ask("", options, options[0] if default else "")
            return got[:1].lower()
        got = self._page.ask(prompt, None, str(default)).strip()
        return got or str(default)

    def yes(self, prompt: str, default: bool = True) -> bool:
        got = self._page.ask(prompt, ["Yes", "No"], "Yes" if default else "No")
        return got == "Yes"

    def choose(self, prompt: str, options: list[str], default: int = 1) -> int:
        got = self._page.ask(prompt, list(options), options[default - 1])
        return options.index(got) + 1 if got in options else default


class HpcPage:
    def __init__(self, server) -> None:
        self._server = server
        self._st = server.state
        self._loop = None
        self._answers: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._s = None
        self._c = None
        st = self._st
        st.hpc_show = False
        st.hpc_available = False
        st.hpc_title = ""
        st.hpc_status = []
        st.hpc_tasks = [label for label, _ in _MENU]
        st.hpc_lines = []
        st.hpc_q = None  # {"text", "options", "default"}
        st.hpc_answer = ""
        st.hpc_running = ""
        ctrl = server.controller
        ctrl.hpc_task = self.task
        ctrl.hpc_reply = self.reply
        ctrl.hpc_cancel = self.cancel
        ctrl.hpc_leave = self.leave
        ctrl.hpc_back = self.back

    # ── From the page ────────────────────────────────────────────────────

    def start(self) -> None:
        """Look for Slurm (off the event loop); show the page if found."""
        self._loop = asyncio.get_event_loop()
        self._loop.create_task(self._detect())

    async def _detect(self) -> None:
        if not await asyncio.to_thread(wanted):
            return
        from visage.hpc import cluster as cl

        self._c = await asyncio.to_thread(cl.detect)
        with self._st:
            self._st.hpc_available = True
            self._st.hpc_show = True
            self._st.hpc_title = (
                f"ViSAGE on HPC · {self._c.site.name} · {self._c.host}"
            )
        self._run("Setup", self._setup)

    def task(self, i) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        label, fn = _MENU[int(i)]
        s, c = self._s, self._c
        if s is None:
            return
        if label.startswith("Watch"):
            self._run(label, lambda ui: term.watch(ui, s, c))
        else:
            self._run(label, lambda ui: fn(ui, s, c))

    def reply(self, value=None) -> None:
        q = self._st.hpc_q
        if q is None:
            return
        got = self._st.hpc_answer if value is None else value
        shown = got if str(got).strip() else (q.get("default") or "")
        text = (q.get("text") or "").strip()
        self.say(f"{text}  › {shown}" if text else f"› {shown}", "answer")
        with self._st:
            self._st.hpc_q = None
            self._st.hpc_answer = ""
        self._answers.put(str(got))

    def cancel(self) -> None:
        if self._st.hpc_q is not None:
            with self._st:
                self._st.hpc_q = None
            self._answers.put(_CANCEL)

    def leave(self) -> None:
        """On to the normal start page (a running task keeps waiting)."""
        with self._st:
            self._st.hpc_show = False

    def back(self) -> None:
        with self._st:
            self._st.hpc_show = True

    # ── For the task's thread ────────────────────────────────────────────

    def say(self, text="", kind: str = "out") -> None:
        new = [
            {"t": line, "k": kind} for line in str(text).splitlines() or [""]
        ]
        self._on_loop(self._add_lines, new)

    def ask(self, text: str, options, default: str) -> str:
        """Show a question and wait for its answer (in the task's thread)."""
        self._on_loop(
            self._set,
            hpc_q={"text": text, "options": options, "default": default},
            hpc_answer="" if options else default,
        )
        got = self._answers.get()
        if got is _CANCEL:
            raise KeyboardInterrupt
        return got

    def _run(self, title: str, fn) -> None:
        ui = _WebUI(self)

        def body():
            self._on_loop(self._set, hpc_running=title)
            if title != "Setup":
                self.say("")
                self.say(title, "title")
            try:
                fn(ui)
            except KeyboardInterrupt:
                self.say("(cancelled)", "warn")
            except Exception as exc:  # say it and carry on, as the terminal
                self.say(f"Something went wrong: {exc}", "err")
            finally:
                self._on_loop(self._set, hpc_running="", hpc_q=None)

        while not self._answers.empty():
            self._answers.get_nowait()
        self._thread = threading.Thread(target=body, daemon=True)
        self._thread.start()

    def _setup(self, ui) -> None:
        from visage.hpc import tasks as tk

        self._s = term.first_setup(ui, tk.Settings.load(), self._c)
        status = term.status_lines(self._s, self._c)
        if self._c.slurm and not self._c.compute_node:
            status.append(
                "  (a login node: heavy work goes to jobs, which this sets up)"
            )
        self._on_loop(self._set, hpc_status=[x.strip() for x in status])
        self.say("Choose a task on the left.", "info")

    # ── State changes, on the event loop ─────────────────────────────────

    def _on_loop(self, fn, *args, **kw) -> None:
        if self._loop is None:
            fn(*args, **kw)
            return
        self._loop.call_soon_threadsafe(lambda: fn(*args, **kw))

    def _set(self, **values) -> None:
        with self._st:
            for k, v in values.items():
                setattr(self._st, k, v)

    def _add_lines(self, new) -> None:
        with self._st:
            self._st.hpc_lines = (list(self._st.hpc_lines) + new)[-_MAX_LINES:]


# ── The page ──────────────────────────────────────────────────────────────

_COLOURS = {
    "out": "#cbd5e1",
    "answer": "#22d3ee",
    "title": "#ffffff",
    "info": "#94a3b8",
    "warn": "#fcd34d",
    "err": "#f87171",
}


def build(server, page: HpcPage) -> None:
    from trame.widgets import html, vuetify3 as v3

    ctrl = server.controller
    colours = "{" + ",".join(f"{k}:'{v}'" for k, v in _COLOURS.items()) + "}"
    btn = (
        "height:38px;padding:0 16px;border-radius:12px;"
        "border:1px solid rgba(255,255,255,0.22);background:#0b1220;"
        "color:#e2e8f0;font-size:0.92rem;display:flex;align-items:center;"
        "gap:8px;"
    )
    # Back to this page from the normal start page.
    with html.Button(
        v_if=("hpc_available && !hpc_show",),
        type="button",
        classes="wiz-big wiz-sans",
        click=ctrl.hpc_back,
        style=btn + "position:fixed;bottom:18px;right:18px;z-index:20;",
    ):
        v3.VIcon("mdi-server-network", color="#22d3ee", size=18)
        html.Span("HPC tasks")
    with html.Div(
        v_if=("hpc_show",),
        classes="wiz-sans",
        style=(
            "position:fixed;inset:0;z-index:20;background:#000;color:#e2e8f0;"
            "display:flex;flex-direction:column;padding:24px 32px;gap:18px;"
        ),
    ):
        with html.Div(style="display:flex;align-items:center;gap:14px;"):
            v3.VIcon("mdi-server-network", color="#22d3ee", size=30)
            html.Span(
                "{{ hpc_title }}",
                style="font-size:1.6rem;font-weight:700;color:#fff;",
            )
            html.Div(style="flex:1;")
            with html.Button(
                type="button",
                classes="wiz-big",
                click=ctrl.hpc_leave,
                style=btn,
            ):
                html.Span("Normal start page")
                v3.VIcon("mdi-chevron-right", color="#e2e8f0", size=18)
        with html.Div(style="flex:1;min-height:0;display:flex;gap:22px;"):
            # Left: where things are, and the tasks.
            with html.Div(
                style=(
                    "width:min(430px,36%);flex-shrink:0;display:flex;"
                    "flex-direction:column;gap:10px;overflow-y:auto;"
                ),
            ):
                with html.Div(
                    style=(
                        "border:1px solid rgba(255,255,255,0.16);"
                        "border-radius:16px;padding:14px 16px;"
                        "font-variant-numeric:tabular-nums;font-size:0.78rem;"
                        "color:#94a3b8;white-space:pre-wrap;"
                    ),
                ):
                    html.Div("{{ l }}", v_for="(l, i) in hpc_status", key="i")
                    html.Div(
                        "Looking at the cluster...",
                        v_if=("!hpc_status.length",),
                    )
                with html.Button(
                    v_for="(t, i) in hpc_tasks",
                    key="i",
                    type="button",
                    classes="wiz-big",
                    disabled=("!!hpc_running || !hpc_status.length",),
                    click=(ctrl.hpc_task, "[i]"),
                    style=(
                        "min-height:52px;padding:10px 18px;border-radius:14px;"
                        "border:1px solid rgba(255,255,255,0.16);"
                        "background:#0b1220;color:#fff;font-size:1rem;"
                        "text-align:left;"
                    ),
                ):
                    html.Span("{{ t }}")
            # Right: the conversation, and the question waiting.
            with html.Div(
                style=(
                    "flex:1;min-width:0;display:flex;flex-direction:column;"
                    "border:1px solid rgba(255,255,255,0.16);"
                    "border-radius:16px;overflow:hidden;"
                ),
            ):
                # column-reverse keeps the newest line in view.
                with (
                    html.Div(
                        style=(
                            "flex:1;min-height:0;overflow-y:auto;padding:14px 18px;"
                            "display:flex;flex-direction:column-reverse;"
                        ),
                    ),
                    html.Div(
                        style=(
                            "font-family:monospace;font-size:0.82rem;"
                            "white-space:pre-wrap;line-height:1.45;"
                        ),
                    ),
                ):
                    html.Div(
                        "{{ l.t || ' ' }}",
                        v_for="(l, i) in hpc_lines",
                        key="i",
                        style=(
                            f"{{color: {colours}[l.k] || '#cbd5e1',"
                            "fontWeight: l.k === 'title' ? 700 : 400,"
                            "fontSize: l.k === 'title' ? '1rem' : 'inherit'}",
                        ),
                    )
                with html.Div(
                    v_if=("hpc_q",),
                    style=(
                        "border-top:1px solid rgba(255,255,255,0.16);"
                        "padding:14px 18px;display:flex;flex-direction:column;"
                        "gap:10px;background:#050a14;"
                    ),
                ):
                    html.Div(
                        "{{ hpc_q.text }}",
                        v_if=("hpc_q.text",),
                        style="font-size:1rem;color:#fff;",
                    )
                    with html.Div(
                        v_if=("hpc_q.options",),
                        style="display:flex;flex-wrap:wrap;gap:8px;",
                    ):
                        html.Button(
                            "{{ o }}",
                            v_for="(o, i) in hpc_q.options",
                            key="i",
                            type="button",
                            classes="wiz-big",
                            click=(ctrl.hpc_reply, "[o]"),
                            style=(
                                "{height:'38px',padding:'0 16px',"
                                "borderRadius:'12px',fontSize:'0.92rem',"
                                "border:'1px solid ' + (o === hpc_q.default "
                                "? '#22d3ee' : 'rgba(255,255,255,0.22)'),"
                                "background: o === hpc_q.default "
                                "? '#22d3ee' : '#0b1220',"
                                "color: o === hpc_q.default ? '#04121a' : '#fff'}",
                            ),
                        )
                    with html.Div(
                        v_if=("!hpc_q.options",),
                        style="display:flex;gap:8px;align-items:center;",
                    ):
                        html.Input(
                            v_model=("hpc_answer",),
                            type="text",
                            autofocus=True,
                            keyup_enter=(ctrl.hpc_reply, "[hpc_answer]"),
                            style=(
                                "flex:1;height:38px;padding:0 12px;"
                                "border-radius:10px;background:#0b1220;"
                                "border:1px solid rgba(255,255,255,0.3);"
                                "color:#fff;font-variant-numeric:tabular-nums;"
                                "font-size:0.9rem;outline:none;"
                            ),
                        )
                        with html.Button(
                            type="button",
                            classes="wiz-big",
                            click=(ctrl.hpc_reply, "[hpc_answer]"),
                            style=btn
                            + "background:#22d3ee;border-color:#22d3ee;color:#04121a;",
                        ):
                            html.Span("OK")
                    with html.Div(style="display:flex;"):
                        html.Button(
                            "Cancel this task",
                            type="button",
                            click=ctrl.hpc_cancel,
                            style=(
                                "background:none;border:none;color:#94a3b8;"
                                "font-size:0.82rem;cursor:pointer;padding:0;"
                            ),
                        )
