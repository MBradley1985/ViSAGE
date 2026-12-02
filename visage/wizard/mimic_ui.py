"""MIMIC's pages in Launch Mode: the model builder (setup) and the board
of boxes on the run page. The logic is in visage.wizard.mimic."""

from __future__ import annotations

from trame.widgets import html
from trame.widgets import vuetify3 as v3

ACCENT = "#2dbeba"
_COL = (
    "background:#070b14;border:1px solid #1e293b;border-radius:14px;"
    "padding:12px;min-height:0;overflow-y:auto;"
)
_LAB = (
    "font-size:0.7rem;letter-spacing:0.1em;text-transform:uppercase;"
    "color:#94a3b8;"
)
_CHIP = (
    "{padding:'7px 12px',borderRadius:'10px',fontSize:'0.85rem',"
    "border: it.on ? '1px solid " + ACCENT + "' : '1px solid #2a3546',"
    "background: it.on ? '" + ACCENT + "22' : '#0b1120',"
    "color: it.dim ? '#475569' : '#e2e8f0',"
    "cursor: it.dim ? 'default' : 'pointer'}"
)
_SMALL_BTN = (
    "height:30px;padding:0 10px;border-radius:8px;border:1px solid #2a3546;"
    "background:#0b1120;color:#e2e8f0;font-size:0.8rem;display:flex;"
    "align-items:center;gap:4px;"
)


class _Drag(html.Div):
    """A div that can be dragged and dropped on (HTML drag events)."""

    def __init__(self, children=None, **kwargs):
        super().__init__(children, **kwargs)
        self._attr_names += ["draggable"]
        self._event_names += [
            "dragstart",
            "dragend",
            ("dragover", "dragover.prevent"),
            "drop",
        ]


class _Input(html.Input):
    """A text box whose label reaches the page (aria-label), so screen
    readers can name it."""

    def __init__(self, children=None, **kwargs):
        super().__init__(children, **kwargs)
        self._attr_names += [("aria_label", "aria-label")]


class _Stop(html.Span):
    """A span whose click doesn't reach the row it sits in."""

    def __init__(self, children=None, **kwargs):
        super().__init__(children, **kwargs)
        self._event_names += [("click_stop", "click.stop")]


def _switch(on: str):
    """The on/off pill of a module row."""
    with html.Span(
        style=(
            "{width:'30px',height:'16px',borderRadius:'9px',flex:'none',"
            "position:'relative',background: " + on + " ? '" + ACCENT + "'"
            " : '#334155'}",
        ),
    ):
        html.Span(
            style=(
                "{position:'absolute',top:'2px',width:'12px',height:'12px',"
                "borderRadius:'50%',left: " + on + " ? '16px' : '2px',"
                "background: " + on + " ? '#001' : '#94a3b8'}",
            ),
        )


def _choices(choose, items: str, value: str):
    with html.Div(style="display:flex;gap:8px;flex-wrap:wrap;"):
        with html.Button(
            v_for=f"(it, i) in {items}",
            key="i",
            type="button",
            classes="wiz-big",
            click=(choose, f"[it.dim ? '' : {value}]"),
            title=("it.tip || it.sub",),
            style=(_CHIP,),
        ):
            html.Span("{{ it.label }}")
            html.Span(
                " · {{ it.sub }}",
                v_if=("it.sub",),
                style="color:#94a3b8;font-size:0.78rem;",
            )


def _library(choose):
    with html.Div(style=_COL + "display:flex;flex-direction:column;gap:6px;"):
        html.Span(
            "Module library · {{ wiz_mb.pkg_title }} "
            "({{ (wiz_mb.lib || []).length }})",
            style=_LAB,
        )
        _Input(
            v_model=("mb_lib_q",),
            placeholder="Search modules",
            aria_label="Search modules",
            style=(
                "flex:none;height:34px;border-radius:9px;"
                "border:1px solid #2a3546;background:#000;color:#e2e8f0;"
                "padding:0 10px;font-size:0.85rem;"
            ),
        )
        with html.Div(
            v_for="(it, i) in wiz_mb.lib",
            key="i",
            v_show=(
                "!mb_lib_q || it.label.toLowerCase()"
                ".includes(mb_lib_q.toLowerCase())",
            ),
            click=(choose, "['mb:lib:' + it.name]"),
            style=(
                "{display:'flex',alignItems:'center',gap:'8px',flex:'none',"
                "padding:'6px 9px',borderRadius:'9px',cursor:'pointer',"
                "fontSize:'0.83rem',background:'#0b1120',"
                "border: it.sel ? '1px solid " + ACCENT + "' "
                ": '1px solid #2a3546'}",
            ),
        ):
            html.Span("{{ it.label }}", style="flex:1;")
            html.Span(
                "{{ it.used ? 'in use' : '+ add' }}",
                style=(
                    "{fontSize:'0.7rem',borderRadius:'999px',"
                    "padding:'1px 7px',border:'1px solid #2a3546',"
                    "color: it.used ? '#475569' : '" + ACCENT + "'}",
                ),
            )


def _pipeline(choose):
    with html.Div(style=_COL + "display:flex;flex-direction:column;gap:8px;"):
        html.Span(
            "Pipeline · drag to reorder or move between stages · runs top "
            "to bottom",
            style=_LAB,
        )
        html.Div(
            "This package has no physics modules: it tracks dark-matter "
            "haloes only.",
            v_if=("!(wiz_mb.stages || []).length",),
            style="color:#94a3b8;font-size:0.9rem;padding:12px;",
        )
        with html.Div(
            style=(
                "display:grid;grid-template-columns:repeat(2,minmax(0,1fr));"
                "gap:10px;align-items:start;"
            ),
        ):
            with html.Div(
                v_for="(st, si) in wiz_mb.stages",
                key="st.key",
                style=(
                    "border:1px dashed #2a3546;border-radius:12px;padding:9px;"
                ),
            ):
                with html.Div(
                    style=(
                        "display:flex;justify-content:space-between;"
                        "margin-bottom:6px;"
                    ),
                ):
                    html.Span(
                        "{{ st.title }}",
                        style=(
                            f"color:{ACCENT};font-size:0.72rem;font-weight:700;"
                            "letter-spacing:0.08em;text-transform:uppercase;"
                        ),
                    )
                    html.Span(
                        "{{ st.sub }}",
                        style="color:#94a3b8;font-size:0.72rem;",
                    )
                with _Drag(
                    v_for="(it, ii) in st.items",
                    key="it.line",
                    draggable="true",
                    dragstart="mb_drag = it.line",
                    dragend="mb_drag = -1",
                    dragover="",
                    drop=(
                        choose,
                        "['mb:drop:' + mb_drag + ':' + st.key + ':' + ii]",
                    ),
                    click=(choose, "['mb:sel:' + it.line]"),
                    style=(
                        "{display:'flex',alignItems:'center',gap:'8px',"
                        "padding:'6px 8px',marginBottom:'5px',"
                        "borderRadius:'9px',cursor:'grab',fontSize:'0.83rem',"
                        "background:'#0b1120',opacity: it.on ? 1 : 0.5,"
                        "border: it.sel ? '1px solid " + ACCENT + "' "
                        ": '1px solid #2a3546',"
                        "boxShadow: it.sel ? 'inset 0 0 0 1px " + ACCENT + "'"
                        " : 'none'}",
                    ),
                ):
                    v3.VIcon("mdi-drag-vertical", color="#475569", size=16)
                    with _Stop(
                        click_stop=(choose, "['mb:tog:' + it.line]"),
                        title="Switch on or off",
                        style="display:flex;",
                    ):
                        _switch("it.on")
                    html.Span(
                        "{{ it.label }}",
                        style=(
                            "{flex:1,textDecoration: it.on ? 'none' "
                            ": 'line-through'}",
                        ),
                    )
                    html.Span(
                        "{{ it.mode }}",
                        style=(
                            "font-size:0.68rem;color:#94a3b8;border-radius:999px;"
                            "border:1px solid #2a3546;padding:1px 7px;"
                        ),
                    )
                _Drag(
                    "Drop here",
                    v_show=("mb_drag >= 0",),
                    dragover="",
                    drop=(
                        choose,
                        "['mb:drop:' + mb_drag + ':' + st.key + ':' "
                        "+ st.items.length]",
                    ),
                    style=(
                        "border:1px dashed #2dbeba88;border-radius:9px;"
                        "padding:6px;text-align:center;color:#94a3b8;"
                        "font-size:0.75rem;"
                    ),
                )


def _inspector(choose):
    with html.Div(style=_COL + "display:flex;flex-direction:column;gap:8px;"):
        html.Span("Selected module", style=_LAB)
        html.Div(
            "Click a module to see what it does and edit its parameters.",
            v_if=("!wiz_mb.sel",),
            style="color:#94a3b8;font-size:0.9rem;",
        )
        with html.Div(
            v_if=("wiz_mb.sel",),
            style="display:flex;flex-direction:column;gap:8px;",
        ):
            html.Div(
                "{{ wiz_mb.sel.label }}",
                style="font-size:1.2rem;font-weight:700;",
            )
            html.Div(
                "{{ wiz_mb.sel.code }}",
                style=(
                    "font-family:Menlo,monospace;font-size:0.75rem;"
                    "color:#a5f3f0;word-break:break-all;"
                ),
            )
            html.Div(
                "{{ wiz_mb.sel.desc }}",
                style="color:#cbd5e1;font-size:0.83rem;line-height:1.45;",
            )
            with html.Div(
                v_if=("wiz_mb.sel.line >= 0",),
                style="display:flex;gap:6px;flex-wrap:wrap;",
            ):
                for label, icon, act in (
                    ("Up", "mdi-arrow-up", "up"),
                    ("Down", "mdi-arrow-down", "down"),
                    ("On / off", "mdi-toggle-switch", "tog"),
                    ("Remove", "mdi-close", "del"),
                ):
                    with html.Button(
                        type="button",
                        classes="wiz-big",
                        click=(choose, f"['mb:{act}:' + wiz_mb.sel.line]"),
                        style=_SMALL_BTN,
                    ):
                        v3.VIcon(icon, size=15, color="#94a3b8")
                        html.Span(label)
            with html.Button(
                v_if=("wiz_mb.sel.line < 0 && wiz_mb.sel.add_to",),
                type="button",
                classes="wiz-big",
                click=(choose, "['mb:add:' + wiz_mb.sel.name]"),
                style=_SMALL_BTN + f"border-color:{ACCENT};",
            ):
                v3.VIcon("mdi-plus", size=15, color=ACCENT)
                html.Span("Add to {{ wiz_mb.sel.add_to }}")
            html.Span(
                "Its parameters",
                v_if=("wiz_mb.sel.params.length",),
                style=_LAB + "margin-top:4px;",
            )
            with html.Div(
                v_for="(p, pi) in wiz_mb.sel.params",
                key="p.key",
                style=(
                    "display:flex;flex-direction:column;gap:2px;"
                    "border-bottom:1px solid #1e293b;padding:5px 0;"
                ),
            ):
                with html.Div(
                    style=(
                        "display:flex;justify-content:space-between;"
                        "align-items:center;gap:8px;"
                    ),
                ):
                    html.Span("{{ p.key }}", style="font-size:0.85rem;")
                    _Input(
                        value=("p.value",),
                        aria_label=("p.key",),
                        change=(
                            choose,
                            "['mb:param:' + p.key + '=' + $event.target.value]",
                        ),
                        style=(
                            "width:96px;text-align:right;border-radius:7px;"
                            "border:1px solid #2a3546;background:#000;"
                            "color:#e2e8f0;padding:4px 8px;"
                            "font-family:Menlo,monospace;font-size:0.8rem;"
                        ),
                    )
                html.Span(
                    "{{ p.hint }}",
                    v_if=("p.hint",),
                    style="color:#64748b;font-size:0.72rem;",
                )
            html.Span(
                "Properties it uses ({{ wiz_mb.sel.props.length }})",
                v_if=("wiz_mb.sel.props.length",),
                style=_LAB + "margin-top:4px;",
            )
            with html.Div(style="display:flex;flex-wrap:wrap;gap:4px;"):
                html.Span(
                    "{{ pr }}",
                    v_for="(pr, ri) in wiz_mb.sel.props",
                    key="ri",
                    style=(
                        "font-size:0.7rem;border:1px solid #2a3546;"
                        "border-radius:999px;padding:1px 7px;color:#94a3b8;"
                    ),
                )
            html.Div(
                "Shares parameters with: {{ wiz_mb.sel.shared.join(', ') }}",
                v_if=("wiz_mb.sel.shared.length",),
                style="color:#94a3b8;font-size:0.78rem;",
            )
            with html.Button(
                v_if=("wiz_mb.sel.readme",),
                type="button",
                classes="wiz-big",
                click="mb_readme = !mb_readme",
                style=_SMALL_BTN + "align-self:flex-start;",
            ):
                v3.VIcon("mdi-book-open-variant", size=15, color="#94a3b8")
                html.Span("{{ mb_readme ? 'Hide' : 'Physics notes' }}")
            html.Pre(
                "{{ wiz_mb.sel.readme }}",
                v_if=("mb_readme && wiz_mb.sel.readme",),
                style=(
                    "white-space:pre-wrap;font-size:0.75rem;color:#cbd5e1;"
                    "background:#000;border:1px solid #1e293b;"
                    "border-radius:9px;padding:9px;max-height:260px;"
                    "overflow-y:auto;margin:0;"
                ),
            )


def _tabs(choose):
    with html.Div(
        style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;"
    ):
        with html.Button(
            v_for="(it, i) in wiz_mb.tabs",
            key="i",
            type="button",
            classes="wiz-big",
            click=(choose, "['mb:tab:' + i]"),
            style=(_CHIP,),
        ):
            html.Span("{{ it.label }}")
            html.Span(
                " · {{ it.n }} change{{ it.n === 1 ? '' : 's' }}",
                v_if=("i > 0",),
                style="color:#94a3b8;font-size:0.78rem;",
            )
        with html.Button(
            type="button",
            classes="wiz-big",
            click=(choose, "['mb:tabadd']"),
            title="A copy of this model to change and compare",
            style=_SMALL_BTN + "height:36px;border-style:dashed;",
        ):
            v3.VIcon("mdi-plus", size=16, color=ACCENT)
            html.Span("Variant")
        html.Span(style="flex:1;")
        html.Span("This tab", style=_LAB)
        _Input(
            value=("wiz_mb.tab_name",),
            aria_label="Name of this tab",
            change=(choose, "['mb:tabname=' + $event.target.value]"),
            style=(
                "width:180px;height:34px;border-radius:9px;"
                "border:1px solid #2a3546;background:#000;color:#e2e8f0;"
                "padding:0 10px;font-size:0.85rem;"
            ),
        )
        with html.Button(
            type="button",
            classes="wiz-big",
            click=(choose, "['mb:reset']"),
            title="Back to the package as it ships",
            style=_SMALL_BTN + "height:34px;",
        ):
            v3.VIcon("mdi-restore", size=15, color="#94a3b8")
            html.Span("Reset")
        with html.Button(
            v_if=("wiz_mb.cur > 0",),
            type="button",
            classes="wiz-big",
            click=(choose, "['mb:tabdel']"),
            style=_SMALL_BTN + "height:34px;border-color:#7f1d1d;",
        ):
            v3.VIcon("mdi-delete-outline", size=15, color="#fca5a5")
            html.Span("Delete tab")


def mimic_build_view(server) -> None:
    """Option A: build a model from the package's modules, in tabs (the
    base and its variants), then run them all."""
    choose = server.controller.wiz_choose
    with html.Div(
        v_if=("wiz_view === 'mimic'",),
        classes="wiz-sans",
        style=(
            "width:100%;max-width:1560px;margin:0 auto;min-height:0;"
            "display:flex;flex-direction:column;gap:10px;color:#e2e8f0;"
        ),
    ):
        with html.Div(
            style=(
                "display:grid;grid-template-columns:1fr auto 1fr;"
                "align-items:center;gap:16px;"
            ),
        ):
            with html.Button(
                type="button",
                classes="wiz-big",
                click=(choose, "['mode:mimic']"),
                style=(
                    "height:40px;padding:0 16px 0 10px;border-radius:999px;"
                    "border:1px solid rgba(255,255,255,0.45);"
                    "background:rgba(255,255,255,0.04);color:#fff;"
                    "display:flex;align-items:center;gap:6px;"
                    "justify-self:start;"
                ),
            ):
                v3.VIcon("mdi-chevron-left", color="#fff", size=20)
                html.Span("MIMIC")
            html.H1(
                "Build a model",
                style="margin:0;font-size:1.6rem;font-weight:700;",
            )
            html.Span(
                "{{ wiz_mb.note }}",
                style="color:#fcd34d;font-size:0.85rem;justify-self:end;",
            )
        with html.Div(
            style=(
                "display:flex;gap:18px;align-items:center;flex-wrap:wrap;"
                "justify-content:center;"
            ),
        ):
            html.Span("Start from", style=_LAB)
            _choices(choose, "wiz_mb.pkgs", "'mb:pkg:' + it.value")
        with html.Div(
            style=(
                "display:flex;gap:18px;align-items:center;flex-wrap:wrap;"
                "justify-content:center;"
            ),
        ):
            html.Span("Simulation", style=_LAB)
            _choices(choose, "wiz_mb.sims", "'mb:sim:' + it.value")
            html.Span("Walk the trees", style=_LAB)
            _choices(choose, "wiz_mb.orders", "'mb:order:' + it.value")
        _tabs(choose)
        with html.Div(
            style=(
                "flex:1;min-height:0;display:grid;gap:12px;"
                "grid-template-columns:250px minmax(0,1fr) 330px;"
            ),
        ):
            _library(choose)
            _pipeline(choose)
            _inspector(choose)
        with html.Div(
            style=(
                "display:flex;gap:12px;align-items:center;flex-wrap:wrap;"
                "justify-content:center;"
            ),
        ):
            html.Span(
                "{{ wiz_mb.check }}",
                style=(
                    "{fontSize:'0.82rem',maxWidth:'360px',"
                    "color: wiz_mb.check_ok ? '#86efac' : '#fca5a5'}",
                ),
            )
            html.Span("Name", style=_LAB)
            _Input(
                aria_label="Name of this run",
                v_model=("wiz_setup_name",),
                style=(
                    "width:240px;height:44px;border-radius:12px;"
                    "border:1px solid #334155;background:#020617;"
                    "color:#e2e8f0;padding:0 14px;font-size:1rem;"
                ),
            )
            _choices(choose, "wiz_mb.nps", "'mb:np:' + it.value")
            with html.Button(
                type="button",
                classes="wiz-big",
                click=(choose, "['mb:all']"),
                style=(
                    "height:44px;padding:0 16px;border-radius:12px;"
                    "border:1px solid #334155;background:#0b1120;"
                    "color:#e2e8f0;display:flex;align-items:center;gap:6px;"
                ),
            ):
                v3.VIcon("mdi-tune-variant", color="#94a3b8", size=20)
                html.Span("All settings")
            with html.Button(
                type="button",
                classes="wiz-big",
                disabled=("!wiz_mb.can_run",),
                click=(choose, "['mb:run']"),
                style=(
                    "{height:'54px',padding:'0 30px',borderRadius:'16px',"
                    "border:'none',color:'#0b1020',fontSize:'1.2rem',"
                    "fontWeight:700,display:'flex',alignItems:'center',"
                    "gap:'10px',opacity: wiz_mb.can_run ? 1 : 0.45,"
                    "background:'linear-gradient(90deg, " + ACCENT + ", "
                    "#1e3754)'}",
                ),
            ):
                v3.VIcon("mdi-play", color="#0b1020", size=26)
                html.Span("{{ wiz_mb.run_label }}")
        html.Div(
            "{{ wiz_mb.taken }} already exist{{ wiz_mb.taken_n === 1 ? "
            "'s' : '' }}: running replaces "
            "{{ wiz_mb.taken_n === 1 ? 'its' : 'their' }} output. Give the "
            "run a new name to keep them.",
            v_if=("wiz_mb.taken",),
            style="text-align:center;color:#fcd34d;font-size:0.82rem;",
        )


def mimic_board(server) -> None:
    """Option R2, inside the run page: one row per box, and the boxes'
    stellar mass functions as each finishes."""
    with html.Div(
        v_if=("wiz_run.board && wiz_run.board.length",),
        style=(
            "display:grid;grid-template-columns:minmax(0,1fr) 440px;gap:12px;"
        ),
    ):
        with html.Div(
            style=(
                "border-radius:14px;border:1px solid #1e293b;"
                "background:#0b1120;padding:10px;overflow-x:auto;"
            ),
        ):
            with html.Table(
                style=(
                    "width:100%;border-collapse:collapse;font-size:0.85rem;"
                    "color:#e2e8f0;"
                ),
            ):
                with html.Tr():
                    for head in (
                        "Box",
                        "Changes",
                        "Status",
                        "Galaxies (M* > 10^9)",
                        "Stellar mass density",
                        "Quenched",
                    ):
                        html.Th(
                            head,
                            style=(
                                "text-align:left;color:#94a3b8;font-weight:500;"
                                "font-size:0.75rem;padding:6px 8px;"
                                "border-bottom:1px solid #1e293b;"
                            ),
                        )
                with html.Tr(v_for="(r, ri) in wiz_run.board", key="ri"):
                    cell = "padding:7px 8px;border-bottom:1px solid #1e293b;"
                    with html.Td(style=cell):
                        html.Span(
                            "● ",
                            style=("{color: r.colour}",),
                        )
                        html.B("{{ r.label }}")
                        html.Div(
                            "{{ r.name }}",
                            style="color:#64748b;font-size:0.72rem;",
                        )
                    html.Td(
                        "{{ r.changes }}",
                        style=cell + "color:#94a3b8;font-size:0.78rem;",
                    )
                    with html.Td(
                        style=(
                            "{padding:'7px 8px',maxWidth:'320px',"
                            "borderBottom:'1px solid #1e293b',"
                            "color: r.state === 'done' ? '#86efac' : "
                            "(r.state === 'running' ? '#fcd34d' : "
                            "(r.state === 'failed' ? '#fca5a5' : '#64748b'))}",
                        ),
                    ):
                        html.Div("{{ r.status }}")
                        # MIMIC's own reason, when it refused the model.
                        html.Div(
                            "{{ r.why }}",
                            v_if=("r.why",),
                            style="font-size:0.72rem;line-height:1.35;",
                        )
                    html.Td("{{ r.ngal }}", style=cell)
                    html.Td("{{ r.rho }}", style=cell)
                    html.Td("{{ r.fq }}", style=cell)
        with html.Div(
            style=(
                "border-radius:14px;border:1px solid #1e293b;"
                "background:#0b1120;padding:8px;display:flex;"
                "align-items:center;justify-content:center;min-height:200px;"
            ),
        ):
            html.Img(
                v_if=("wiz_run.smf_img",),
                src=("wiz_run.smf_img",),
                style="width:100%;display:block;",
            )
            html.Span(
                "Stellar mass functions appear here as each box finishes.",
                v_if=("!wiz_run.smf_img",),
                style="color:#94a3b8;font-size:0.85rem;",
            )
