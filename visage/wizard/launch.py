from __future__ import annotations

import os

from trame.app import get_server
from trame.ui.vuetify3 import SinglePageLayout
from trame.widgets import vuetify3 as v3
from trame_vtk.modules.vtk import has_capabilities

from visage.hpc.web import HpcPage
from visage.hpc.web import build as build_hpc_page
from visage.wizard.controller import WizardController
from visage.wizard.ui import build_wizard_ui
from visage.wizard.pso_gallery import build_pso_gallery


def create_launch_app(port: int):
    server = get_server(client_type="vue3")
    server.enable_module(has_capabilities)

    # AI assistants can drive Launch Mode too (visage --mcp; visage/ai/).
    from visage.ai import control as _ai

    _ai.setup(server, None)

    _sage_static_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "static"
    )
    # Tag visage.js with its modification time, as Explore does: without
    # it the browser keeps running a cached old copy after an update (no
    # automatic reload, no terminal on the run page).
    try:
        _v = int(os.path.getmtime(os.path.join(_sage_static_dir, "visage.js")))
    except OSError:
        _v = 0
    server.enable_module(
        {
            "serve": {"sage_static": _sage_static_dir},
            "scripts": [f"sage_static/visage.js?v={_v}"],
            "styles": [f"sage_static/sage_theme.css?v={_v}"],
        }
    )

    # xterm.js — required for the wizard terminal in Launch Mode.
    server.enable_module(
        {
            "styles": [
                "sage_static/xterm/xterm.css",
            ],
            "scripts": [
                "sage_static/xterm/xterm.js",
                "sage_static/xterm/addon-fit.js",
                # Canvas renderer: block characters (SAGE26's banner) fill
                # their cells, as in a normal terminal.
                "sage_static/xterm/xterm-addon-canvas.js",
            ],
        }
    )

    from visage.ui.theme import VUETIFY_CONFIG as _vuetify_config

    ctrl = WizardController(server, port, standalone=True)
    hpc_page = HpcPage(server)
    server.controller.on_server_ready.add(lambda **_: hpc_page.start())
    # JS polls for wiz_active changing from null/undefined → True to mount
    # the xterm.js wizard terminal.  launch.py has no Explore-mode wrapper
    # that would trigger this transition, so we set it explicitly here.
    server.state.wiz_active = True

    from visage import updates

    updates.register(server)

    with SinglePageLayout(
        server,
        full_height=True,
        vuetify_config=_vuetify_config,
    ) as layout:
        layout.title.style = "display:none;"
        layout.icon.style = "display:none;"

        with layout.toolbar as tb:
            tb.style = "display:none;"

        # The hidden toolbar and footer still reserve their space, which
        # pushed the wizard 64px down (a blue band at the top, its bottom
        # off-screen): give it the whole page, and exactly the window's
        # height, so its pages (and the terminal fitting itself to its
        # box) size to the window instead of growing with their content.
        layout.content.style = "padding:0;height:100vh;overflow:hidden;"
        with layout.content:
            build_wizard_ui(server, ctrl)
            build_pso_gallery(server)
            # On a cluster with Slurm: the HPC tasks come first.
            build_hpc_page(server, hpc_page)
            # The update button's messages.
            v3.VSnackbar(
                "{{ notice_text }}",
                v_model=("notice_show",),
                timeout=("notice_timeout",),
                color=("notice_color",),
                location="top",
                style="margin-top:56px;",
            )

        with layout.footer as footer:
            footer.style = "display:none;"

    return server
