"""The Plotting tab: SAGE26's diagnostic plots for whatever is selected."""

from __future__ import annotations

import asyncio
import datetime
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from trame.widgets import html
from trame.widgets import vuetify3 as v3

from visage import procs
from visage.io.sage_files import open_snapshot
from visage.plots import history, local, observed  # noqa: F401
from visage.utils import regions
from visage.plots.base import COLOUR_LABELS, PLOTS
from visage.plots.style import FORMATS

KINDS = (("local", "Local"), ("history", "History"), ("observed", "Observed"))
FILTER_KEYS = ("filter_", "extra_", "env_show_")
SCALES = [
    {"title": "As drawn", "value": ""},
    {"title": "Log", "value": "log"},
    {"title": "Linear", "value": "linear"},
]
HEADING = (
    "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
    "color:#06b6d4;display:block;padding:4px 0 6px;"
)


def _present(scene) -> set:
    """The fields of the open catalogue, with ``mag_rest_<band>`` for each
    of SAGE26's Mag_<band> (a box's in its SED files), as the plots'
    readers (visage.plots.catalogue) name them."""
    from visage.io.sage_files import open_sed_snapshot

    model = scene.active_model
    lc = getattr(model, "_lc", None)
    if lc is not None:
        fields = set(lc.present_fields)
    else:
        path, snap = scene._cfg.hdf5_path, scene.current_snap
        with open_snapshot(path, snap) as group:
            fields = set(group.keys()) if group else set()
        try:
            with open_sed_snapshot(path, snap) as sed:
                fields |= set(sed.keys()) if sed is not None else set()
        except OSError:
            pass
    return with_sfr({str(f).lower() for f in fields} | _rest_mags(fields))


def _rest_mags(fields) -> set:
    """ViSAGE's mag_rest_<band> for each of SAGE26's Mag_<band>."""
    from visage.sed.filters import mentari_band

    return {
        f"mag_rest_{mentari_band(str(f)[4:])}"
        for f in fields
        if str(f).startswith("Mag_")
    }


def with_sfr(fields: set) -> set:
    """`fields`, with "sfr" when the model writes a total star formation
    rate: one dataset (StarFormationRate), or disc and bulge rates."""
    if "starformationrate" in fields or {"sfrdisk", "sfrbulge"} <= fields:
        return fields | {"sfr"}
    return fields


def plot_groups(scene) -> list:
    """The plots a catalogue can make, as Local, History, Observed, each
    in sections; those missing a field are greyed out."""
    mode = "cone" if scene.is_lightcone else "box"
    fields = _present(scene)
    out = []
    for kind, title in KINDS:
        sections: dict = {}
        for key, spec in PLOTS.items():
            if spec["kind"] != kind or mode not in spec["modes"]:
                continue
            missing = not all(f.lower() in fields for f in spec["needs"])
            # Plots of a mode the run doesn't have aren't offered at all.
            if missing and (
                spec["section"] in ("Dust", "Disks") or key == "tully_fisher"
            ):
                continue
            sections.setdefault(spec["section"], []).append(
                {
                    "key": key,
                    "title": spec["title"],
                    "group": spec["group"],
                    "missing": missing,
                }
            )
        if sections:
            out.append(
                {
                    "title": title,
                    "sections": [
                        {"title": k, "items": v} for k, v in sections.items()
                    ],
                }
            )
    return out


def setup(server, scene, region_indices, open_image, refresh, out_dir) -> None:
    """The tab's state and handlers.  `region_indices(scope)`: galaxies of
    a region ("region", "group"), `open_image(path)` shows a plot,
    `refresh()` updates the Library."""
    state, ctrl = server.state, server.controller
    state.plot_groups = plot_groups(scene)
    state.plot_selected = []
    state.plot_region = "whole"
    state.plot_regions = [
        {
            "title": "Whole lightcone" if scene.is_lightcone else "Whole box",
            "value": "whole",
        },
        {"title": "Region from Regions tab", "value": "region"},
        {"title": "Group of selected galaxy", "value": "group"},
    ]
    state.plot_filters = True
    state.plot_scatter = False
    state.plot_dark = True
    state.plot_grid = False
    state.plot_colour = ""
    state.plot_colours = [{"title": "None", "value": ""}] + [
        {"title": k, "value": k}
        for k in COLOUR_LABELS
        if k != "redshift" or scene.is_lightcone
    ]
    state.plot_xscale = state.plot_yscale = ""
    state.plot_scales = SCALES
    state.plot_xmin = state.plot_xmax = None
    state.plot_ymin = state.plot_ymax = None
    state.plot_formats = ["png"]
    state.plot_busy = False
    state.plot_percent = 0
    state.plot_status = ""
    state.plot_is_cone = bool(scene.is_lightcone)
    state.plot_zmin, state.plot_zmax = 0.0, 0.2
    if scene.is_lightcone:
        # Up to the cone's own depth when it is shallower.
        try:
            from visage.plots import catalogue as cat
            from visage.plots.local import Z_FIELD

            z = cat.cone_reader(scene.active_model.path)(Z_FIELD)
            state.plot_zmax = round(min(0.2, float(np.max(z))), 3)
        except (OSError, KeyError, ValueError, AttributeError):
            pass
    run: dict = {"proc": None, "cancelled": False}

    def number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def chosen_rows(gal) -> np.ndarray:
        region = state.plot_region
        keep = np.ones(gal.count, bool)
        if region != "whole":
            keep[:] = False
            keep[region_indices(region)[0]] = True
        mask = scene.galaxy_layer._filter_mask
        if state.plot_filters and mask is not None:
            keep &= mask
        return np.asarray(gal.sage_indices)[keep]

    def region_spec(h: float) -> tuple:
        """The region for other snapshots, and its volume in Mpc^3."""
        if state.plot_region == "region":
            region = ctrl.region_now()
            size = None if scene.is_lightcone else scene.active_model.box_size
            vol = regions.volume(region, size)
            spec = dict(region, box_size=size)
            return spec, None if vol is None else vol / h**3
        return {}, None

    def request(rows_path: Path) -> dict:
        from visage.plots import catalogue as cat

        model = scene.active_model
        cfg = scene._cfg
        h = float(cfg.hubble_h)
        _, gal = model.loader.get(scene.current_snap)
        rows = chosen_rows(gal)
        np.savez(rows_path, rows=rows)
        req = dict(
            plots=list(state.plot_selected),
            formats=list(state.plot_formats) or ["png"],
            grid=bool(state.plot_grid),
            options=dict(
                scatter=bool(state.plot_scatter),
                dark=bool(state.plot_dark),
                colour_by=state.plot_colour or "",
                xscale=state.plot_xscale or "",
                yscale=state.plot_yscale or "",
                limits={
                    k: number(state[f"plot_{k}"])
                    for k in ("xmin", "xmax", "ymin", "ymax")
                },
            ),
            h=h,
            omega_m=float(cfg.omega),
            omega_l=float(cfg.omega_lambda),
            out_dir=str(out_dir),
            stamp=f"{datetime.datetime.now():%H%M%S}",
        )
        if scene.is_lightcone:
            req.update(
                mode="cone",
                path=str(model.path),
                has_volume=state.plot_region == "whole",
                zmin=float(state.plot_zmin),
                zmax=float(state.plot_zmax),
            )
            return req
        region, volume = region_spec(h)
        full = cat.box_volume(cfg.hdf5_path, cfg.box_size, h)
        if state.plot_region == "whole":
            volume = full
        filters = None
        if state.plot_filters:
            filters = {
                k: v
                for k, v in state.to_dict().items()
                if str(k).startswith(FILTER_KEYS)
            }
        table = scene.primary.snap_table
        req.update(
            mode="box",
            path=str(cfg.hdf5_path),
            snap=int(scene.current_snap),
            z=float(1.0 / table.scale_factors[scene.current_snap] - 1.0),
            scale_factors=[float(a) for a in table.scale_factors],
            snapshots=list(range(len(table.scale_factors))),
            volume=volume,
            local_volume=volume,
            region=region,
            filters=filters,
            fields=dict(model.fields_available),
            min_stellar_mass=float(model.loader._min_stellar_mass),
            min_particles=model.loader._min_particles,
            particle_mass=cfg.part_mass,
        )
        return req

    @ctrl.set("plot_make")
    async def make_plots():
        if state.plot_busy or not state.plot_selected:
            return
        work = Path(tempfile.mkdtemp(prefix="visage_plots_"))

        def remove_work():
            shutil.rmtree(work, ignore_errors=True)

        procs.add_cleanup(remove_work)
        try:
            req = request(work / "req.npz")
        except ValueError as exc:
            state.plot_status = str(exc)
            remove_work()
            return
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (work / "req.json").write_text(json.dumps(req))
        log = work / "log"
        with open(log, "w") as handle:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-W",
                    "ignore",
                    "-m",
                    "visage.plots",
                    str(work / "req.json"),
                ],
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        procs.track(proc)
        run.update(proc=proc, cancelled=False)
        state.plot_busy = True
        state.plot_percent = 0
        state.plot_status = "Starting…"
        state.flush()
        while proc.poll() is None:
            await asyncio.sleep(0.5)
            for line in reversed(log.read_text().splitlines()):
                if line.startswith("progress "):
                    _, share, what = line.split(" ", 2)
                    state.plot_percent = round(100 * float(share))
                    state.plot_status = what
                    break
            state.flush()
        procs.untrack(proc)
        lines = log.read_text().splitlines()
        remove_work()
        made = [ln[5:] for ln in lines if ln.startswith("made ")]
        bad = [ln for ln in lines if ln.startswith(("failed ", "skipped "))]
        for path in made[-6:]:
            open_image(path)
        refresh()
        state.plot_busy = False
        if run["cancelled"]:
            state.plot_status = "Cancelled."
        elif proc.returncode != 0:
            state.plot_status = (lines or ["Couldn't make the plots."])[-1]
        else:
            state.plot_status = "; ".join(bad)
        state.flush()

    @ctrl.set("plot_cancel")
    def cancel_plots():
        if run["proc"] is not None:
            run["cancelled"] = True
            procs.stop_group(run["proc"])


def _step(number: int, title: str) -> None:
    with html.Div(classes="sage-step"):
        html.Span(str(number))
        html.Div(title)


def tab(ctrl) -> None:
    """The tab's panel: choose plots, choose galaxies, set the look, make."""
    with v3.VSheet(
        color="transparent",
        v_show=("nav_active_tab === 'plotting'",),
        style="display:flex;flex-direction:column;flex:1;min-height:0;",
    ):
        with html.Div(style="flex:1;min-height:0;overflow-y:auto;"):
            _step(1, "Choose plots")
            with v3.VExpansionPanels(multiple=True, variant="accordion"):
                with v3.VExpansionPanel(
                    v_for=("kind in plot_groups",),
                    key=("kind.title",),
                    bg_color="transparent",
                ):
                    v3.VExpansionPanelTitle(
                        "{{ kind.title }}",
                        style="font-size:0.8rem;min-height:34px;padding:4px 8px;",
                    )
                    with v3.VExpansionPanelText(classes="sage-plot-list"):
                        with html.Div(
                            v_for=("sec in kind.sections",), key=("sec.title",)
                        ):
                            html.Div(
                                "{{ sec.title }}",
                                style=(
                                    "font-size:0.68rem;color:#9ca3af;"
                                    "padding:10px 0 2px;"
                                ),
                            )
                            v3.VCheckbox(
                                v_for=("item in sec.items",),
                                key=("item.key",),
                                v_model=("plot_selected",),
                                value=("item.key",),
                                label=("item.title",),
                                disabled=(
                                    "item.missing || (plot_region === 'group'"
                                    " && !item.group)",
                                ),
                                density="compact",
                                hide_details=True,
                                color="cyan",
                            )
            v3.VDivider(classes="sage-step-rule")
            _step(2, "Choose galaxies")
            v3.VSelect(
                v_model=("plot_region",),
                label="Galaxies",
                classes="sage-right sage-sel-cyan",
                color="cyan",
                items=("plot_regions",),
                density="compact",
                hide_details=True,
                variant="outlined",
                menu_props=("{contentClass: 'sage-menu'}",),
            )
            v3.VCheckbox(
                v_model=("plot_filters",),
                label="Use the Filters tab",
                density="compact",
                hide_details=True,
                color="cyan",
                style="margin-top:6px;",
            )
            with html.Div(
                v_show=("plot_is_cone",),
                style="display:flex;gap:8px;margin-top:10px;",
            ):
                for key, label in (("zmin", "Local z from"), ("zmax", "to")):
                    v3.VTextField(
                        v_model=(f"plot_{key}",),
                        label=label,
                        type="number",
                        step=0.05,
                        density="compact",
                        hide_details=True,
                        variant="outlined",
                    )
            v3.VDivider(classes="sage-step-rule")
            _step(3, "Options")
            v3.VCheckbox(
                v_model=("plot_scatter",),
                label="Show each galaxy as a point",
                density="compact",
                hide_details=True,
                color="cyan",
            )
            v3.VSelect(
                v_show=("plot_scatter",),
                v_model=("plot_colour",),
                classes="sage-sel-cyan",
                color="cyan",
                items=("plot_colours",),
                label="Colour by",
                density="compact",
                hide_details=True,
                variant="outlined",
                style="margin-top:8px;",
                menu_props=("{contentClass: 'sage-menu'}",),
            )
            with v3.VExpansionPanels(
                variant="accordion", style="margin-top:8px;"
            ):
                with v3.VExpansionPanel(bg_color="transparent"):
                    v3.VExpansionPanelTitle(
                        "Axes",
                        style="font-size:0.8rem;min-height:34px;padding:4px 8px;",
                    )
                    with v3.VExpansionPanelText():
                        for axis in "xy":
                            v3.VSelect(
                                v_model=(f"plot_{axis}scale",),
                                classes="sage-sel-cyan",
                                color="cyan",
                                items=("plot_scales",),
                                label=f"{axis} scale",
                                density="compact",
                                hide_details=True,
                                variant="outlined",
                                style="margin:8px 0;",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                            with html.Div(style="display:flex;gap:8px;"):
                                for end in ("min", "max"):
                                    v3.VTextField(
                                        v_model=(f"plot_{axis}{end}",),
                                        label=f"{axis} {end}",
                                        type="number",
                                        density="compact",
                                        hide_details=True,
                                        variant="outlined",
                                    )
            html.Div("File format", classes="sage-file-head")
            with html.Div(classes="sage-formats"):
                for kind in FORMATS:
                    v3.VCheckbox(
                        v_model=("plot_formats",),
                        value=kind,
                        label=kind.upper(),
                        density="compact",
                        hide_details=True,
                        color="cyan",
                    )
        with html.Div(style="flex:none;padding-top:12px;"):
            v3.VCheckbox(
                v_model=("plot_dark",),
                label="Dark mode",
                density="compact",
                hide_details=True,
                color="cyan",
            )
            # Also one figure of all the plots made, side by side.
            v3.VCheckbox(
                v_model=("plot_grid",),
                label="Grid of the plots",
                density="compact",
                hide_details=True,
                color="cyan",
            )
            v3.VBtn(
                "{{ plot_selected.length > 1 ? 'Make ' + plot_selected.length"
                " + ' plots' : 'Make plot' }}",
                v_show=("!plot_busy",),
                block=True,
                color="cyan",
                variant="flat",
                disabled=("!plot_selected.length",),
                click=ctrl.plot_make,
                style="text-transform:none;letter-spacing:0;",
                classes="sage-main",
            )
            with html.Div(v_show=("plot_busy",)):
                v3.VProgressLinear(
                    model_value=("plot_percent",), color="cyan", height=4
                )
                v3.VBtn(
                    "Cancel",
                    block=True,
                    variant="text",
                    color="#ef4444",
                    density="compact",
                    click=ctrl.plot_cancel,
                    classes="sage-danger",
                )
            html.Div(
                "{{ plot_status }}",
                v_show=("plot_status",),
                style="font-size:0.7rem;color:#9ca3af;padding-top:8px;",
            )
