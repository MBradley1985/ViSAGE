from __future__ import annotations

import asyncio
import base64 as _base64
import os as _os
import pathlib
import pathlib as _pathlib
import sys as _sys
import time

from trame.widgets import html
from trame.widgets import vuetify3 as v3

from visage import procs as _procs
from visage.utils import dials, labels
from visage.scene.scene import Scene
from visage.ui import console, hd_panel, plotting, recording
from visage.ui import regions as _regions
from visage.ui import tracking
from visage.utils import recording as _rec
from visage.utils.image_files import SCREENSHOT_FORMATS
from visage.utils.filters import galaxy_mask, host_halo_rows

# Slider slots reserved for auto-discovered properties.  Trame needs one
# state var per slider, so the pools are fixed and the UI shows as many of
# them as the model actually has (same trick as the wizard's par-file form).
# Discovered fields are split by what they describe, so a halo property
# lands among the halo sliders and a galaxy property among the galaxy ones.
# Haloes are a faint scaffold behind the galaxies — fixed, no longer a
# slider.  Console commands and saved box profiles can still change it.
_HALO_OPACITY = 0.05

# Stills are rendered at this multiple of the window size and downsampled,
# so saved figures get properly supersampled splat edges.  The interactive
# view is untouched.
_SCREENSHOT_SUPERSAMPLE = 2

_MAX_EXTRA_HALO = 10
_MAX_EXTRA_GAL = 24

# Name fragments that mark a per-galaxy dataset as describing the host halo
# rather than the galaxy — the same distinction Vmax / Len / Concentration /
# Spin already get in the Halo section.
_HALO_NAME_HINTS = (
    "halo",
    "vir",
    "vmax",
    "vpeak",
    "spin",
    "concentration",
    "subhalo",
    "fof",
    "particle",
)

_FIELD = "padding:8px 0 4px;"
_TICK = "padding:0;height:30px;"  # a checkbox in a tight stack
_BTN = "padding:8px 0 4px;"

# Full ordered lists; each entry may carry an optional "requires" key naming
# the model_fields flag that must be True for the mode to appear.
_HALO_MODES = [
    {"title": labels.name("mvir"), "value": "mvir"},
    {"title": labels.name("rvir"), "value": "rvir"},
    {"title": labels.name("vvir"), "value": "vvir"},
    {"title": labels.name("vmax"), "value": "vmax", "requires": "vmax"},
]


_GALAXY_MODES = [
    # Special / computed — always available
    {"title": "Structure", "value": "structure"},
    {
        "title": labels.name("stellar_mass"),
        "value": "stellar_mass",
        "requires": "stellar_mass",
    },
    {"title": labels.name("sfr"), "value": "sfr", "requires": "sfr"},
    {"title": labels.name("ssfr"), "value": "ssfr", "requires": "sfr"},
    {"title": labels.name("bt"), "value": "bt", "requires": "bulge_mass"},
    {"title": labels.name("age"), "value": "age", "requires": "mean_age"},
    {"title": labels.name("type"), "value": "type"},
    # Alphabetical — optional SAGE26 properties
    {
        "title": labels.name("bh_mass"),
        "value": "bh_mass",
        "requires": "bh_mass",
    },
    {
        "title": labels.name("bulge_mass"),
        "value": "bulge_mass",
        "requires": "bulge_mass",
    },
    {
        "title": labels.name("bulge_radius"),
        "value": "bulge_radius",
        "requires": "bulge_radius",
    },
    {
        "title": labels.name("cgm_gas"),
        "value": "cgm_gas",
        "requires": "cgm_gas",
    },
    {
        "title": labels.name("cold_gas"),
        "value": "cold_gas",
        "requires": "cold_gas",
    },
    {
        "title": labels.name("cooling"),
        "value": "cooling",
        "requires": "cooling",
    },
    {
        "title": labels.name("disk_radius"),
        "value": "disk_radius",
        "requires": "disk_radius",
    },
    {
        "title": labels.name("ejected_mass"),
        "value": "ejected_mass",
        "requires": "ejected_mass",
    },
    {"title": labels.name("h1_gas"), "value": "h1_gas", "requires": "h1_gas"},
    {"title": labels.name("h2_gas"), "value": "h2_gas", "requires": "h2_mass"},
    {
        "title": labels.name("heating"),
        "value": "heating",
        "requires": "heating",
    },
    {
        "title": labels.name("hot_gas"),
        "value": "hot_gas",
        "requires": "hot_gas",
    },
    {
        "title": labels.name("ics_mass"),
        "value": "ics_mass",
        "requires": "ics_mass",
    },
    {
        "title": labels.name("instability_bulge_mass"),
        "value": "instability_bulge_mass",
        "requires": "instability_bulge_mass",
    },
    {
        "title": labels.name("instability_bulge_radius"),
        "value": "instability_bulge_radius",
        "requires": "instability_bulge_radius",
    },
    {
        "title": labels.name("mass_loading"),
        "value": "mass_loading",
        "requires": "mass_loading",
    },
    {
        "title": labels.name("merger_bulge_mass"),
        "value": "merger_bulge_mass",
        "requires": "merger_bulge_mass",
    },
    {
        "title": labels.name("merger_bulge_radius"),
        "value": "merger_bulge_radius",
        "requires": "merger_bulge_radius",
    },
    {
        "title": labels.name("metals_bulge_mass"),
        "value": "metals_bulge_mass",
        "requires": "metals_bulge_mass",
    },
    {
        "title": labels.name("metals_cgm_gas"),
        "value": "metals_cgm_gas",
        "requires": "metals_cgm_gas",
    },
    {
        "title": labels.name("metals_cold_gas"),
        "value": "metals_cold_gas",
        "requires": "metals_cold_gas",
    },
    {
        "title": labels.name("metals_ejected_mass"),
        "value": "metals_ejected_mass",
        "requires": "metals_ejected_mass",
    },
    {
        "title": labels.name("metals_hot_gas"),
        "value": "metals_hot_gas",
        "requires": "metals_hot_gas",
    },
    {
        "title": labels.name("metals_ics"),
        "value": "metals_ics",
        "requires": "metals_ics",
    },
    {
        "title": labels.name("metals_stellar_mass"),
        "value": "metals_stellar_mass",
        "requires": "metals_stellar_mass",
    },
    {
        "title": labels.name("outflow_rate"),
        "value": "outflow_rate",
        "requires": "outflow_rate",
    },
    {
        "title": labels.name("sfr_bulge"),
        "value": "sfr_bulge",
        "requires": "sfr_bulge",
    },
    {
        "title": labels.name("sfr_bulge_z"),
        "value": "sfr_bulge_z",
        "requires": "sfr_bulge_z",
    },
    {
        "title": labels.name("sfr_disk"),
        "value": "sfr_disk",
        "requires": "sfr_disk",
    },
    {
        "title": labels.name("sfr_disk_z"),
        "value": "sfr_disk_z",
        "requires": "sfr_disk_z",
    },
]


def _filter_modes(mode_list: list[dict], fields: dict) -> list[dict]:
    """Return only modes whose required field is present (or have no requirement)."""
    return [m for m in mode_list if fields.get(m.get("requires", ""), True)]


_CMAPS = [
    # Sequential
    {"title": "Viridis", "value": "viridis"},
    {"title": "Plasma", "value": "plasma"},
    {"title": "Inferno", "value": "inferno"},
    {"title": "Magma", "value": "magma"},
    {"title": "Cividis", "value": "cividis"},
    {"title": "Turbo", "value": "turbo"},
    {"title": "Blues", "value": "Blues"},
    {"title": "Purples", "value": "Purples"},
    {"title": "Greens", "value": "Greens"},
    {"title": "Oranges", "value": "Oranges"},
    {"title": "Reds", "value": "Reds"},
    {"title": "Greys", "value": "Greys"},
    {"title": "YlOrRd", "value": "YlOrRd"},
    {"title": "YlGnBu", "value": "YlGnBu"},
    {"title": "BuPu", "value": "BuPu"},
    {"title": "Hot", "value": "hot"},
    {"title": "Cool", "value": "cool"},
    {"title": "Bone", "value": "bone"},
    {"title": "Copper", "value": "copper"},
    # Diverging
    {"title": "Coolwarm", "value": "coolwarm"},
    {"title": "RdBu", "value": "RdBu"},
    {"title": "Seismic", "value": "seismic"},
    {"title": "Spectral", "value": "Spectral"},
    {"title": "BrBG", "value": "BrBG"},
    # Cyclic / qualitative
    {"title": "Twilight", "value": "twilight"},
    {"title": "Jet", "value": "jet"},
    {"title": "Rainbow", "value": "rainbow"},
]


_HALO_CB = {
    "mvir": ("Mvir", "10^10", "10^15 Msun"),
    "rvir": ("Rvir", "0.03", "3 h^-1 Mpc"),
    "vvir": ("Vvir", "30", "1000 km s^-1"),
    "vmax": ("Vmax", "30", "1000 km s^-1"),
}

_GAL_CB = {
    "stellar_mass": ("M*", "10^8", "10^12.5 Msun"),
    "ssfr": ("sSFR", "10^-14", "10^-6 yr^-1"),
    "sfr": ("SFR", "10^-3", "10^2 Msun yr^-1"),
    "cold_gas": ("Mgas", "10^7", "10^11.5 Msun"),
    "bt": ("B/T", "0", "1"),
    "bh_mass": ("Mbh", "10^4", "10^10 Msun"),
    "ics_mass": ("Mics", "10^6", "10^12 Msun"),
    "age": ("Age", "0", "14 Gyr"),
    "colour_gr": ("g − r", "0.0", "0.9 mag"),
    "colour_ur": ("u − r", "0.8", "2.8 mag"),
    "bulge_mass": ("Mbulge", "10^7", "10^12 Msun"),
    "type": ("Type", "Central", "Satellite"),
    # Gas / outflows
    "cgm_gas": ("Mcgm", "10^7", "10^12 Msun"),
    "h1_gas": ("MH1", "10^7", "10^12 Msun"),
    "h2_gas": ("MH2", "10^6", "10^11 Msun"),
    "hot_gas": ("Mhot", "10^7", "10^12 Msun"),
    "ejected_mass": ("Meject", "10^7", "10^12 Msun"),
    "outflow_rate": ("OutflowRate", "10^-6", "10^3 Msun yr^-1"),
    "mass_loading": ("Eta", "10^-2", "10^3"),
    "cooling": ("Cooling", "10^34", "10^44 erg s^-1"),
    "heating": ("Heating", "10^34", "10^44 erg s^-1"),
    # Structural
    "disk_radius": ("Rdisk", "10^-4", "1 h^-1 Mpc"),
    "bulge_radius": ("Rbulge", "10^-4", "1 h^-1 Mpc"),
    "merger_bulge_mass": ("Mmb", "10^6", "10^12 Msun"),
    "merger_bulge_radius": ("Rmb", "10^-4", "1 h^-1 Mpc"),
    "instability_bulge_mass": ("Mib", "10^6", "10^12 Msun"),
    "instability_bulge_radius": ("Rib", "10^-4", "1 h^-1 Mpc"),
    # SFR components
    "sfr_bulge": ("SFRbulge", "10^-6", "10^3 Msun yr^-1"),
    "sfr_disk": ("SFRdisk", "10^-6", "10^3 Msun yr^-1"),
    "sfr_bulge_z": ("SFRbulgeZ", "10^-6", "1"),
    "sfr_disk_z": ("SFRdiskZ", "10^-6", "1"),
    # Metals
    "metals_stellar_mass": ("Z*", "10^-2", "10^10 Msun"),
    "metals_bulge_mass": ("Zbulge", "10^-2", "10^10 Msun"),
    "metals_cold_gas": ("Zcold", "10^-2", "10^10 Msun"),
    "metals_hot_gas": ("Zhot", "10^-2", "10^10 Msun"),
    "metals_cgm_gas": ("Zcgm", "10^-2", "10^10 Msun"),
    "metals_ejected_mass": ("Zeject", "10^-2", "10^10 Msun"),
    "metals_ics": ("Zics", "10^-2", "10^10 Msun"),
}

# Default colormap applied when a colour-by property is selected.  The user
# can still pick any colormap afterwards; re-selecting a property snaps back
# to its default.  Missing entries fall back to viridis.
_HALO_CMAP_DEFAULTS = {
    "mvir": "viridis",
    "rvir": "cividis",
    "vvir": "plasma",
    "vmax": "plasma",
}

_GAL_CMAP_DEFAULTS = {
    "stellar_mass": "inferno",
    "sfr": "RdBu",
    "ssfr": "RdBu",
    "bt": "YlOrRd",
    "age": "YlOrRd",
    "colour_gr": "RdYlBu_r",
    "colour_ur": "RdYlBu_r",
    "type": "coolwarm",  # fixed — dropdown disabled in this mode
    "bh_mass": "cividis",
    "bulge_mass": "cividis",
    "bulge_radius": "cividis",
    "cgm_gas": "Greens",
    "cold_gas": "Blues",
    "cooling": "Blues",
    "ejected_mass": "inferno",
    "h1_gas": "turbo",
    "h2_gas": "Greens",
    "heating": "Reds",
    "hot_gas": "Reds",
    "ics_mass": "twilight",
    "mass_loading": "inferno",
    "metals_stellar_mass": "BrBG",
    "metals_bulge_mass": "BrBG",
    "metals_cold_gas": "BrBG",
    "metals_hot_gas": "BrBG",
    "metals_cgm_gas": "BrBG",
    "metals_ejected_mass": "BrBG",
    "metals_ics": "BrBG",
    "outflow_rate": "inferno",
    "sfr_bulge": "RdBu",
    "sfr_disk": "RdBu",
    "sfr_bulge_z": "RdBu",
    "sfr_disk_z": "RdBu",
}

_CBAR_BASE = "height:8px;flex:1;min-width:0;border-radius:2px;background:"


def _cbar_style(gradient: str) -> str:
    return _CBAR_BASE + gradient


def _sed_split_key(key: str) -> tuple[str, str]:
    """ "mag_rest_sdss_g" -> ("rest", "sdss_g"), "mag_obs_..." -> ("observed", ...)."""
    if key.startswith("mag_rest_"):
        return "rest", key[len("mag_rest_") :]
    if key.startswith("mag_obs_"):
        return "observed", key[len("mag_obs_") :]
    return "?", key


def _sed_band_title(key: str) -> str:
    """ "mag_rest_sdss_g" -> "SDSS g (rest)", "mag_obs_2mass_j" -> "2MASS J
    (observed)"."""
    from visage.sed.filters import band_label

    frame, filt = _sed_split_key(key)
    return f"{band_label(filt)} ({frame})"


def _sed_band_order(key: str) -> tuple:
    """Observed bands first, each frame blue to red."""
    from visage.sed.filters import wavelength_order

    frame, filt = _sed_split_key(key)
    return (frame != "observed", wavelength_order(filt))


def build_navigation_panel(server, scene: Scene) -> None:
    state, ctrl = server.state, server.controller

    # Navigation state
    # Nothing selected until the user picks something (None = no selection).
    state.nav_halo_idx = None
    state.nav_gal_idx = None
    state.sel_zoom = 0  # the card's zoom in use (3, 5, 10), 0 for none
    state.nav_gal_last_radius = 10.0  # radius of the last galaxy zoom (focus)
    state.nav_x = round(scene._cfg.box_size / 2, 2)
    state.nav_y = round(scene._cfg.box_size / 2, 2)
    state.nav_z = round(scene._cfg.box_size / 2, 2)
    state.nav_distance = 10.0  # Regions sphere radius
    # Target / Environment halo standoff: its own value, so drawing or
    # filling the Regions sphere doesn't change where Go takes you.
    state.nav_halo_distance = 10.0  # 10 Mpc/h
    state.nav_box_xmin = 0.0
    state.nav_box_xmax = round(scene._cfg.box_size / 2, 2)
    state.nav_box_ymin = 0.0
    state.nav_box_ymax = round(scene._cfg.box_size / 2, 2)
    state.nav_box_zmin = 0.0
    state.nav_box_zmax = round(scene._cfg.box_size / 2, 2)
    if scene.is_lightcone:
        # A cone isn't a box from the origin: its own extent, and the
        # sphere at its middle.
        import numpy as np

        try:
            lo, hi = (
                np.asarray(scene.active_model.bounds, float)
                + scene.active_model.offset
            )
            for a, k in zip("xyz", range(3), strict=True):
                state[f"nav_box_{a}min"] = round(float(lo[k]), 2)
                state[f"nav_box_{a}max"] = round(float(hi[k]), 2)
                state[f"nav_{a}"] = round(float(lo[k] + hi[k]) / 2, 2)
        except Exception:
            pass
    state.focus_active = False
    state.isolate_active = False
    state.hd_active = False  # HD model of the selected galaxy (Target tab)
    state.hd_building = False  # its build is running (message shown)
    state.hd_progress = ""  # the message
    state.hd_percent = -1  # its progress, 0-100 (-1: indeterminate)
    state.hd_gas = False  # its halo-gas overlay (the card's Gas button)
    # HD needs a GPU: off (and why) when OpenGL runs on the CPU.
    if not state.has("hd_available"):
        state.hd_available = True
        state.hd_unavailable = ""
    state.nav_active_tab = "layers"
    state.panel_open = False

    # Console — supports multiple parallel sessions. The state vars
    # below always reflect the *active* console; switching consoles
    # syncs them in/out of the per-session Python-side storage dict
    # (`_consoles_data`).
    state.console_input = ""
    state.console_history = []  # active console's history
    state.consoles_list = [{"id": 1, "title": "Console 1"}]
    state.console_active_id = 1
    state.console_popout_show = False
    state.pty_out_data = ""  # base64-encoded latest PTY output chunk
    state.pty_out_seq = 0  # monotonically increasing; JS polls this
    # PTY input relay — JS dispatches native input events to hidden <input> elements
    # bound to these state vars via v-model; that is the only reliable path from
    # external JS to @state.change handlers in Trame 3.
    state.pty_input_raw = ""  # "seq:cid:b64data" — set by JS onData
    state.pty_ensure_seq = 0  # incremented by JS after xterm.js mounts

    # Library
    state.library_files = []  # list of {"name", "path", "kind", "size_kb"}
    state.library_items = (
        []
    )  # open pop-outs: [{id, name, kind, data_url, top_px}]

    # Group info panel state (mirrors galinfo_*)
    state.groupinfo_show = False
    state.groupinfo_items = []

    # ── Filter state (log10 ranges where appropriate) ──────────
    # Halo filters
    state.filter_halo_mvir = [10.0, 15.0]  # log10 Msun
    state.filter_halo_rvir = [0.0, 3.0]  # Mpc/h (raw)
    state.filter_halo_vvir = [0.0, 1000.0]  # km/s   (raw)
    state.filter_halo_len = [0, 10000]  # particle count (raw)
    state.filter_halo_vmax = [0.0, 1000.0]  # km/s   (raw)
    state.filter_halo_conc = [0.0, 50.0]  # NFW concentration (raw)
    state.filter_halo_spin = [0.0, 0.2]  # spin parameter (raw)
    # Galaxy mass / rate filters
    state.filter_gal_smass = [0.0, 14.0]  # log10 Msun
    state.filter_gal_sfr = [-6.0, 5.0]  # log10 Msun/yr (-6 incl. quenched)
    state.filter_gal_ssfr = [-14.0, 0.0]  # log10 yr^-1
    state.filter_gal_coldgas = [0.0, 14.0]  # log10 Msun
    state.filter_gal_bulge = [0.0, 14.0]  # log10 Msun
    state.filter_gal_bt = [0.0, 1.0]  # bulge/total
    state.filter_gal_bhmass = [0.0, 14.0]  # log10 Msun
    state.filter_gal_ics = [0.0, 14.0]  # log10 Msun
    state.filter_gal_h2 = [0.0, 14.0]  # log10 Msun
    state.filter_gal_cgmgas = [0.0, 14.0]  # log10 Msun
    state.filter_gal_hotgas = [0.0, 14.0]  # log10 Msun
    state.filter_gal_h1gas = [0.0, 14.0]  # log10 Msun
    state.filter_gal_ejected = [0.0, 14.0]  # log10 Msun
    state.filter_gal_outflow = [-6.0, 5.0]  # log10 Msun/yr
    state.filter_gal_massload = [-3.0, 5.0]  # log10 dimensionless
    state.filter_gal_cooling = [34.0, 46.0]  # log10 erg/s
    state.filter_gal_heating = [34.0, 46.0]  # log10 erg/s
    # Galaxy structural
    state.filter_gal_diskrad = [-4.0, 1.0]  # log10 Mpc/h
    state.filter_gal_bulgerad = [-4.0, 1.0]  # log10 Mpc/h
    state.filter_gal_mb_mass = [0.0, 14.0]  # log10 Msun (merger bulge mass)
    state.filter_gal_mb_rad = [-4.0, 1.0]  # log10 Mpc/h (merger bulge radius)
    state.filter_gal_ib_mass = [
        0.0,
        14.0,
    ]  # log10 Msun (instability bulge mass)
    state.filter_gal_ib_rad = [
        -4.0,
        1.0,
    ]  # log10 Mpc/h (instability bulge radius)
    # SFR components
    state.filter_gal_sfr_bulge = [-6.0, 5.0]  # log10 Msun/yr
    state.filter_gal_sfr_disk = [-6.0, 5.0]  # log10 Msun/yr
    state.filter_gal_sfr_blg_z = [-6.0, 1.0]  # log10 dimensionless
    state.filter_gal_sfr_dsk_z = [-6.0, 1.0]  # log10 dimensionless
    # Metals
    state.filter_gal_met_cg = [-2.0, 12.0]  # log10 Msun (metals cold gas)
    state.filter_gal_met_sm = [-2.0, 12.0]  # log10 Msun (metals stellar)
    state.filter_gal_met_bm = [-2.0, 12.0]  # log10 Msun (metals bulge)
    state.filter_gal_met_hg = [-2.0, 12.0]  # log10 Msun (metals hot gas)
    state.filter_gal_met_em = [-2.0, 12.0]  # log10 Msun (metals ejected)
    state.filter_gal_met_ics = [-2.0, 12.0]  # log10 Msun (metals ICS)
    state.filter_gal_met_cgm = [-2.0, 12.0]  # log10 Msun (metals CGM)
    # The Filters dials: the property each shows, the properties this
    # model has (with where they sit on the ring) and every dial filter's
    # limits (visage.js draws them).
    state.dial_halo = "filter_halo_mvir"
    state.dial_gal = "filter_gal_smass"
    state.dial_items = {"halo": [], "gal": []}
    state.dial_values = {}
    # Misc
    _snap_max = max(0, scene.primary.snap_table.count - 1)
    # Categoricals
    state.filter_gal_type = "both"  # both | central | satellite
    state.filter_gal_ffb = "any"  # any | yes | no   (FFBRegime)
    state.filter_gal_cgm = "any"  # any | cold | hot (Regime 0/1)
    # Environment categories — each checkbox toggles inclusion of that class.
    # When all four are checked the filter is a no-op (= "show all").
    state.env_show_field = True
    state.env_show_pairs = True
    state.env_show_group = True
    state.env_show_cluster = True
    state.filter_gal_age = [0.0, 14.0]  # Gyr  (mass-weighted stellar age)

    # ── Galaxy info panel ──────────────────────────────────────
    state.galinfo_show = False
    state.galinfo_items = []  # list[{label, value}] for the panel

    # ── Record state ───────────────────────────────────────────
    state.recording_active = False
    state.recording_frames = 0
    state.recording_dir = ""
    state.last_screenshot = ""
    state.last_movie = ""
    state.movie_fps = 10
    state.movie_resolution = "native"  # native | hd | uhd
    state.movie_formats = ["gif"]  # any of gif, mov, png
    state.screenshot_label = ""
    state.screenshot_formats = ["png"]  # any of SCREENSHOT_FORMATS
    state.movie_label = ""
    state.movie_loop = True  # only used for GIF output
    state.movie_capture = "window"  # window | view (visage.utils.recording)
    state.movie_quality = _rec.DEFAULT_QUALITY
    state.rec_token = ""  # the window upload's one-time key
    state.rec_bitrates = {k: q["bitrate"] for k, q in _rec.QUALITY.items()}

    # Colorbar state — full style strings to avoid Vue concatenation issues
    from visage.utils.colormap import cmap_css_gradient

    _h_label, _h_min, _h_max = _HALO_CB[scene.halo_layer.color_mode]
    _g_label, _g_min, _g_max = _GAL_CB.get(
        scene.galaxy_layer.color_mode, ("—", "—", "—")
    )
    state.halo_cbar_style = _cbar_style(
        cmap_css_gradient(scene.halo_layer.colormap)
    )
    state.halo_cbar_min = _h_min
    state.halo_cbar_max = _h_max
    state.gal_cbar_style = _cbar_style(
        cmap_css_gradient(scene.galaxy_layer.colormap)
    )
    state.gal_cbar_min = _g_min
    state.gal_cbar_max = _g_max

    # Layer state
    state.halos_visible = True
    state.galaxies_visible = True
    state.dust_glow = False
    state.disc_shapes = False
    # Point dilution (visage.scene.dilution): off unless asked for.
    from visage.scene.dilution import DILUTION as _DIL

    # (On already for a big box: visage.scene.model, before its first draw.)
    state.dilute = bool(_DIL.enabled)
    state.dilute_ok = False  # offered when a snapshot is big
    state.dilute_note = ""  # "drawing 1.9M of 18M"
    state.dilute_hint = False  # frames are slow: suggest it
    scene.halo_layer.opacity = _HALO_OPACITY
    scene.galaxy_layer.opacity = 1.0
    state.halo_opacity = scene.halo_layer.opacity
    state.galaxy_opacity = scene.galaxy_layer.opacity
    # No control in the panel — the glow is fixed at the values the layer
    # defaults to.  The state vars remain so saved box profiles, stories
    # and console commands can still address them.
    state.galaxy_glow = scene.galaxy_layer.emissive
    state.galaxy_glow_strength = scene.galaxy_layer.glow_strength
    state.halo_color_mode = scene.halo_layer.color_mode
    state.galaxy_color_mode = scene.galaxy_layer.color_mode
    state.halo_colormap = scene.halo_layer.colormap
    state.galaxy_colormap = scene.galaxy_layer.colormap
    # Reverse boxes beside the colormap menus (matplotlib's "<name>_r").
    state.halo_cmap_reverse = False
    state.galaxy_cmap_reverse = False
    _view_defaults = {
        k: state[k]
        for k in (
            "halos_visible",
            "galaxies_visible",
            "halo_opacity",
            "galaxy_opacity",
            "halo_color_mode",
            "galaxy_color_mode",
            "halo_colormap",
            "galaxy_colormap",
            "halo_cmap_reverse",
            "galaxy_cmap_reverse",
        )
    }
    _view_defaults.update(
        dust_glow=False,
        disc_shapes=False,
        photometry_visible=False,
        plot_dark=True,
        find_preset=None,
        find_id="",
    )

    # ── Synthetic Photometry — its OWN independent layer (scene.sed_layer),
    #    shown in a dedicated Photometry tab (Lightcone Mode only). Completely
    #    separate from the galaxies: their own Visible/Opacity, so you can show
    #    photometry with the galaxies on, off, or on their own. When visible it
    #    paints a false-colour STACK of the ticked filter bands (each tinted
    #    its representative colour).
    state.photometry_visible = False
    state.photometry_opacity = 1.0
    state.sed_galaxy_bands = []  # ticked filter keys (multi-select stack)
    state.sed_legend = []  # [{title, color}] swatches for the ticked bands

    # ── Auto-discovered galaxy properties ──────────────────────────────
    # Datasets SAGE wrote that ViSAGE has no named field for. They get a
    # Colour-by entry and a filter slider each, built from the model file
    # itself, so the UI always matches the output it is showing.
    state.extra_halo_filters = []  # [{key,label,log,min,max,step}]
    state.extra_gal_filters = []
    for _i in range(_MAX_EXTRA_HALO):
        setattr(state, f"extra_halo_filter_{_i}", [0.0, 1.0])
    for _i in range(_MAX_EXTRA_GAL):
        setattr(state, f"extra_gal_filter_{_i}", [0.0, 1.0])

    def _is_halo_property(key: str) -> bool:
        k = key.lower()
        return any(h in k for h in _HALO_NAME_HINTS)

    def _extra_spec(f: dict) -> dict:
        return {
            "key": f["key"],
            "label": f.get("slider")
            or (f"{f['label']} (log10)" if f["log"] else f["label"]),
            "log": f["log"],
            "min": f["min"],
            "max": f["max"],
            "step": round((f["max"] - f["min"]) / 100.0, 6) or 0.01,
        }

    def _rebuild_extra_fields() -> None:
        found = list(getattr(scene.active_model, "extra_fields", []) or [])
        halo = [_extra_spec(f) for f in found if _is_halo_property(f["key"])]
        gal = [
            _extra_spec(f) for f in found if not _is_halo_property(f["key"])
        ]
        state.extra_halo_filters = halo[:_MAX_EXTRA_HALO]
        state.extra_gal_filters = gal[:_MAX_EXTRA_GAL]
        for prefix, specs, cap in (
            ("extra_halo_filter", state.extra_halo_filters, _MAX_EXTRA_HALO),
            ("extra_gal_filter", state.extra_gal_filters, _MAX_EXTRA_GAL),
        ):
            for i in range(cap):
                rng = (
                    [specs[i]["min"], specs[i]["max"]]
                    if i < len(specs)
                    else [0.0, 1.0]
                )
                setattr(state, f"{prefix}_{i}", rng)

    def _extra_modes() -> list:
        """Colour-by entries for the discovered properties.

        They are per-galaxy values, so they can only be painted on the
        galaxies — a host-halo property is tagged as such rather than
        being offered under Halo Colour-by, where the halo layer has no
        per-galaxy array to colour with.
        """
        out = []
        for f in getattr(scene.active_model, "extra_fields", []) or []:
            title = f["label"]
            if _is_halo_property(f["key"]) and not f.get("slider"):
                title = f"{title} (halo)"
            out.append({"title": title, "value": f"extra:{f['key']}"})
        return out

    def _colour_modes() -> list:
        """Rest-frame colours, where SAGE26's magnitudes give them."""
        from visage.scene.galaxy_layer import COLOUR_INDICES

        layer = getattr(scene.active_model, "galaxy_layer", None)
        snap = getattr(layer, "_snapshot", None)
        mags = (getattr(snap, "sed_mags", None) or {}) if snap else {}
        return [
            {"title": labels.name(key), "value": key}
            for key, bands in COLOUR_INDICES.items()
            if all(f"mag_rest_{b}" in mags for b in bands)
        ]

    def _sorted_modes(modes: list) -> list:
        return sorted(modes, key=lambda m: str(m["title"]).lower())

    def _rebuild_color_mode_lists() -> None:
        fields = dict(scene.active_model.fields_available)
        sed_bands = getattr(scene.active_model, "sed_bands_available", [])
        # Each ticked item contributes its own representative colour to the
        # stack (multi-select). Items are raw filter bands (brightness) plus,
        # for rest-frame bands with a known solar magnitude, a mass-to-light
        # entry — all stackable together in any combination.
        from visage.sed.filters import SOLAR_ABSMAG_AB, band_label

        sed_bands = sorted(sed_bands, key=_sed_band_order)
        sed_modes = [
            {"title": _sed_band_title(k), "value": k} for k in sed_bands
        ]
        for k in sed_bands:
            frame, filt = _sed_split_key(k)
            if frame == "rest" and filt in SOLAR_ABSMAG_AB:
                sed_modes.append(
                    {
                        "title": f"M*/L ({band_label(filt)}, rest)",
                        "value": f"ml:{k}",
                    }
                )
        # Alphabetical, matching the filter sliders.
        state.halo_color_modes = _sorted_modes(
            _filter_modes(_HALO_MODES, fields)
        )
        # SED bands live only in the dedicated Synthetic Photometry section
        # below, not in the general "Colour by" dropdown.
        # Structure first, ruled off: the default view, not a property.
        modes = (
            _filter_modes(_GALAXY_MODES, fields)
            + _extra_modes()
            + _colour_modes()
        )
        state.galaxy_color_modes = [
            {
                "title": "Structure",
                "value": "structure",
                "props": {"class": "sage-list-rule"},
            }
        ] + _sorted_modes([m for m in modes if m["value"] != "structure"])
        state.sed_color_modes = sed_modes
        state.has_sed_data = bool(sed_modes)
        state.is_lightcone = scene.is_lightcone

    _rebuild_extra_fields()
    _rebuild_color_mode_lists()

    def _sed_legend(items: list) -> list:
        """Colour-swatch legend for the ticked stack items (name + CSS
        colour). Handles both filter bands and 'ml:'-prefixed M/L items."""
        from visage.sed.filters import band_colour

        out = []
        for item in items:
            is_ml = item.startswith("ml:")
            key = item[len("ml:") :] if is_ml else item
            filt = key
            for pre in ("mag_rest_", "mag_obs_"):
                if filt.startswith(pre):
                    filt = filt[len(pre) :]
                    break
            r, g, b = band_colour(filt)
            title = _sed_band_title(key)
            if is_ml:
                title = f"M*/L · {title}"
            out.append(
                {
                    "title": title,
                    "color": f"rgb({int(r * 255)},{int(g * 255)},{int(b * 255)})",
                }
            )
        return out

    # Pre-tick the first band so the photometry layer has something to show
    # the moment it's switched on. The layer itself starts hidden (built in
    # LightconeModel with visible=False), so this doesn't change the initial
    # view — the galaxies keep their normal colouring.
    if state.has_sed_data and state.sed_color_modes:
        # SDSS r when the cone has it, else the bluest band.
        _vals = [m["value"] for m in state.sed_color_modes]
        state.sed_galaxy_bands = [
            "mag_obs_sdss_r" if "mag_obs_sdss_r" in _vals else _vals[0]
        ]
        state.sed_legend = _sed_legend(state.sed_galaxy_bands)

    def _push():
        focus = scene._focus_region
        state.region_on = (
            focus is not None
            and focus["type"] == "region"
            and not focus["marking"]
        )
        if hasattr(server.controller, "view_update"):
            server.controller.view_update()

    # ------------------------------------------------------------------
    # Filter recompute — runs whenever any filter changes OR snapshot changes
    # ------------------------------------------------------------------

    _hosts: dict = {}  # each galaxy's host halo, per snapshot

    def _apply_filters() -> None:
        import numpy as np

        halos, galaxies = scene.active_model.loader.get(scene.current_snap)

        # Halo filters.  Vmax is the only one of the structural four the
        # halo snapshot carries; Len / Concentration / Spin exist per
        # galaxy (as host-halo columns) and are applied to the galaxies
        # below — their state keys keep the filter_halo_ prefix so saved
        # box profiles and stories still load.
        m_lo, m_hi = state.filter_halo_mvir
        r_lo, r_hi = state.filter_halo_rvir
        v_lo, v_hi = state.filter_halo_vvir
        vmax_lo, vmax_hi = state.filter_halo_vmax

        full = (
            float(m_lo) <= 10.0 + 1e-6
            and float(m_hi) >= 15.0 - 1e-6
            and float(r_lo) <= 0.0 + 1e-6
            and float(r_hi) >= 3.0 - 1e-6
            and float(v_lo) <= 0.0 + 1e-6
            and float(v_hi) >= 1000.0 - 1e-6
            and float(vmax_lo) <= 0.0 + 1e-6
            and float(vmax_hi) >= 1000.0 - 1e-6
        )
        h_mask = None
        if not full:
            h_mvir_log = np.log10(np.maximum(halos.masses, 1.0))
            h_mask = (
                (h_mvir_log >= float(m_lo))
                & (h_mvir_log <= float(m_hi))
                & (halos.rvir >= float(r_lo))
                & (halos.rvir <= float(r_hi))
                & (halos.vvir >= float(v_lo))
                & (halos.vvir <= float(v_hi))
                & (halos.vmax >= float(vmax_lo))
                & (halos.vmax <= float(vmax_hi))
            )

        # Galaxy: stellar mass, sSFR, B/T, type
        g_mask = None
        if galaxies.count:
            g_mask = galaxy_mask(
                galaxies,
                scene.active_model.fields_available,
                state,
            )
        # Each filters the other: a galaxy shows if its host halo does, and
        # (with a galaxy filter set) a halo shows if it hosts a galaxy that
        # does.
        if (
            galaxies.count
            and halos.count
            and (h_mask is not None or not g_mask.all())
        ):
            key = (scene.active_model.name, scene.current_snap)
            if _hosts.get("key") != key:
                _hosts["key"] = key
                _hosts["rows"] = host_halo_rows(halos, galaxies)
            host = _hosts["rows"]
            if h_mask is not None:
                g_mask = g_mask & (host >= 0) & h_mask[np.maximum(host, 0)]
            if not g_mask.all():
                kept = np.zeros(halos.count, dtype=bool)
                kept[host[g_mask & (host >= 0)]] = True
                h_mask = kept if h_mask is None else h_mask & kept
        if g_mask is not None and g_mask.all():
            g_mask = None  # nothing filtered out
        scene.halo_layer.set_filter_mask(h_mask)
        scene.galaxy_layer.set_filter_mask(g_mask if galaxies.count else None)

        if not scene.changing_snapshot:  # its caller pushes the frame
            _push()

    # Re-apply on every snapshot change (new data, masks must be rebuilt)
    scene.register_snap_change_callback(lambda _n: _apply_filters())

    def _dial_values() -> None:
        items = state.dial_items or {}
        state.dial_values = {
            d["key"]: list(state[d["key"]])
            for side in ("halo", "gal")
            for d in items.get(side, [])
        }

    # Each dial's histogram needs its property's whole column, and a lean
    # snapshot reads columns from disk: so the histograms are made only
    # while the Filters panel is open, off the main thread after a
    # snapshot change (the dials show at once, their rings fill in), and
    # kept per snapshot (they're tiny) so going back is instant.
    _dial_cache: dict = {}
    _dial_job = [0]

    def _filters_open() -> bool:
        return bool(state.panel_open) and state.nav_active_tab == "filters"

    def _dial_items() -> None:
        """The dials' properties for this model and snapshot."""
        model = scene.active_model
        snap = scene.current_snap
        key = (id(model), snap)
        _dial_job[0] += 1
        hit = _dial_cache.get(key)
        if hit is not None:
            state.dial_items = hit
            _dial_values()
            return
        halos, galaxies = model.loader.get(snap)
        args = (
            halos,
            galaxies,
            model.fields_available,
            state.extra_halo_filters,
            state.extra_gal_filters,
        )
        state.dial_items = dials.items(*args, hist=False)
        _dial_values()
        if not _filters_open():
            return
        job = _dial_job[0]

        async def _fill():
            full = await asyncio.to_thread(dials.items, *args)
            if len(_dial_cache) > 512:
                _dial_cache.clear()
            _dial_cache[key] = full
            if job == _dial_job[0]:
                state.dial_items = full
                _dial_values()
                state.flush()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # no event loop (start-up): rings stay empty
            return
        loop.create_task(_fill())

    @state.change("nav_active_tab", "panel_open")
    def _on_panel(**_):
        if _filters_open():
            _dial_items()

    scene.register_snap_change_callback(lambda _n: _dial_items())
    _dial_items()

    # A dragged slider emits a value per step, and every one of them would
    # otherwise recompute the masks AND rebuild every point cloud.  Coalesce
    # the burst and apply once it settles, so dragging stays smooth and the
    # value you release on is always the one that gets applied.
    _FILTER_DEBOUNCE_S = 0.12
    _filter_task: list = [None]
    _filter_pending: list = [False]

    async def _filter_debounce() -> None:
        try:
            while True:
                await asyncio.sleep(_FILTER_DEBOUNCE_S)
                if not _filter_pending[0]:
                    break
                _filter_pending[0] = False
                _apply_filters()
        except asyncio.CancelledError:
            pass
        finally:
            _filter_task[0] = None

    def _apply_filters_soon() -> None:
        _filter_pending[0] = True
        if _filter_task[0] is not None and not _filter_task[0].done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No running loop (headless tests) — just do it now.
            _filter_pending[0] = False
            _apply_filters()
            return
        _filter_task[0] = loop.create_task(_filter_debounce())

    @state.change(
        "filter_halo_mvir",
        "filter_halo_rvir",
        "filter_halo_vvir",
        "filter_halo_len",
        "filter_halo_vmax",
        "filter_halo_conc",
        "filter_halo_spin",
        "filter_gal_smass",
        "filter_gal_sfr",
        "filter_gal_ssfr",
        "filter_gal_coldgas",
        "filter_gal_bulge",
        "filter_gal_bt",
        "filter_gal_type",
        "filter_gal_bhmass",
        "filter_gal_ics",
        "filter_gal_h2",
        "filter_gal_cgmgas",
        "filter_gal_hotgas",
        "filter_gal_h1gas",
        "filter_gal_ejected",
        "filter_gal_outflow",
        "filter_gal_massload",
        "filter_gal_cooling",
        "filter_gal_heating",
        "filter_gal_diskrad",
        "filter_gal_bulgerad",
        "filter_gal_mb_mass",
        "filter_gal_mb_rad",
        "filter_gal_ib_mass",
        "filter_gal_ib_rad",
        "filter_gal_sfr_bulge",
        "filter_gal_sfr_disk",
        "filter_gal_sfr_blg_z",
        "filter_gal_sfr_dsk_z",
        "filter_gal_met_cg",
        "filter_gal_met_sm",
        "filter_gal_met_bm",
        "filter_gal_met_hg",
        "filter_gal_met_em",
        "filter_gal_met_ics",
        "filter_gal_met_cgm",
        "filter_gal_ffb",
        "filter_gal_cgm",
        "env_show_field",
        "env_show_pairs",
        "env_show_group",
        "env_show_cluster",
        "filter_gal_age",
        *(f"extra_halo_filter_{i}" for i in range(_MAX_EXTRA_HALO)),
        *(f"extra_gal_filter_{i}" for i in range(_MAX_EXTRA_GAL)),
    )
    def on_filter_change(**_):
        _apply_filters_soon()
        _dial_values()

    @ctrl.set("reset_opacities")
    def on_reset_opacities():
        state.halo_opacity = _HALO_OPACITY
        state.galaxy_opacity = 1.0
        state.flush()

    @ctrl.set("reset_filters")
    def on_reset_filters():
        for prefix, specs in (
            ("extra_halo_filter", state.extra_halo_filters or []),
            ("extra_gal_filter", state.extra_gal_filters or []),
        ):
            for i, spec in enumerate(specs):
                setattr(state, f"{prefix}_{i}", [spec["min"], spec["max"]])
        state.filter_halo_mvir = [10.0, 15.0]
        state.filter_halo_rvir = [0.0, 3.0]
        state.filter_halo_vvir = [0.0, 1000.0]
        state.filter_halo_len = [0, 10000]
        state.filter_halo_vmax = [0.0, 1000.0]
        state.filter_halo_conc = [0.0, 50.0]
        state.filter_halo_spin = [0.0, 0.2]
        state.filter_gal_smass = [0.0, 14.0]
        state.filter_gal_sfr = [-6.0, 5.0]
        state.filter_gal_ssfr = [-14.0, 0.0]
        state.filter_gal_coldgas = [0.0, 14.0]
        state.filter_gal_bulge = [0.0, 14.0]
        state.filter_gal_bt = [0.0, 1.0]
        state.filter_gal_type = "both"
        state.filter_gal_bhmass = [0.0, 14.0]
        state.filter_gal_ics = [0.0, 14.0]
        state.filter_gal_h2 = [0.0, 14.0]
        state.filter_gal_cgmgas = [0.0, 14.0]
        state.filter_gal_hotgas = [0.0, 14.0]
        state.filter_gal_h1gas = [0.0, 14.0]
        state.filter_gal_ejected = [0.0, 14.0]
        state.filter_gal_outflow = [-6.0, 5.0]
        state.filter_gal_massload = [-3.0, 5.0]
        state.filter_gal_cooling = [34.0, 46.0]
        state.filter_gal_heating = [34.0, 46.0]
        state.filter_gal_diskrad = [-4.0, 1.0]
        state.filter_gal_bulgerad = [-4.0, 1.0]
        state.filter_gal_mb_mass = [0.0, 14.0]
        state.filter_gal_mb_rad = [-4.0, 1.0]
        state.filter_gal_ib_mass = [0.0, 14.0]
        state.filter_gal_ib_rad = [-4.0, 1.0]
        state.filter_gal_sfr_bulge = [-6.0, 5.0]
        state.filter_gal_sfr_disk = [-6.0, 5.0]
        state.filter_gal_sfr_blg_z = [-6.0, 1.0]
        state.filter_gal_sfr_dsk_z = [-6.0, 1.0]
        state.filter_gal_met_cg = [-2.0, 12.0]
        state.filter_gal_met_sm = [-2.0, 12.0]
        state.filter_gal_met_bm = [-2.0, 12.0]
        state.filter_gal_met_hg = [-2.0, 12.0]
        state.filter_gal_met_em = [-2.0, 12.0]
        state.filter_gal_met_ics = [-2.0, 12.0]
        state.filter_gal_met_cgm = [-2.0, 12.0]
        state.filter_gal_ffb = "any"
        state.filter_gal_cgm = "any"
        state.env_show_field = True
        state.env_show_pairs = True
        state.env_show_group = True
        state.env_show_cluster = True
        state.filter_gal_age = [0.0, 14.0]
        state.flush()

    # ------------------------------------------------------------------
    # Layer change handlers
    # ------------------------------------------------------------------

    @state.change("halos_visible")
    def on_halo_toggle(halos_visible, **_):
        scene.halo_layer.visible = bool(halos_visible)
        _push()

    @state.change("dust_glow")
    def on_dust_glow(dust_glow, **_):
        scene.galaxy_layer.set_dust_glow(bool(dust_glow))
        _push()

    @state.change("disc_shapes")
    def on_disc_shapes(disc_shapes, **_):
        scene.galaxy_layer.set_disc_shapes(bool(disc_shapes))
        _push()

    # ── Point dilution (visage.scene.dilution) ─────────────────────────
    # An option for big boxes: draw a sample of the galaxies and haloes,
    # all of them near the camera and fewer further away (level of
    # detail).  Its size is chosen once, when switched on; the sample is
    # chosen again when the view comes to rest.  Screenshots and
    # recordings are made at full detail (_full_detail) without the view
    # showing it.
    import numpy as _np

    from visage.scene.dilution import (
        DILUTION,
        full_detail,
        full_frame,
        prepare_all,
        redraw_all,
    )
    from visage.utils import frame_delivery as _fd

    _DILUTE_OFFER = 500_000  # offer it from this many points in a layer
    _SLOW_MS = 66.0  # frames slower than this (15 fps): suggest it
    _slow: list[float] = []

    def _layers():  # (haloes are never sampled)
        layer = scene.galaxy_layer
        return [layer] if layer._snapshot is not None and layer.visible else []

    def _drawn() -> int:
        out = 0
        for layer in _layers():
            m = layer._combined_mask()
            n = (
                layer._snapshot.count
                if m is None
                else int(_np.count_nonzero(m))
            )
            out = max(out, n)
        return out

    def _dilute_refresh() -> None:
        total = max((layer._snapshot.count for layer in _layers()), default=0)
        state.dilute_ok = total >= _DILUTE_OFFER or bool(state.dilute)
        if DILUTION.active:
            state.dilute_note = f"Drawing {_drawn():,} of {total:,}"
        else:
            state.dilute_note = ""

    def _redraw_layers() -> None:
        redraw_all(scene)

    def _full_detail():
        return full_detail(scene)

    @state.change("dilute")
    def on_dilute(dilute, **_):
        if bool(dilute) == DILUTION.enabled:
            return
        if dilute:
            DILUTION.switch_on(_drawn())
            _look_now()
            _start_lod()
            # The browser records a Whole window capture as shown, so full
            # detail needs View only.
            if state.movie_capture == "window":
                state.movie_capture = "view"
        else:
            DILUTION.switch_off()
        state.dilute_hint = False
        _slow.clear()
        _redraw_layers()
        _dilute_refresh()
        _push()

    @state.change("movie_capture")
    def on_capture_with_dilution(movie_capture, **_):
        if DILUTION.enabled and movie_capture == "window":
            state.movie_capture = "view"

    def _on_frame() -> None:
        ms = _fd.last_render_s[0]
        DILUTION.note_frame(ms)
        if DILUTION.enabled and _start_lod():
            # Switched on before the app ran (a big box): follow the
            # camera from the first frame on.
            _look_now()
            _redraw_layers()
            _dilute_refresh()
            _push()
        if DILUTION.enabled or not state.dilute_ok or state.dilute_hint:
            return
        _slow.append(ms * 1000.0)
        del _slow[:-20]
        if len(_slow) == 20 and float(_np.median(_slow)) > _SLOW_MS:
            state.dilute_hint = True

    _fd.on_frame.append(_on_frame)

    # The sample follows the camera (visage.scene.dilution): chosen again
    # once the view has moved and come to rest, never while it moves.
    _REST_S = 0.4  # no frame for this long: the view is at rest
    _lod_task: list = [None]
    _lod_key: list = [None]

    def _cam_key():
        c = scene.plotter.camera
        return (
            tuple(round(float(v), 6) for v in c.position),
            tuple(round(float(v), 6) for v in c.focal_point),
            round(float(c.view_angle), 4),
        )

    def _look_now() -> None:
        c = scene.plotter.camera
        DILUTION.look_from(c.position, c.focal_point, c.view_angle)
        _lod_key[0] = _cam_key()

    def _start_lod() -> bool:
        """Follow the camera, if not already: True when this started it.
        Before the app's event loop runs there is nothing to run it in;
        the first frame drawn then starts it (_on_frame)."""
        if _lod_task[0] is not None:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        _lod_task[0] = loop.create_task(_lod_loop())
        return True

    async def _lod_loop():
        import time

        try:
            while DILUTION.enabled:
                await asyncio.sleep(0.25)
                if not DILUTION.active or _cam_key() == _lod_key[0]:
                    continue
                if time.monotonic() - _fd.last_frame[0] < _REST_S:
                    continue
                _look_now()
                key = _lod_key[0]
                # The chances off the server's thread (numpy), the
                # drawing on it (VTK); a view that moves meanwhile waits
                # for its own rest.
                await asyncio.to_thread(prepare_all, scene)
                if _cam_key() != key or not DILUTION.active:
                    continue
                _redraw_layers()
                _dilute_refresh()
                _push()
        finally:
            _lod_task[0] = None

    def _dilute_model_change(*_):
        DILUTION.renew()
        _dilute_refresh()

    scene.register_snap_change_callback(lambda _n: _dilute_refresh())
    scene.register_model_change_callback(_dilute_model_change)

    # ── About this run (visage.utils.provenance) ───────────────────────
    # What made the loaded box or cone, and anything its stages disagree
    # on (shown here, and once as a warning when the model loads).
    state.prov_open = False
    state.prov_lines = []
    state.prov_warnings = []
    _prov_warned: set = set()

    def _refresh_provenance(*_) -> None:
        from visage.utils import provenance

        model = scene.active_model
        cfg = getattr(model, "cfg", None)
        try:
            if scene.is_lightcone:
                path = getattr(model, "path", None)
                prov = provenance.read(path) if path else {}
                warnings = provenance.cone_warnings(prov)
            else:
                from visage.io import halo_reader

                path = cfg.hdf5_path
                prov = provenance.read(path)
                trees = halo_reader._resolve_tree_files(
                    pathlib.Path(cfg.tree_dir),
                    cfg.tree_name,
                    cfg.first_file,
                    cfg.last_file,
                    getattr(cfg, "tree_type", ""),
                )
                warnings = provenance.check(
                    cfg,
                    prov,
                    a_list=model.snap_table.scale_factors,
                    trees=trees,
                )
        except Exception:
            prov, warnings, path = {}, [], None
        state.prov_lines = provenance.summary(prov) if prov else []
        state.prov_warnings = warnings
        key = str(path)
        if warnings and key not in _prov_warned:
            _prov_warned.add(key)
            more = (
                f" (and {len(warnings) - 1} more: see About this run in "
                "Structure)"
                if len(warnings) > 1
                else ""
            )
            state.notice_text = f"Stages disagree: {warnings[0]}{more}"
            state.notice_color = "warning"
            state.notice_show = True

    _refresh_provenance()
    scene.register_model_change_callback(_refresh_provenance)

    @state.change("galaxies_visible")
    def on_galaxy_toggle(galaxies_visible, **_):
        scene.galaxy_layer.visible = bool(galaxies_visible)
        _push()

    @state.change("halo_opacity")
    def on_halo_opacity(halo_opacity, **_):
        scene.halo_layer.opacity = float(halo_opacity)
        _push()

    @state.change("galaxy_opacity")
    def on_galaxy_opacity(galaxy_opacity, **_):
        scene.galaxy_layer.opacity = float(galaxy_opacity)
        _push()

    @state.change("galaxy_glow_strength")
    def on_galaxy_glow_strength(galaxy_glow_strength, **_):
        scene.galaxy_layer.glow_strength = float(galaxy_glow_strength)
        _push()

    @state.change("galaxy_glow")
    def on_galaxy_glow(galaxy_glow, **_):
        scene.galaxy_layer.emissive = bool(galaxy_glow)
        _push()

    @state.change("halo_color_mode")
    def on_halo_mode(halo_color_mode, **_):
        # Snap to the property's default colormap — unless the same update
        # also set the colormap explicitly (story scenes, console commands).
        # Mode and colormap go to the layer together: one rebuild.
        cmap = None
        if "halo_colormap" not in state.modified_keys:
            state.halo_colormap = _HALO_CMAP_DEFAULTS.get(
                halo_color_mode, "viridis"
            )
            cmap = _cmap_name(state.halo_colormap, state.halo_cmap_reverse)
        scene.halo_layer.set_colouring(halo_color_mode, cmap)
        _, lo, hi = _HALO_CB[halo_color_mode]
        state.halo_cbar_min = lo
        state.halo_cbar_max = hi
        _push()

    def _sed_layer():
        """The photometry layer for the active model (None outside lightcones)."""
        return getattr(scene.active_model, "sed_layer", None)

    @state.change("photometry_visible")
    def on_photometry_visible(photometry_visible, **_):
        # Photometry is its own layer, but it's a distinct *view*: turning it
        # on hides the normal galaxies by default so the photometry image
        # reads cleanly (and turning it off brings them back). The user can
        # still re-enable galaxies manually to overlay both.
        layer = _sed_layer()
        if layer is not None:
            # Make sure the current stack is applied before showing it.
            bands = list(state.sed_galaxy_bands or [])
            if bands:
                layer.set_sed_bands(bands)
                layer.color_mode = "sedstack"
            layer.visible = bool(photometry_visible)
        # Swap the galaxies out for the photometry image (and back).
        state.galaxies_visible = not bool(photometry_visible)
        _push()

    @state.change("photometry_opacity")
    def on_photometry_opacity(photometry_opacity, **_):
        layer = _sed_layer()
        if layer is not None:
            layer.opacity = float(photometry_opacity)
        _push()

    @state.change("sed_galaxy_bands")
    def on_sed_bands(sed_galaxy_bands, **_):
        # Ticking/unticking filters restyles the stack legend and recomposites
        # the photometry layer (if it exists / is showing).
        bands = list(sed_galaxy_bands or [])
        state.sed_legend = _sed_legend(bands)
        layer = _sed_layer()
        if layer is not None and bands:
            layer.set_sed_bands(bands)
            layer.color_mode = "sedstack"
            _push()

    @state.change("galaxy_color_mode")
    def on_galaxy_mode(galaxy_color_mode, **_):
        # Snap to the property's default colormap — unless the same update
        # also set the colormap explicitly (story scenes, console commands).
        # Structure mode has no colormap (dropdown disabled), so leave it.
        # Type is fixed at coolwarm (dropdown disabled), so always force it.
        # Mode and colormap go to the layer together: one rebuild.
        cmap = None
        if galaxy_color_mode == "type":
            cmap = _GAL_CMAP_DEFAULTS["type"]
        elif (
            galaxy_color_mode != "structure"
            and "galaxy_colormap" not in state.modified_keys
        ):
            cmap = _GAL_CMAP_DEFAULTS.get(galaxy_color_mode, "viridis")
        if cmap is not None:
            state.galaxy_colormap = cmap
            cmap = _cmap_name(cmap, state.galaxy_cmap_reverse)
        scene.galaxy_layer.set_colouring(galaxy_color_mode, cmap)
        if galaxy_color_mode in _GAL_CB:
            _, lo, hi = _GAL_CB[galaxy_color_mode]
        else:
            lo, hi = "—", "—"
        state.gal_cbar_min = lo
        state.gal_cbar_max = hi
        _push()

    def _cmap_name(name, reverse) -> str:
        """The colormap as drawn: reversed ("_r") when its box is ticked
        (a name that is already reversed flips back)."""
        name = str(name or "viridis")
        if not reverse:
            return name
        return name[:-2] if name.endswith("_r") else f"{name}_r"

    @state.change("halo_colormap", "halo_cmap_reverse")
    def on_halo_cmap(halo_colormap, halo_cmap_reverse=False, **_):
        name = _cmap_name(halo_colormap, halo_cmap_reverse)
        scene.halo_layer.colormap = name
        from visage.utils.colormap import cmap_css_gradient

        state.halo_cbar_style = _cbar_style(cmap_css_gradient(name))
        _push()

    @state.change("galaxy_colormap", "galaxy_cmap_reverse")
    def on_galaxy_cmap(galaxy_colormap, galaxy_cmap_reverse=False, **_):
        name = _cmap_name(galaxy_colormap, galaxy_cmap_reverse)
        scene.galaxy_layer.colormap = name
        from visage.utils.colormap import cmap_css_gradient

        state.gal_cbar_style = _cbar_style(cmap_css_gradient(name))
        _push()

    def _clear_draw_widgets() -> None:
        """Take any drawn Regions shape out of the view."""
        state.region_handles = False

    # Clear draw widgets whenever the primary model changes (world coords shift).
    scene.register_model_change_callback(_clear_draw_widgets)
    scene.register_model_change_callback(_rebuild_extra_fields)

    def _on_model_change(*_):
        _dial_cache.clear()  # a reloaded model may reuse an id
        _dial_items()

    scene.register_model_change_callback(_on_model_change)
    scene.register_model_change_callback(_rebuild_color_mode_lists)

    # ------------------------------------------------------------------
    # Navigation controllers
    # ------------------------------------------------------------------

    @ctrl.set("go_to_halo")
    def on_go_to_halo():
        try:
            idx = int(state.nav_halo_idx)
            d = float(state.nav_halo_distance)
            scene.camera.go_to_halo(idx, d)
            # Always engage focus on Go (user can toggle it off afterwards)
            pos = scene.camera._halo_index.position_of(idx)
            scene.set_focus_sphere(
                (float(pos[0]), float(pos[1]), float(pos[2])), d
            )
            state.focus_active = True
            state.isolate_active = False
        except Exception:
            pass
        _push()

    def _go_to_galaxy_at_radius(radius: float) -> None:
        try:
            state.nav_gal_last_radius = radius
            state.sel_zoom = int(radius)
            center = scene.camera.go_to_galaxy(int(state.nav_gal_idx), radius)
            if center != (0.0, 0.0, 0.0):
                scene.set_focus_sphere(center, radius)
                state.focus_active = True
                state.isolate_active = False
        except Exception:
            pass
        _push()

    @ctrl.set("go_to_galaxy_1")
    def on_go_to_galaxy_1():
        _go_to_galaxy_at_radius(3.0)  # 3 Mpc/h

    @ctrl.set("go_to_galaxy_3")
    def on_go_to_galaxy_3():
        _go_to_galaxy_at_radius(5.0)  # 5 Mpc/h

    @ctrl.set("go_to_galaxy_5")
    def on_go_to_galaxy_5():
        _go_to_galaxy_at_radius(10.0)  # 10 Mpc/h

    # Go / Enter always use the default 10 Mpc/h; the 3 / 5 / 10 buttons are
    # one-off zooms that don't change it.
    _GALAXY_GO_RADIUS = 10.0

    @ctrl.set("go_to_galaxy_enter")
    def on_go_to_galaxy_enter():
        # In HD of a group, Go flies to that member and keeps HD on.
        if _hd_go_to_member():
            return
        # In HD of one galaxy (Galaxy context), another galaxy selected:
        # HD rebuilds for it, rather than flying to empty space.
        if bool(state.hd_active) and _hd_retarget():
            return
        on_go_frame()

    @ctrl.set("clear_indicator")
    def on_clear_indicator():
        scene.camera._clear_indicator()
        scene.camera._clear_member_indicators()
        state.galinfo_show = False
        state.galinfo_items = []
        state.groupinfo_show = False
        state.groupinfo_items = []
        state.flush()
        _push()

    # Keyboard fly movement (WASD / arrow keys). A held key is pressed/
    # released via the hidden cam-press-*/cam-release-* buttons; a single
    # server loop flies every currently-held direction each frame, paced
    # like the mouse (MOTION_FPS) and moving by the time that passed, so
    # the speed is the same on any machine.  on_cam_release cancels the
    # task, which stops at the pacer's wait: no step after the key is up.
    _held_dirs: set[str] = set()
    _fly_task: list = [None]
    _FLY_SPEED = 0.24  # of the view distance per second (as before)

    async def _fly_loop():
        from visage.scene.camera_motion import MOTION_FPS, FramePacer

        pacer = FramePacer(MOTION_FPS)
        last = time.perf_counter() - 1.0 / MOTION_FPS
        try:
            while _held_dirs:
                now = time.perf_counter()
                step = _FLY_SPEED * min(now - last, 0.1)
                last = now
                for d in list(_held_dirs):
                    scene.camera.fly(d, step_frac=step)
                scene.plotter.renderer.ResetCameraClippingRange()
                _push()
                await pacer.wait()
        except asyncio.CancelledError:
            pass
        finally:
            _fly_task[0] = None

    @ctrl.set("cam_press")
    def on_cam_press(direction=None, **_):
        if not direction:
            return
        _held_dirs.add(str(direction))
        t = _fly_task[0]
        if t is None or t.done() or t.cancelled():
            _fly_task[0] = asyncio.ensure_future(_fly_loop())

    @ctrl.set("cam_release")
    def on_cam_release(direction=None, **_):
        _held_dirs.discard(str(direction))
        if not _held_dirs:
            # Cancel mid-sleep immediately — don't wait for the tick to finish.
            t = _fly_task[0]
            if t and not t.done():
                t.cancel()
            _push()  # confirm final stopped position to the client

    @ctrl.set("go_to_env_halo")
    def on_go_to_env_halo():
        """Fly to the chosen halo and snap nav_gal_idx to the FOF central there."""
        try:
            hidx = int(state.nav_halo_idx)
            d = float(state.nav_halo_distance)
        except (TypeError, ValueError):
            return
        halos, galaxies = scene.active_model.loader.get(scene.current_snap)
        if hidx < 0 or hidx >= halos.count:
            return  # invalid halo index — silently bail
        try:
            halo_pos = scene.camera._halo_index.position_of(hidx)
        except Exception:
            return
        scene.camera.go_to_halo(hidx, d)
        # Resolve to nearest galaxy so Group Info / Highlight Members work
        import numpy as np

        if galaxies.count > 0:
            off = scene.active_model.offset
            d2 = np.sum(
                ((galaxies.positions + off) - np.array(halo_pos)) ** 2, axis=1
            )
            state.nav_gal_idx = int(np.argmin(d2))
        # Always engage focus on Go in the Environment tab
        scene.set_focus_sphere(
            (float(halo_pos[0]), float(halo_pos[1]), float(halo_pos[2])), d
        )
        state.focus_active = True
        state.isolate_active = False
        state.flush()
        _push()

    # ------------------------------------------------------------------
    # Export catalogue
    # ------------------------------------------------------------------

    state.export_dialog_show = False
    # lightcone|filters|target|group|coords|box  ("lightcone" only offered in
    # Lightcone Mode; default to it there so export works out of the box).
    state.export_scope = "lightcone" if scene.is_lightcone else "filters"
    state.export_scope_items = [
        {
            "title": "Whole lightcone" if scene.is_lightcone else "Whole box",
            "value": "lightcone" if scene.is_lightcone else "box",
        },
        {"title": "Current filters", "value": "filters"},
        {"title": "Selected galaxy", "value": "target"},
        {"title": "Its group", "value": "group"},
        {"title": "Region", "value": "region"},
    ]
    state.export_shape = "sphere"  # the region's shape (Regions tab values)
    state.export_snaps = "current"  # current | range
    state.export_snap_lo = 0
    state.export_snap_hi = 0
    state.export_count = ""
    state.export_format = "csv"  # csv|hdf5|fits|txt
    state.export_compress = "on"  # HDF5: gzip, as SAGE26's CompressOutputOn
    state.export_filename = ""  # optional custom stem
    state.export_status = ""  # last result path or error
    state.export_busy = False

    def _resolve_export_indices(scope: str, snap=None) -> tuple:  # noqa: F821
        """Return (gal_indices_into_snapshot, scope_bounds_dict) at `snap`
        (default: the current one; the selected galaxy is followed there by
        its GalaxyIndex)."""
        import numpy as np

        here = scene.current_snap
        snap = here if snap is None else int(snap)
        _, galaxies = scene.active_model.loader.get(snap)
        if galaxies.count == 0:
            raise ValueError("No galaxies loaded.")

        if scope in ("target", "group") and state.nav_gal_idx is None:
            raise ValueError("Select a galaxy first (double-click it).")
        if scope in ("target", "group") and snap != here:
            gid = ctrl.sel_galaxy() if hasattr(ctrl, "sel_galaxy") else None
            gid = ctrl.sel_followed(gid, snap) if gid is not None else None
            hit = (
                np.flatnonzero(galaxies.galaxy_id == gid)
                if gid is not None
                else []
            )
            if not len(hit):
                return np.zeros(0, np.int64), {"note": "not in this snapshot"}
            sel_row = int(hit[0])
        else:
            sel_row = (
                int(state.nav_gal_idx) if state.nav_gal_idx is not None else -1
            )

        if scope in ("lightcone", "box"):
            return (
                np.arange(galaxies.count, dtype=np.int64),
                {"lightcone": "all galaxies in the cone"},
            )

        if scope == "target":
            idx = sel_row
            if idx < 0 or idx >= galaxies.count:
                raise ValueError(f"Target index {idx} out of range.")
            pos = galaxies.positions[idx]
            bounds = {
                "galaxy_index_in_snapshot": idx,
                "position_x_Mpch": np.format_float_positional(
                    float(pos[0]), unique=True, trim="-"
                ),
                "position_y_Mpch": np.format_float_positional(
                    float(pos[1]), unique=True, trim="-"
                ),
                "position_z_Mpch": np.format_float_positional(
                    float(pos[2]), unique=True, trim="-"
                ),
            }
            return np.array([idx], dtype=np.int64), bounds

        if scope == "group":
            from visage.utils.group_info import member_indices

            idx = sel_row
            members = member_indices(galaxies, idx)
            if len(members) == 0:
                raise ValueError("No group members found for target galaxy.")
            central_pos = galaxies.positions[idx]
            bounds = {
                "central_galaxy_index_in_snapshot": idx,
                "n_members": len(members),
                "central_position_x_Mpch": np.format_float_positional(
                    float(central_pos[0]), unique=True, trim="-"
                ),
                "central_position_y_Mpch": np.format_float_positional(
                    float(central_pos[1]), unique=True, trim="-"
                ),
                "central_position_z_Mpch": np.format_float_positional(
                    float(central_pos[2]), unique=True, trim="-"
                ),
            }
            return members.astype(np.int64), bounds

        if scope == "region":
            region = ctrl.region_of(str(state.export_shape))
            if region is None:
                raise ValueError("Fill in the region on the Regions tab.")
            pos = galaxies.positions + scene.active_model.offset
            found = np.flatnonzero(scene.region_mask(region, galaxies, pos))
            return found.astype(np.int64), {
                f"region_{k}": str(v) for k, v in region.items()
            }

        # default: "filters" — the Filters tab's settings
        if snap == here:
            fmask = scene.galaxy_layer._filter_mask
        else:
            fmask = galaxy_mask(
                galaxies, scene.active_model.fields_available, state
            )
        if fmask is None:
            gal_indices = np.arange(galaxies.count, dtype=np.int64)
        else:
            gal_indices = np.where(fmask)[0].astype(np.int64)
        if len(gal_indices) == 0:
            raise ValueError("Filter mask excludes all galaxies.")
        bounds = {"filter_description": "Active galaxy filter tab settings"}
        return gal_indices, bounds

    def _export_snaps() -> list:
        if scene.is_lightcone or str(state.export_snaps) != "range":
            return [scene.current_snap]
        lo, hi = sorted((int(state.export_snap_lo), int(state.export_snap_hi)))
        n = scene._snap_table.count
        return list(range(max(lo, 0), min(hi, n - 1) + 1))

    @state.change(
        "export_scope",
        "export_shape",
        "export_snaps",
        "export_snap_lo",
        "export_snap_hi",
        "export_dialog_show",
        "nav_gal_idx",
    )
    def _export_count(**_):
        if not state.export_dialog_show:
            return
        snaps = _export_snaps()
        try:
            n = len(_resolve_export_indices(str(state.export_scope))[0])
        except Exception as exc:
            state.export_count = str(exc)
            return
        word = "galaxy" if n == 1 else "galaxies"
        state.export_count = (
            f"{n:,} {word}"
            if len(snaps) == 1
            else f"{n:,} {word} here · {len(snaps)} snapshots "
            f"({snaps[0]}-{snaps[-1]}), one file each"
        )

    @state.change("export_dialog_show")
    def _export_open(export_dialog_show=False, **_):
        if export_dialog_show and not scene.is_lightcone:
            if not state.export_snap_hi:
                state.export_snap_lo = state.export_snap_hi = (
                    scene.current_snap
                )
            state.export_z = [
                {
                    "title": f"{s} · z = {scene._snap_table.snap_to_z(s):.2f}",
                    "value": s,
                }
                for s in range(scene._snap_table.count)
            ]

    _SCOPE_LABELS = {
        "box": "Whole box",
        "lightcone": "Whole Lightcone",
        "filters": "Current Filters",
        "target": "Selected Galaxy",
        "group": "Group Members",
        "region": "Active region",
    }

    @ctrl.set("do_export")
    async def on_do_export():
        import asyncio, datetime, functools, pathlib

        scope = str(state.export_scope)
        fmt = str(state.export_format)
        stem = str(state.export_filename or "").strip()
        state.export_busy = True
        state.export_status = "Exporting…"
        state.flush()

        try:
            snaps = _export_snaps()
            cfg = scene.primary.cfg
            snap_tbl = scene.primary.snap_table
            # A lightcone is a flat file (no Snap_N group); read its top-level
            # columns — which also include the synthetic-photometry mags —
            # straight from the cone source file rather than a SAGE snapshot.
            is_lc = scene.is_lightcone
            if is_lc:
                hdf5_path = getattr(scene.active_model, "path", cfg.hdf5_path)
            else:
                hdf5_path = cfg.hdf5_path
            out_dir = pathlib.Path.cwd() / "sage_outputs" / "catalogues"
            if not stem:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                stem = f"catalogue_{scope}_{ts}"
            if len(snaps) > 1:
                out_dir = out_dir / stem
            exts = {
                "csv": ".csv",
                "hdf5": ".h5",
                "fits": ".fits",
                "txt": ".txt",
            }
            from visage.utils.catalogue import write_catalogue

            total, files, last = 0, 0, None
            for k, snap_num in enumerate(snaps):
                if len(snaps) > 1:
                    state.export_status = f"Exporting snapshot {snap_num} ({k + 1}/{len(snaps)})…"
                    state.flush()
                gal_indices, scope_bounds = _resolve_export_indices(
                    scope, snap_num
                )
                if not len(gal_indices):
                    continue
                _, galaxies = scene.active_model.loader.get(snap_num)
                sage_idx = galaxies.sage_indices[gal_indices]
                snap_lbl = (
                    snap_tbl.label(snap_num)
                    if not is_lc
                    else str(getattr(state, "snap_label", ""))
                )
                name = (
                    stem if len(snaps) == 1 else f"{stem}_snap{snap_num:03d}"
                )
                out_path = out_dir / f"{name}{exts.get(fmt, '.csv')}"
                loop = asyncio.get_event_loop()
                head = (
                    f"Snapshot {snap_num} ({k + 1}/{len(snaps)}): "
                    if len(snaps) > 1
                    else ""
                )

                def _progress(done, n, head=head, loop=loop):
                    # (from the export's thread: hand it to the server's)
                    def show():
                        state.export_status = (
                            f"{head}Exporting {done:,} of {n:,} galaxies…"
                        )
                        state.flush()

                    loop.call_soon_threadsafe(show)

                last = await loop.run_in_executor(
                    None,
                    functools.partial(
                        write_catalogue,
                        progress=_progress,
                        hdf5_path=hdf5_path,
                        snap_num=snap_num,
                        snap_label=snap_lbl,
                        sage_indices=sage_idx,
                        out_path=out_path,
                        fmt=fmt,
                        compress=str(state.export_compress) != "off",
                        hubble_h=cfg.hubble_h,
                        scope_label=_SCOPE_LABELS.get(scope, scope),
                        scope_bounds=scope_bounds,
                        cfg=cfg,
                        snap_table=snap_tbl,
                        flat=is_lc,
                    ),
                )
                total += len(sage_idx)
                files += 1
            if not files:
                raise ValueError("No galaxies to export.")
            state.export_status = (
                f"✓ {total:,} galaxies → {last}"
                if files == 1
                else f"✓ {total:,} galaxies in {files} files → {out_dir}"
            )
        except Exception as exc:
            state.export_status = f"Error: {exc}"

        state.export_busy = False
        state.flush()

    # Cache the last-highlighted set so re-toggling re-shows the SAME
    # positions even if the snapshot or nav_gal_idx have drifted in between.
    _highlight_cache: dict = {
        "positions": None,
        "regimes": None,
        "gidx": -1,
        "snap": -1,
        "central_idx": -1,
        "box_name": None,
    }

    @ctrl.set("highlight_group_members")
    def on_highlight_group_members():
        """Toggle: first click highlights members, second click clears them."""
        cam = scene.camera

        # Toggle off — but keep the cache so a third click reproduces the same
        # set of positions.
        if cam.has_member_indicators:
            cam._clear_member_indicators()
            _push()
            return

        import numpy as np
        from visage.utils.group_info import member_indices

        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            return

        cur_snap = scene.current_snap
        cur_box = scene.active_box_name
        cached = (
            _highlight_cache["positions"] is not None
            and _highlight_cache["gidx"] == gidx
            and _highlight_cache["snap"] == cur_snap
            and _highlight_cache["box_name"] == cur_box
        )
        active = scene.active_model
        off = active.offset
        _, galaxies = active.loader.get(cur_snap)
        if not cached:
            if gidx < 0 or gidx >= galaxies.count:
                return
            members = member_indices(galaxies, gidx)
            if len(members) == 0:
                return
            # Find the FOF central (type 0); fall back to first member
            member_types = galaxies.gal_type[members]
            central_mask = member_types == 0
            central_idx = (
                int(members[np.argmax(central_mask)])
                if central_mask.any()
                else int(members[0])
            )
            # others excludes only the selected galaxy (central stays in for regime colouring)
            others = members[members != gidx]
            # Store world-space positions so indicators land on the correct box
            positions = (galaxies.positions[others] + off).copy()
            has_regime = scene.active_model.fields_available.get(
                "cgm_regime", False
            )
            regimes = (
                galaxies.cgm_regime[others].copy() if has_regime else None
            )
            _highlight_cache["positions"] = positions
            _highlight_cache["regimes"] = regimes
            _highlight_cache["gidx"] = gidx
            _highlight_cache["snap"] = cur_snap
            _highlight_cache["central_idx"] = central_idx
            _highlight_cache["box_name"] = cur_box

        central_idx = _highlight_cache["central_idx"]
        # Draw all members (including central) with regime colours
        cam._add_member_indicators(
            _highlight_cache["positions"],
            _highlight_cache["regimes"],
        )
        # Paint the central marker on top of its regime dot
        if 0 <= central_idx < galaxies.count and central_idx != gidx:
            cam._add_group_central_indicator(
                galaxies.positions[central_idx] + off
            )
        # Selected galaxy: central colour if it IS the central, else regime
        if 0 <= gidx < galaxies.count:
            if gidx == central_idx:
                cam._add_selected_indicator(
                    galaxies.positions[gidx] + off,
                    color=cam._CENTRAL_COLOR,
                )
            else:
                has_regime = scene.active_model.fields_available.get(
                    "cgm_regime", False
                )
                regime = int(galaxies.cgm_regime[gidx]) if has_regime else None
                cam._add_selected_indicator(
                    galaxies.positions[gidx] + off, regime
                )
        _push()

    _recording = recording.build(
        server,
        scene,
        state=state,
        DILUTION=DILUTION,
        full_frame=full_frame,
        _full_detail=_full_detail,
        ctrl=ctrl,
        _scan_library=lambda: _scan_library(),  # the Console's, below
    )
    _get_session_dir = _recording["_get_session_dir"]
    _safe_label = _recording["_safe_label"]
    _regions.setup(server, scene, _push)

    @state.change("panel_open")
    def on_panel_open(panel_open, **_):
        scene.camera.set_panel(bool(panel_open))
        _push()

    @state.change("sel_title")
    def on_new_selection(**_):
        state.sel_zoom = 0

    @ctrl.set("reset_camera")
    def on_reset():
        """Back to how the app opened (the snapshot aside): out of HD and
        Isolate, nothing selected or filtered, the usual layers and colours,
        and the whole run in frame."""
        _hd_cancel()
        _stop_hd()
        _stop_sparkles()
        _clear_draw_widgets()
        state.sel_zoom = 0
        ctrl.region_clear()
        ctrl.sel_reset()
        scene.camera._clear_member_indicators()
        on_reset_filters()
        state.hd_gas = False
        state.update(_view_defaults)
        state.flush()
        scene.camera._clear_indicator()
        if scene.is_lightcone:
            # A lightcone isn't a cube at the origin — frame its actual
            # bounds (CameraController.reset() already does this correctly).
            scene.camera.reset()
        else:
            regions = [(0.0, 0.0, 0.0, scene.primary.box_size)]
            for name in scene._adjacent_order:
                m = scene._models.get(name)
                if m is not None:
                    off = m.offset
                    regions.append(
                        (
                            float(off[0]),
                            float(off[1]),
                            float(off[2]),
                            m.box_size,
                        )
                    )
            scene.camera.focus_on_boxes(regions)
        scene.clear_focus()
        state.focus_active = False
        state.isolate_active = False
        # Recompute clipping planes so all geometry is visible without
        # the user having to zoom/move to trigger an automatic update.
        scene.plotter.renderer.ResetCameraClippingRange()
        _push()

    @ctrl.set("center_camera")
    def on_center_camera():
        # Flying back to the box centre leaves an isolated object behind,
        # so drop the isolate mask (and its stars) on the way out.
        if bool(state.isolate_active):
            scene.clear_focus()
            state.isolate_active = False
        if scene.is_lightcone:
            # No box centre in a lightcone — stand at the observer (origin)
            # and look outward along the cone.
            scene.camera.go_to_lightcone_observer()
            _push()
            return
        active = scene.active_model
        off = tuple(float(v) for v in active.offset)
        scene.camera.go_to_box_center(offset=off, box_size=active.box_size)
        _push()

    _console = console.build(
        server,
        scene,
        state=state,
        ctrl=ctrl,
        _push=_push,
        _resolve_export_indices=_resolve_export_indices,
    )
    _scan_library = _console["_scan_library"]
    on_library_open = _console["on_library_open"]
    _LIBRARY_DIR = _console["_LIBRARY_DIR"]
    _consoles_data = _console["_consoles_data"]
    _python_shim_dir = _console["_python_shim_dir"]
    _PTYSession = _console["_PTYSession"]
    _start_pty_reader = _console["_start_pty_reader"]
    on_console_submit = _console["on_console_submit"]
    on_console_switch = _console["on_console_switch"]
    on_console_close = _console["on_console_close"]
    on_library_delete = _console["on_library_delete"]
    # ── Mock survey image (Photometry tab, lightcones with photometry) ──
    from visage.sed import mock_image as _mock

    _lc_present = set(
        getattr(getattr(scene.active_model, "_lc", None), "present_fields", ())
        or ()
    )
    state.mock_surveys = [
        {"title": _mock.SURVEYS[k].label, "value": k}
        for k in _mock.available_surveys(_lc_present)
    ]
    state.mock_survey = (
        state.mock_surveys[0]["value"] if state.mock_surveys else None
    )
    state.mock_fields = []
    state.mock_field = None
    state.mock_noisy = True
    state.mock_patch = False
    state.mock_subtract_sky = True
    state.mock_stars = False
    state.mock_ics = False
    state.mock_ics_ok = "ics_mag_obs_sdss_r" in _lc_present
    state.mock_format = "png"
    state.mock_has_depth = True
    state.mock_backgrounds = []
    state.mock_background = None
    state.phot_view = "photometry"
    state.mock_busy = False
    state.mock_centre = ""

    @state.change("mock_survey")
    def _on_mock_survey(mock_survey=None, **_):
        if not mock_survey or mock_survey not in _mock.SURVEYS:
            state.mock_fields = []
            return
        sizes = _mock.field_sizes(mock_survey)
        state.mock_fields = [
            {"title": f"{f:g}′ × {f:g}′", "value": f} for f in sizes
        ]
        if state.mock_field not in sizes:
            state.mock_field = 5 if 5 in sizes else sizes[len(sizes) // 2]
        state.mock_has_depth = bool(_mock.SURVEYS[mock_survey].depth)
        path = getattr(scene.active_model, "path", None)
        state.mock_backgrounds = (
            _mock.background_cones(path, mock_survey) if path else []
        )
        if state.mock_background not in [
            c["value"] for c in state.mock_backgrounds
        ]:
            state.mock_background = None

    @state.change("nav_gal_idx")
    def _on_mock_centre(nav_gal_idx=None, **_):
        if nav_gal_idx is None:
            state.mock_centre = "the brightest galaxy in the cone"
            return
        from visage.utils.group_info import galaxy_label

        model = scene.active_model
        _, gal = model.loader.get(model.current_snap)
        state.mock_centre = f"Galaxy {galaxy_label(gal, int(nav_gal_idx))}"

    _on_mock_survey(state.mock_survey)
    _on_mock_centre(None)

    async def _make_mock(survey, field_am) -> None:
        model = scene.active_model
        path = getattr(model, "path", None)
        if path is None or survey not in _mock.SURVEYS:
            return
        _, gal = model.loader.get(model.current_snap)
        patch = bool(state.mock_patch)
        row = None
        if state.nav_gal_idx is not None and not patch:
            row = int(gal.sage_indices[int(state.nav_gal_idx)])
        noisy = bool(state.mock_noisy) and bool(_mock.SURVEYS[survey].depth)
        background = state.mock_background
        subtract_sky = bool(state.mock_subtract_sky)
        stars = bool(state.mock_stars)
        ics = bool(state.mock_ics) and bool(state.mock_ics_ok)
        fmt = state.mock_format
        seed = int(time.time()) if patch else 0  # a new patch each time
        state.mock_busy = True
        state.flush()
        loop = asyncio.get_running_loop()
        try:
            img = await loop.run_in_executor(
                None,
                lambda: _mock.make_mock_image(
                    path,
                    survey,
                    field_am,
                    centre_row=row,
                    noisy=noisy,
                    seed=seed,
                    background=background,
                    patch=patch,
                    subtract_sky=subtract_sky,
                    stars=stars,
                    ics=ics,
                ),
            )
            import datetime

            sess = _get_session_dir()
            stem = f"mock_{survey}_{datetime.datetime.now():%H%M%S}"
            out = sess / f"{stem}.{'jpg' if fmt == 'jpeg' else fmt}"
            out.write_bytes(img.image_bytes(fmt))
            shown = out
            if fmt == "pdf":  # the library can't show a PDF
                shown = sess / f"{stem}.png"
                shown.write_bytes(img.image_bytes("png"))
            await loop.run_in_executor(
                None, img.write_fits, sess / f"{stem}.fits"
            )
            on_library_open(str(shown))
            state.library_files = _scan_library()
        except Exception as exc:
            state.notice_text = f"Couldn't make the image: {exc!s}"
            state.notice_color = "error"
            state.notice_show = True
        finally:
            state.mock_busy = False
            state.flush()

    @ctrl.set("create_mock_image")
    async def on_create_mock_image():
        survey = state.mock_survey
        if state.mock_busy or survey not in _mock.SURVEYS:
            return
        await _make_mock(survey, float(state.mock_field or 5))

    # ── Survey catalogues (Photometry tab) ──
    # The galaxies a real survey would select from this cone, with Petrosian
    # and fibre photometry (visage.sed.survey).
    from visage.sed import groups as _groups
    from visage.sed import survey as _survey

    _sv_keys = _survey.available(_lc_present)
    state.survey_items = [
        {"title": _survey.SELECTIONS[k].label, "value": k} for k in _sv_keys
    ]
    state.survey_key = _sv_keys[0] if _sv_keys else None
    state.survey_format = "fits"
    state.survey_busy = False
    state.survey_note = ""

    # The radial discs of the selected galaxy, as plots.
    def _rotation_in_file() -> bool:
        """The run's rotation curves, which only 2D fields hold."""
        from visage.io.sage_files import open_snapshot

        model = scene.active_model
        path = getattr(scene._cfg, "hdf5_path", None)
        lc = getattr(model, "_lc", None)
        if lc is not None:
            return any(f.lower() == "discvcirc" for f in lc.present_fields)
        if not path:
            return False
        with open_snapshot(path, model.current_snap) as group:
            return group is not None and "DiscVcirc" in group

    def _refresh_disc_tools() -> None:
        """Offer these only for a run with the toggles that make them."""
        model = scene.active_model
        lc = getattr(model, "_lc", None)
        fields = set(lc.present_fields if lc is not None else ()) | {
            f["key"] for f in getattr(model, "extra_fields", []) or []
        }
        state.radial_ok = "StellarDiscScaleRadius" in fields
        state.dust_glow_ok = "ColdDust" in fields
        state.disc_shapes_ok = state.radial_ok
        state.rotation_ok = state.radial_ok and _rotation_in_file()
        state.dust_glow = state.dust_glow and state.dust_glow_ok
        state.disc_shapes = state.disc_shapes and state.disc_shapes_ok

    _refresh_disc_tools()
    scene.register_model_change_callback(_refresh_disc_tools)

    def _disc_plot(kind: str) -> None:
        from visage.io import family_binary as fb
        from visage.utils.group_info import galaxy_label

        model = scene.active_model
        if state.nav_gal_idx is None:
            return
        _, gal = model.loader.get(model.current_snap)
        idx = int(state.nav_gal_idx)
        label = galaxy_label(gal, idx)
        prof = fb.radial_profiles(
            gal.source_path,
            int(gal.snap_num),
            int(gal.sage_indices[idx]),
            float(scene._cfg.hubble_h),
        )
        out = _get_session_dir() / f"{kind}_{_safe_label(label)}.png"
        draw = fb.plot_profile if kind == "radial" else fb.plot_rotation
        out.write_bytes(draw(prof, label, dark=bool(state.plot_dark)))
        on_library_open(str(out))
        state.library_files = _scan_library()

    @ctrl.set("radial_profile")
    def on_radial_profile():
        _disc_plot("radial")

    @ctrl.set("rotation_view")
    def on_rotation_view():
        _disc_plot("rotation")

    @ctrl.set("export_survey")
    async def on_export_survey():
        key = state.survey_key
        path = getattr(scene.active_model, "path", None)
        if state.survey_busy or key is None or path is None:
            return
        fmt = state.survey_format
        state.survey_busy = True
        state.survey_note = ""
        state.flush()

        def build():
            import datetime

            cat = _survey.catalogue(path, key)
            cat = _groups.add_groups(
                cat,
                _survey.SELECTIONS[key].limit,
                _survey.hubble_h(path),
            )
            found = _groups.bijective(
                cat["group"][~cat["fibre_collided"]],
                cat["halo"][~cat["fibre_collided"]],
                5,
            )
            stem = f"survey_{key}_{datetime.datetime.now():%H%M%S}"
            out = _get_session_dir() / f"{stem}.{fmt}"
            if fmt == "fits":
                _survey.write_fits(cat, out, key)
            else:
                _survey.write_csv(cat, out)
            return out, _survey.summary(cat, path, key) | found

        try:
            loop = asyncio.get_running_loop()
            out, n = await loop.run_in_executor(None, build)
            state.survey_note = (
                f"{_survey.SELECTIONS[key].label} ("
                f"{_survey.SELECTIONS[key].ref}): {n['n']:,} galaxies, "
                f"{n['density']:.1f} per deg², median z = {n['z']:.3f}, "
                f"r50 = {n['r50']:.1f}″, fibre − Petrosian = "
                f"{n['fibre']:.2f} mag. This cone stops at z = "
                f"{n['zmax']:.2f}, so a deeper survey's counts are a lower "
                f"limit. Groups of 5 or more: {n['n_groups']} found against "
                f"{n['n_haloes']} true haloes, purity {n['purity']:.0%}, "
                f"completeness {n['completeness']:.0%}. Saved {out.name}."
            )
            state.library_files = _scan_library()
        except Exception as exc:
            state.survey_note = f"Couldn't make the catalogue: {exc!s}"
        finally:
            state.survey_busy = False
            state.flush()

    # Fibre spectra take minutes: a process of their own
    # (visage.sed.spectroscopy), which procs stops with ViSAGE.
    _fibre = {"proc": None, "cancelled": False}

    @ctrl.set("make_fibre_spectra")
    def on_make_fibre_spectra():
        asyncio.ensure_future(_make_fibre_spectra())

    def _fibre_percent(log) -> int:
        """The run's last "PROGRESS n" line."""
        try:
            lines = log.read_text().splitlines()
        except OSError:
            return 0
        for line in reversed(lines):
            if line.startswith("PROGRESS "):
                return int(line.split()[1])
        return 0

    async def _make_fibre_spectra():
        import datetime
        import subprocess
        import sys

        path = getattr(scene.active_model, "path", None)
        if state.spec_busy or path is None:
            return
        sess = _get_session_dir()
        stem = f"spectra_sdss_main_{datetime.datetime.now():%H%M%S}"
        out, log = sess / f"{stem}.fits", sess / f"{stem}.log"
        with open(log, "w") as handle:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-W",
                    "ignore",
                    "-m",
                    "visage.sed.spectroscopy",
                    "--input",
                    str(path),
                    "--survey",
                    "sdss_main",
                    "--output",
                    str(out),
                ],
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        _procs.track(proc)
        _fibre.update(proc=proc, cancelled=False)
        state.spec_busy = True
        state.spec_title = "Making fibre spectra"
        state.spec_progress = "SDSS Main sample, in a process of its own…"
        state.spec_percent = 0
        state.flush()
        while proc.poll() is None:
            await asyncio.sleep(1.0)
            state.spec_percent = _fibre_percent(log)
            state.flush()
        _procs.untrack(proc)
        if _fibre["cancelled"]:
            out.unlink(missing_ok=True)
            log.unlink(missing_ok=True)
        elif proc.returncode == 0:
            log.unlink(missing_ok=True)
            state.library_files = _scan_library()
        else:
            state.notice_text = f"Couldn't make the spectra: see {log.name}."
            state.notice_color = "error"
            state.notice_show = True
        _fibre["proc"] = None
        state.spec_busy = False
        state.flush()

    # ── Spectrum of the selected galaxy (Photometry tab) ──
    # Made as the cone's photometry was (visage.sed.spectrum); the plot
    # and its table go to sage_library/spectra/.
    from visage.sed.photometry import has_spectra as _has_spectra

    def _box_sed_path():
        """A box's first model file, if its run has SAGE26's SED files."""
        from visage.io.sage_files import sed_file

        cfg = getattr(scene.active_model, "cfg", None)
        p = getattr(cfg, "hdf5_path", None)
        if scene.is_lightcone or not p:
            return None
        return p if sed_file(p) is not None else None

    _lc_obj = getattr(scene.active_model, "_lc", None)
    if scene.is_lightcone:
        state.spec_ok = bool(
            _lc_obj is not None
            and getattr(_lc_obj, "source_path", None)
            and _has_spectra(_lc_obj.source_path)
        )
    else:
        from visage.sed.spectrum import has_box_spectra

        _bp = _box_sed_path()
        state.spec_ok = bool(
            _bp and has_box_spectra(_bp, scene.active_model.current_snap)
        )
    state.spec_busy = False
    # The build card: what is happening and how far.
    state.spec_title = ""
    state.spec_progress = ""
    state.spec_percent = 0
    # Spectra are made in their own process (visage.sed.spectrum.
    # SpectrumWorker), so this server stays free.
    # Seconds a step takes: the first in a fresh worker also starts Python
    # (both measured as they go).
    _spec_run = {"worker": None, "job": None, "first_s": 4.0, "build_s": 0.5}

    def _stop_spec_worker() -> None:
        if _spec_run["worker"] is not None:
            _spec_run["worker"].stop()

    _procs.add_cleanup(_stop_spec_worker)

    @ctrl.set("create_spectrum")
    def on_create_spectrum():
        # A task of its own: trame handles a browser's next message only
        # once an awaited handler returns, so Cancel would wait for the
        # whole build.
        asyncio.ensure_future(_create_spectrum())

    async def _create_spectrum():
        import datetime
        import time

        model = scene.active_model
        box = not scene.is_lightcone
        path = _box_sed_path() if box else getattr(model, "path", None)
        if state.spec_busy or path is None or state.nav_gal_idx is None:
            return
        from visage.sed import spectrum as _spec
        from visage.utils.group_info import galaxy_label

        _, gal = model.loader.get(model.current_snap)
        idx = int(state.nav_gal_idx)
        row = int(gal.sage_indices[idx])
        label = galaxy_label(gal, idx)
        out = _LIBRARY_DIR / "spectra"
        out.mkdir(parents=True, exist_ok=True)
        stem = (
            f"spectrum_{_safe_label(label)}_"
            f"{datetime.datetime.now():%Y%m%d_%H%M%S}"
        )
        png, csv = out / f"{stem}.png", out / f"{stem}.csv"
        worker = _spec_run["worker"]
        if worker is None:
            worker = _spec_run["worker"] = _spec.SpectrumWorker()
        fresh = not worker.alive()
        cold = fresh  # a fresh worker: Python still starting
        jid = worker.submit(
            path,
            row,
            label,
            png,
            csv,
            dark=bool(state.plot_dark),
            snap=int(gal.snap_num) if box else None,
        )
        _spec_run["job"] = jid
        state.spec_busy = True
        state.spec_title = f"Building spectrum of Galaxy {label}"
        state.spec_progress = (
            "Starting the spectrum worker…" if fresh else "Reading the galaxy…"
        )
        state.spec_percent = 0
        state.flush()

        # The bar: 0-5% reading, 5-90% the metallicity nodes (each by the
        # clock against the time a grid takes to build, until it reports
        # done -- at once when already built), 90-100% drawing.
        t0 = time.monotonic()
        t_node = None
        nodes_done, nodes_total = 0, 2
        stage = "start"
        shown = 0.0
        result = error = None
        try:
            while True:
                if _spec_run["job"] != jid:
                    return  # cancelled
                for msg in worker.poll():
                    if msg[1] != jid:
                        continue
                    kind = msg[0]
                    if kind == "stage":
                        stage = msg[2]
                        if stage == "synthesis":
                            t_node = time.monotonic()
                    elif kind == "node":
                        nodes_done, nodes_total, took = msg[2], msg[3], msg[4]
                        _spec_run["first_s" if cold else "build_s"] = took
                        cold = False
                        t_node = time.monotonic()
                    elif kind == "done":
                        result = msg[2]
                    elif kind == "error":
                        error = msg[2]
                if result is not None or error is not None:
                    break
                if not worker.alive():
                    error = "the spectrum worker stopped unexpectedly"
                    break
                if stage == "start":
                    frac = 0.05 * min((time.monotonic() - t0) / 8.0, 0.9)
                elif stage == "synthesis":
                    expect = _spec_run["first_s" if cold else "build_s"]
                    within = min(
                        (time.monotonic() - (t_node or t0)) / expect, 0.95
                    )
                    frac = 0.05 + 0.85 * (
                        (nodes_done + within) / max(nodes_total, 1)
                    )
                    k = min(nodes_done + 1, nodes_total)
                    state.spec_progress = (
                        "Reading its light (SAGE26's Mentari spectrum): "
                        f"step {k} of {nodes_total}"
                        if nodes_done < nodes_total
                        else "Observing it…"
                    )
                else:
                    frac = 0.92
                    state.spec_progress = "Drawing the spectrum…"
                shown = max(shown, min(frac, 0.97))
                state.spec_percent = int(100 * shown)
                state.flush()
                await asyncio.sleep(0.25)
            if error is not None:
                raise RuntimeError(error)
            state.spec_percent = 100
            on_library_open(str(png))
            state.library_files = _scan_library()
        except Exception as exc:
            state.notice_text = f"Couldn't make the spectrum: {exc!s}"
            state.notice_color = "error"
            state.notice_show = True
        finally:
            if _spec_run["job"] == jid:
                _spec_run["job"] = None
                state.spec_busy = False
                state.flush()

    # (a trigger: its card's button, in app.py, is built before this)
    @server.trigger("spectrum_cancel")
    @ctrl.set("spectrum_cancel")
    def on_spectrum_cancel():
        """Stop the build (the worker goes, and the grids it built)."""
        if _fibre["proc"] is not None:
            _fibre["cancelled"] = True
            _procs.stop_group(_fibre["proc"])
            return
        if _spec_run["job"] is None:
            return
        _spec_run["job"] = None
        if _spec_run["worker"] is not None:
            _spec_run["worker"].stop()
        state.spec_busy = False
        state.flush()

    @ctrl.set("library_rename")
    def on_library_rename(path: str, new_name: str):
        new_name = str(new_name).strip()
        if not new_name:
            return
        p = _pathlib.Path(path)
        if not p.is_file():
            return
        # Keep the original extension if the user didn't type one.
        if "." not in new_name:
            new_name += p.suffix
        dest = p.parent / new_name
        if dest.exists():
            return
        try:
            p.rename(dest)
        except OSError:
            return
        state.library_files = _scan_library()
        state.flush()

    # Populate the file list at startup
    state.library_files = _scan_library()

    # PTY state-change handlers — JS writes to hidden <input v-model="...">
    # elements and dispatches native 'input' events so Vue's reactivity carries
    # the update to the server.  This is more reliable than window.trame.set()
    # (local only) or window.trame.trigger() (broken in external JS on Trame 3).

    def _ensure_pty(cid: int) -> None:
        d = _consoles_data.get(cid)
        if d is None:
            return
        if d.get("pty") is None or not d["pty"].is_alive():
            # Put ViSAGE's own interpreter (and pip) first on PATH so the
            # Console's python/python3/pip carry all of ViSAGE's packages.
            env = dict(_os.environ)
            _prepend = _os.pathsep.join(
                p
                for p in (
                    _python_shim_dir(),
                    _os.path.dirname(_sys.executable),
                    # Windows keeps pip.exe & co. in Scripts\ beside python.
                    (
                        _os.path.join(
                            _os.path.dirname(_sys.executable), "Scripts"
                        )
                        if _sys.platform == "win32"
                        else None
                    ),
                )
                if p
            )
            if _prepend:
                env["PATH"] = _prepend + _os.pathsep + env.get("PATH", "")
            d["pty"] = _PTYSession(cwd=_os.getcwd(), env=env)
            _start_pty_reader(cid, d["pty"])
            # A login shell re-sources the user's profile, which can push our
            # dirs back down PATH; re-assert them as the shell's first input
            # (queued before any typing, runs after profile init).
            # PowerShell keeps the PATH it was started with.
            if _prepend and _sys.platform != "win32":
                try:
                    d["pty"].write(
                        (
                            'export PATH="'
                            + _prepend
                            + ':$PATH"; hash -r 2>/dev/null; clear\n'
                        ).encode()
                    )
                except Exception:
                    pass

    @state.change("pty_ensure_seq")
    def on_pty_ensure(pty_ensure_seq, **_):
        if not pty_ensure_seq:
            return
        try:
            cid = int(state.console_active_id or 1)
        except (ValueError, TypeError):
            cid = 1
        _ensure_pty(cid)

    @state.change("pty_input_raw")
    def on_pty_input(pty_input_raw, **_):
        # Format: "seq:cid:b64data"
        if not pty_input_raw or ":" not in str(pty_input_raw):
            return
        try:
            raw = str(pty_input_raw)
            first = raw.index(":")
            second = raw.index(":", first + 1)
            cid = int(raw[first + 1 : second])
            b64 = raw[second + 1 :]
        except (ValueError, IndexError):
            return
        d = _consoles_data.get(cid)
        if d is None:
            return
        _ensure_pty(cid)
        try:
            d["pty"].write(_base64.b64decode(b64))
        except Exception:
            pass

    # Triggers — Enter / per-row buttons fire these from Vue templates.
    server.trigger("console_submit_trigger")(on_console_submit)
    server.trigger("console_switch_trigger")(on_console_switch)
    server.trigger("console_close_trigger")(on_console_close)
    server.trigger("library_rename_trigger")(on_library_rename)
    server.trigger("library_delete_trigger")(on_library_delete)

    @ctrl.set("highlight_galaxy")
    def on_highlight_galaxy():
        """Toggle white-border + regime-coloured splat on the selected galaxy."""
        cam = scene.camera
        if cam.has_member_indicators:
            cam._clear_member_indicators()
            _push()
            return
        try:
            gidx = int(state.nav_gal_idx)
        except (TypeError, ValueError):
            return
        _, galaxies = scene.active_model.loader.get(scene.current_snap)
        if gidx < 0 or gidx >= galaxies.count:
            return
        off = scene.active_model.offset
        cam._add_selected_indicator(
            galaxies.positions[gidx] + off, color="limegreen"
        )
        _push()

    @ctrl.set("toggle_focus")
    def on_toggle_focus():
        currently_on = bool(state.focus_active)
        if currently_on:
            # Turning OFF — always just clears focus, regardless of tab.
            _clear_draw_widgets()
            state.focus_active = False
            state.isolate_active = False
            scene.clear_focus()
            _push()
            return

        # Turning ON — engage focus appropriate to the active tab so the
        # button behaves naturally wherever the user is in the UI.
        tab = state.nav_active_tab
        halos, galaxies = scene.active_model.loader.get(scene.current_snap)

        halo_context = (
            str(state.sel_kind) == "halo" if state.has("sel_kind") else False
        )
        if (
            tab != "coords"
            and halo_context
            and isinstance(state.nav_halo_idx, int)
        ):
            # Around the selected halo, at the halo standoff.
            try:
                hidx = int(state.nav_halo_idx)
                d = float(state.nav_halo_distance)
                if 0 <= hidx < halos.count:
                    h = halos.positions[hidx] + scene.active_model.offset
                    scene.set_focus_sphere(
                        (float(h[0]), float(h[1]), float(h[2])), d
                    )
                    state.focus_active = True
                    state.isolate_active = False
            except Exception:
                pass
        elif tab != "coords" and isinstance(state.nav_gal_idx, int):
            try:
                idx = int(state.nav_gal_idx)
                radius = float(state.nav_gal_last_radius)
                if 0 <= idx < galaxies.count:
                    # World coordinates (a side-by-side box is offset).
                    g = galaxies.positions[idx] + scene.active_model.offset
                    scene.set_focus_sphere(
                        (float(g[0]), float(g[1]), float(g[2])), radius
                    )
                    state.focus_active = True
                    state.isolate_active = False
            except Exception:
                pass
        elif tab == "coords":
            ctrl.region_show()
        else:
            # Other tabs (Structure, Filters, Record, Console, Library) —
            # re-apply whatever focus region was last set, if any.
            if scene._focus_region is not None:
                scene._apply_focus_masks(halos.positions, galaxies.positions)
                state.focus_active = True
                state.isolate_active = False

        _push()

    _hd_panel = hd_panel.build(
        server,
        scene,
        _push=_push,
        state=state,
        ctrl=ctrl,
        _GALAXY_GO_RADIUS=_GALAXY_GO_RADIUS,
        _clear_draw_widgets=_clear_draw_widgets,
    )
    _hd_go_to_member = _hd_panel["_hd_go_to_member"]
    _hd_retarget = _hd_panel["_hd_retarget"]
    on_go_frame = _hd_panel["on_go_frame"]
    _hd_cancel = _hd_panel["_hd_cancel"]
    _stop_hd = _hd_panel["_stop_hd"]
    _stop_sparkles = _hd_panel["_stop_sparkles"]
    # ------------------------------------------------------------------
    # UI helper
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    with v3.VSheet(
        color="#000000",
        style="height:100%;color:#e2e8f0;",
    ):
        # Hidden fly-movement triggers — clicked by the keyboard handler in
        # visage.js (WASD / arrow keys). Kept in the DOM at all times so
        # getElementById always resolves regardless of the active tab.
        with html.Div(style="display:none;"):
            for _dir in ("forward", "back", "left", "right", "up", "down"):
                v3.VBtn(
                    "",
                    id=f"cam-press-{_dir}",
                    click=(server.controller.cam_press, f"['{_dir}']"),
                )
                v3.VBtn(
                    "",
                    id=f"cam-release-{_dir}",
                    click=(server.controller.cam_release, f"['{_dir}']"),
                )
            v3.VBtn("", id="hd-escape", click=ctrl.hd_escape)

        # ── Icon rail: each tab, and a click on the open one closes it ──
        _phot = (
            [("Photometry", "photometry")]
            if scene.is_lightcone or _box_sed_path() is not None
            else []
        )
        _track = (
            []
            if scene.is_lightcone
            else [("Track", "track", "mdi-map-marker-path")]
        )
        with html.Div(classes="sage-rail"):
            for label, value, icon in (
                ("Structure", "layers", "mdi-layers-outline"),
                ("Filters", "filters", "mdi-filter-outline"),
                *(p + ("mdi-palette-outline",) for p in _phot),
                ("Regions", "coords", "mdi-selection-drag"),
                ("Record", "record", "mdi-record-circle-outline"),
                ("Console", "console", "mdi-console"),
                ("Library", "library", "mdi-folder-outline"),
                ("Plotting", "plotting", "mdi-chart-line"),
                *_track,
            ):
                with html.Button(
                    classes=(
                        f"{{'sage-rail-on': panel_open && "
                        f"nav_active_tab === '{value}'}}",
                    ),
                    click=(
                        f"panel_open = !(panel_open && nav_active_tab === "
                        f"'{value}'); nav_active_tab = '{value}'"
                    ),
                    title=label,
                ):
                    html.I(classes=f"mdi {icon}")
                    html.Span(label)
            # The view: Focus also works from a region, and an active
            # Isolate must stay clickable to turn it off.
            html.Div(classes="sage-rail-gap")
            for label, tip, icon, click, on, off in (
                (
                    "Go",
                    "Fly to the selected galaxy or halo",
                    "mdi-rocket-launch-outline",
                    ctrl.sel_go,
                    "false",
                    "!sel_active",
                ),
                (
                    "Info",
                    "The selected galaxy's card",
                    "mdi-information-outline",
                    ctrl.sel_toggle_card,
                    "sel_show",
                    "!sel_active",
                ),
                (
                    "Focus",
                    "Focus: hide everything outside the target",
                    "mdi-target",
                    ctrl.toggle_focus,
                    "focus_active",
                    "false",
                ),
                (
                    "Isolate",
                    "Isolate the selected galaxy or halo",
                    "mdi-magnify",
                    ctrl.toggle_isolate,
                    "isolate_active",
                    "(!sel_active || track_busy || track_ready)"
                    " && !isolate_active",
                ),
                (
                    "Observer" if scene.is_lightcone else "Box Centre",
                    (
                        "Place camera at the observer"
                        if scene.is_lightcone
                        else "Place camera at box centre"
                    ),
                    "mdi-image-filter-center-focus",
                    ctrl.center_camera,
                    "false",
                    "false",
                ),
            ):
                with html.Button(
                    classes=(f"{{'sage-rail-on': {on}}}",),
                    click=click,
                    disabled=(off,),
                    title=tip,
                ):
                    html.I(classes=f"mdi {icon}")
                    html.Span(label)

        # ── Tab content — fills remaining panel height; scrolls vertically
        # if a tab's content is taller than the available space so that
        # nothing is ever cut off on small screens.
        with v3.VSheet(
            v_show=("panel_open",),
            color="transparent",
            classes="sage-panel",
            style=(
                "overflow-y:auto;overflow-x:hidden;padding:12px 14px;"
                "display:flex;flex-direction:column;"
            ),
        ):
            # A grip to move the panel (visage.js); double-click puts it
            # back by the rail.
            html.Div(
                html.Span(classes="mdi mdi-drag-horizontal"),
                classes="sage-panel-grip",
                title="Drag to move the panel (double-click: back by the rail)",
            )
            # Layers
            with v3.VSheet(
                color="transparent",
                v_show=("nav_active_tab === 'layers'",),
            ):
                # About this run: what made it, and any disagreement.
                with html.Div(
                    v_show=("prov_lines.length || prov_warnings.length",),
                ):
                    with html.Div(
                        classes="sage-head-toggle",
                        click="prov_open = !prov_open",
                        style="cursor:pointer;",
                    ):
                        html.Div(
                            "ABOUT THIS RUN",
                            style=(
                                "font-size:0.95rem;font-weight:700;"
                                "letter-spacing:0.08em;color:#06b6d4;"
                                "padding:6px 0 8px;display:block;"
                            ),
                        )
                        v3.VIcon(
                            "mdi-chevron-down",
                            v_show=("!prov_open",),
                            color="#06b6d4",
                            size="small",
                        )
                        v3.VIcon(
                            "mdi-chevron-up",
                            v_show=("prov_open",),
                            color="#06b6d4",
                            size="small",
                        )
                    with html.Div(
                        v_show=("prov_open",),
                        style="font-size:0.7rem;line-height:1.4;padding:0 0 8px;",
                    ):
                        html.Div(
                            "{{ w }}",
                            v_for=("w in prov_warnings",),
                            key=("w",),
                            style="color:#f59e0b;padding:0 0 4px;",
                        )
                        html.Div(
                            "{{ line }}",
                            v_for=("line in prov_lines",),
                            key=("line",),
                            style="color:#d1d5db;padding:0 0 3px;",
                        )
                with html.Div(classes="sage-head-toggle"):
                    html.Div(
                        "DARK MATTER HALOES",
                        style=(
                            "font-size:0.95rem;font-weight:700;letter-spacing:0.08em;"
                            "color:#c084fc;padding:6px 0 8px;display:block;"
                        ),
                    )
                    v3.VCheckbox(
                        v_model=("halos_visible",),
                        color="#c084fc",
                        hide_details=True,
                        density="compact",
                        classes="sage-show-hide",
                    )
                with v3.VSheet(color="transparent", style=_FIELD):
                    v3.VSelect(
                        v_model=("halo_color_mode",),
                        items=("halo_color_modes",),
                        label="Colour by",
                        classes="sage-right sage-sel-halo",
                        hide_details=True,
                        variant="outlined",
                        color="#c084fc",
                        density="compact",
                        menu_props=("{contentClass: 'sage-menu'}",),
                    )
                with v3.VSheet(
                    color="transparent",
                    style=_FIELD + "display:flex;align-items:center;gap:6px;",
                ):
                    v3.VSelect(
                        v_model=("halo_colormap",),
                        items=(_CMAPS,),
                        label="Colormap",
                        classes="sage-right sage-sel-halo",
                        hide_details=True,
                        variant="outlined",
                        color="#c084fc",
                        density="compact",
                        disabled=("halo_color_mode === 'mvir'",),
                        style="flex:1;min-width:0;",
                        menu_props=("{contentClass: 'sage-menu'}",),
                    )
                    v3.VCheckbox(
                        v_model=("halo_cmap_reverse",),
                        label="Reverse",
                        hide_details=True,
                        density="compact",
                        color="#c084fc",
                        disabled=("halo_color_mode === 'mvir'",),
                        classes="sage-inline-toggle",
                        style="flex:0 0 auto;",
                    )
                with v3.VSheet(
                    color="transparent", style="padding:4px 0 8px;"
                ):
                    with v3.VSheet(
                        color="transparent",
                        style="display:flex;align-items:center;gap:4px;",
                    ):
                        v3.VLabel(
                            "{{ halo_cbar_min }}",
                            style="font-size:0.6rem;color:#a3adbb;white-space:nowrap;flex-shrink:0;",
                        )
                        v3.VSheet(
                            style=("halo_cbar_style",), color="transparent"
                        )
                        v3.VLabel(
                            "{{ halo_cbar_max }}",
                            style="font-size:0.6rem;color:#a3adbb;white-space:nowrap;flex-shrink:0;",
                        )

                v3.VDivider(style="margin:14px 0;")

                with html.Div(classes="sage-head-toggle"):
                    v3.VLabel(
                        "GALAXIES",
                        style=(
                            "font-size:0.95rem;font-weight:700;letter-spacing:0.08em;"
                            "color:#FFD700;padding:6px 0 8px;display:block;"
                        ),
                    )
                    v3.VCheckbox(
                        v_model=("galaxies_visible",),
                        color="#FFD700",
                        hide_details=True,
                        density="compact",
                        classes="sage-show-hide",
                    )
                with v3.VSheet(
                    v_show=("dust_glow_ok",),
                    color="transparent",
                    style=_TICK,
                ):
                    v3.VCheckbox(
                        v_model=("dust_glow",),
                        label="Dusty",
                        classes="sage-dusty sage-show-hide",
                        color="#FFD700",
                        hide_details=True,
                        density="compact",
                    )
                with v3.VSheet(
                    v_show=("disc_shapes_ok",),
                    color="transparent",
                    style=_TICK,
                ):
                    v3.VCheckbox(
                        v_model=("disc_shapes",),
                        label="Dark 'n Dusty",
                        classes="sage-dark-dusty sage-show-hide",
                        color="#FFD700",
                        hide_details=True,
                        density="compact",
                    )
                with v3.VSheet(
                    v_show=("dilute_ok",),
                    color="transparent",
                    style=_TICK,
                    title=(
                        "Big boxes: draw every galaxy and halo near the "
                        "camera and a thinner sample further away, each "
                        "kept one enlarged to stand for the rest, as many "
                        "as keep the view smooth on this machine. The "
                        "sample follows the camera when the view comes to "
                        "rest. Screenshots, recordings, plots and exports "
                        "always use every galaxy."
                    ),
                ):
                    v3.VCheckbox(
                        v_model=("dilute",),
                        label="Draw a sample",
                        classes="sage-show-hide",
                        color="#FFD700",
                        hide_details=True,
                        density="compact",
                    )
                    html.Div(
                        "{{ dilute_note }}",
                        v_show=("dilute && dilute_note",),
                        style="font-size:11px;opacity:0.7;margin-left:32px;",
                    )
                    html.Div(
                        "Frames are slow: try Draw a sample",
                        v_show=("dilute_hint && !dilute",),
                        style="font-size:11px;color:#FFD700;margin-left:32px;",
                    )
                with v3.VSheet(
                    color="transparent", style=_FIELD + "margin-top:10px;"
                ):
                    v3.VSelect(
                        v_model=("galaxy_color_mode",),
                        items=("galaxy_color_modes",),
                        label="Colour by",
                        classes="sage-right sage-sel-gal",
                        hide_details=True,
                        variant="outlined",
                        color="#FFD700",
                        density="compact",
                        menu_props=("{contentClass: 'sage-menu'}",),
                    )
                with v3.VSheet(
                    color="transparent",
                    style=_FIELD + "display:flex;align-items:center;gap:6px;",
                ):
                    v3.VSelect(
                        v_model=("galaxy_colormap",),
                        items=(_CMAPS,),
                        label="Colormap",
                        classes="sage-right sage-sel-gal",
                        hide_details=True,
                        variant="outlined",
                        color="#FFD700",
                        density="compact",
                        # Structure mode is the bare composition (no outer
                        # property halo) — the colormap doesn't apply.
                        # Type is fixed at coolwarm. For every other mode
                        # the colormap drives the outermost layer that sits
                        # around the envelope.
                        disabled=(
                            "galaxy_color_mode === 'structure' || "
                            "galaxy_color_mode === 'type'",
                        ),
                        style="flex:1;min-width:0;",
                        menu_props=("{contentClass: 'sage-menu'}",),
                    )
                    v3.VCheckbox(
                        v_model=("galaxy_cmap_reverse",),
                        label="Reverse",
                        hide_details=True,
                        density="compact",
                        color="#FFD700",
                        disabled=(
                            "galaxy_color_mode === 'structure' || "
                            "galaxy_color_mode === 'type'",
                        ),
                        classes="sage-inline-toggle",
                        style="flex:0 0 auto;",
                    )
                with v3.VSheet(
                    color="transparent", style="padding:4px 0 8px;"
                ):
                    with v3.VSheet(
                        color="transparent",
                        style="display:flex;align-items:center;gap:4px;",
                    ):
                        v3.VLabel(
                            "{{ gal_cbar_min }}",
                            style="font-size:0.6rem;color:#a3adbb;white-space:nowrap;flex-shrink:0;",
                        )
                        v3.VSheet(
                            style=("gal_cbar_style",), color="transparent"
                        )
                        v3.VLabel(
                            "{{ gal_cbar_max }}",
                            style="font-size:0.6rem;color:#a3adbb;white-space:nowrap;flex-shrink:0;",
                        )

                # Which environments' galaxies to show.
                v3.VDivider(style="margin:26px 0 20px;")
                v3.VLabel(
                    "ENVIRONMENT",
                    style=(
                        "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
                        "color:#06b6d4;display:block;padding:4px 0 6px;"
                    ),
                )
                _ENV_CB_STYLE = (
                    "margin-top:-6px;margin-bottom:-8px;"
                    "--v-input-control-height:24px;"
                )
                v3.VCheckbox(
                    v_model=("env_show_field",),
                    label="Field",
                    hide_details=True,
                    density="compact",
                    color="cyan",
                    disabled=("!model_fields.central_mvir",),
                    style=_ENV_CB_STYLE,
                    classes="sage-show-hide",
                )
                v3.VCheckbox(
                    v_model=("env_show_pairs",),
                    label="Close pairs",
                    hide_details=True,
                    density="compact",
                    color="cyan",
                    disabled=("!model_fields.central_mvir",),
                    style=_ENV_CB_STYLE,
                    classes="sage-show-hide",
                )
                v3.VCheckbox(
                    v_model=("env_show_group",),
                    label="Groups",
                    hide_details=True,
                    density="compact",
                    color="cyan",
                    disabled=("!model_fields.central_mvir",),
                    style=_ENV_CB_STYLE,
                    classes="sage-show-hide",
                )
                v3.VCheckbox(
                    v_model=("env_show_cluster",),
                    label="Clusters",
                    hide_details=True,
                    density="compact",
                    color="cyan",
                    disabled=("!model_fields.central_mvir",),
                    style=_ENV_CB_STYLE,
                    classes="sage-show-hide",
                )

            # Regions
            with v3.VSheet(
                color="transparent",
                v_show=("nav_active_tab === 'coords'",),
            ):
                _regions.tab(ctrl)

            # Photometry (Lightcone Mode only). Its own
            # independent splat layer: a false-colour image built from the
            # ticked filter/M-L stack, shown on top of (or instead of) the
            # normal galaxies.
            with v3.VSheet(
                color="transparent",
                v_show=("nav_active_tab === 'photometry'",),
            ):
                v3.VLabel(
                    "SYNTHETIC PHOTOMETRY (SED)",
                    style=(
                        "font-size:0.95rem;font-weight:700;letter-spacing:0.08em;"
                        "color:#7FDBFF;padding:2px 0 8px;display:block;"
                    ),
                )
                # No photometry → just say so: SAGE26's spectra are there
                # but the cone wasn't observed, or SAGE26 made none.
                html.Div(
                    "This lightcone has SAGE26's spectra but hasn't been "
                    "observed: re-run the LightSAGE flow with photometry on.",
                    v_show=("is_lightcone && !has_sed_data && spec_ok",),
                    style="font-size:0.72rem;color:#9ca3af;line-height:1.4;",
                )
                html.Div(
                    "No photometry: its SAGE26 run made no spectra. Run "
                    "SAGE26 with MentariSEDOn 1 or 2 and MentariOutput 2.",
                    v_show=("is_lightcone && !has_sed_data && !spec_ok",),
                    style="font-size:0.72rem;color:#9ca3af;line-height:1.4;",
                )
                with v3.VBtnToggle(
                    v_model=("phot_view",),
                    mandatory=True,
                    v_show=("is_lightcone && has_sed_data",),
                    density="compact",
                    color="#7FDBFF",
                    style=(
                        "width:100%;height:auto;margin-bottom:8px;"
                        "display:flex;flex-wrap:wrap;"
                    ),
                ):
                    for label, value, basis in (
                        ("Photometry", "photometry", "100%"),
                        ("Image", "image", "50%"),
                        ("Survey", "survey", "50%"),
                    ):
                        v3.VBtn(
                            label,
                            value=value,
                            size="small",
                            variant="tonal",
                            style=f"flex:1 1 {basis};height:30px;",
                        )
                with html.Div(
                    v_show=(
                        "!is_lightcone || "
                        "(has_sed_data && phot_view === 'photometry')",
                    )
                ):
                    with html.Div(v_show=("is_lightcone",)):
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VCheckbox(
                                v_model=("photometry_visible",),
                                label="Visible",
                                color="#7FDBFF",
                                hide_details=True,
                                density="compact",
                                classes="sage-show-hide",
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSlider(
                                v_model=("photometry_opacity",),
                                label="Opacity",
                                min=0.0,
                                max=1.0,
                                step=0.01,
                                thumb_label=True,
                                color="#7FDBFF",
                                hide_details=True,
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            # Multi-select: ticking several filters stacks them
                            # into the composite. Ticks show the current stack.
                            v3.VSelect(
                                v_model=("sed_galaxy_bands",),
                                items=("sed_color_modes",),
                                label="Bands",
                                classes="sage-right",
                                multiple=True,
                                chips=True,
                                closable_chips=True,
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        # Legend: one swatch per ticked filter, in its own colour.
                        with v3.VSheet(
                            color="transparent",
                            style="padding:8px 0 0;display:flex;flex-wrap:wrap;gap:6px 12px;",
                            v_show=("sed_legend.length > 0",),
                        ):
                            with html.Div(
                                v_for=("s in sed_legend",),
                                key=("s.title",),
                                style="display:flex;align-items:center;gap:5px;",
                            ):
                                html.Div(
                                    style=(
                                        "'width:11px;height:11px;border-radius:2px;"
                                        "flex-shrink:0;background:' + s.color",
                                    )
                                )
                                html.Span(
                                    "{{ s.title }}",
                                    style="font-size:0.62rem;color:#a3adbb;white-space:nowrap;",
                                )

                    # Spectrum of the selected galaxy (visage.sed.spectrum).
                    v3.VDivider(style="margin:14px 0 8px;")
                    v3.VLabel(
                        "SPECTRUM",
                        style=(
                            "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
                            "color:#7FDBFF;display:block;padding:2px 0 4px;"
                        ),
                    )
                    html.Div(
                        "No spectra from SAGE26 here: run it with "
                        "MentariSEDOn 1 or 2 and MentariOutput 2.",
                        v_show=("!spec_ok",),
                        style="font-size:0.7rem;color:#9ca3af;line-height:1.4;",
                    )
                    with html.Div(v_show=("spec_ok",)):
                        html.Div(
                            "{{ nav_gal_idx === null ? 'Select a galaxy "
                            "first.' : 'For ' + mock_centre + '.' }}",
                            style="font-size:0.68rem;color:#a3adbb;padding:2px 0 8px;",
                        )
                        v3.VBtn(
                            "Make spectrum",
                            prepend_icon="mdi-chart-bell-curve",
                            block=True,
                            color="#7FDBFF",
                            variant="tonal",
                            loading=("spec_busy",),
                            disabled=("nav_gal_idx === null",),
                            click=ctrl.create_spectrum,
                            id="btn-spectrum",
                            classes="sage-main",
                        )

                with html.Div(
                    v_show=("has_sed_data && phot_view === 'survey'",)
                ):
                    v3.VLabel(
                        "SURVEY CATALOGUE",
                        style=(
                            "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
                            "color:#7FDBFF;display:block;padding:2px 0 4px;"
                        ),
                    )
                    html.Div(
                        "This cone has no disk and bulge magnitudes in a "
                        "survey's detection band.",
                        v_show=("!survey_items.length",),
                        style="font-size:0.7rem;color:#9ca3af;line-height:1.4;",
                    )
                    with html.Div(v_show=("survey_items.length",)):
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSelect(
                                v_model=("survey_key",),
                                items=("survey_items",),
                                label="Selection",
                                classes="sage-top-label",
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSelect(
                                v_model=("survey_format",),
                                items=("['fits', 'csv']",),
                                label="Catalogue format",
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        v3.VBtn(
                            "Export catalogue",
                            prepend_icon="mdi-table-arrow-down",
                            block=True,
                            color="#7FDBFF",
                            variant="tonal",
                            loading=("survey_busy",),
                            click=ctrl.export_survey,
                            id="btn-survey",
                            classes="sage-main",
                        )
                        html.Div(
                            "{{ survey_note }}",
                            v_show=("survey_note",),
                            style="font-size:0.66rem;color:#a3adbb;padding:8px 0 0;line-height:1.4;",
                        )
                        with html.Div(
                            v_show=("survey_key === 'sdss_main'",),
                            style="padding-top:10px;",
                        ):
                            v3.VBtn(
                                "Make fibre spectra",
                                prepend_icon="mdi-chart-bell-curve",
                                block=True,
                                color="#7FDBFF",
                                variant="tonal",
                                loading=("spec_busy",),
                                click=ctrl.make_fibre_spectra,
                                id="btn-fibre",
                                classes="sage-main",
                            )
                with html.Div(
                    v_show=("has_sed_data && phot_view === 'image'",)
                ):
                    # Mock survey image: the cone as a telescope would see
                    # it (visage.sed.mock_image).
                    v3.VLabel(
                        "MOCK IMAGE",
                        style=(
                            "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
                            "color:#7FDBFF;display:block;padding:2px 0 4px;"
                        ),
                    )
                    html.Div(
                        "This cone has none of the survey filters a mock "
                        "image needs (e.g. SDSS gri, 2MASS, WISE, GALEX).",
                        v_show=("!mock_surveys.length",),
                        style="font-size:0.7rem;color:#9ca3af;line-height:1.4;",
                    )
                    with html.Div(v_show=("mock_surveys.length",)):
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSelect(
                                v_model=("mock_survey",),
                                items=("mock_surveys",),
                                label="Survey",
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSelect(
                                v_model=("mock_field",),
                                items=("mock_fields",),
                                label="Field",
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VCheckbox(
                                v_model=("mock_noisy",),
                                label="Add sky noise",
                                disabled=("!mock_has_depth",),
                                color="#7FDBFF",
                                hide_details=True,
                                density="compact",
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSelect(
                                v_model=("mock_background",),
                                items=("mock_backgrounds",),
                                label="Background galaxies",
                                classes="sage-top-label",
                                placeholder="None",
                                persistent_placeholder=True,
                                clearable=True,
                                disabled=("!mock_backgrounds.length",),
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        for model, label in (
                            ("mock_patch", "Random patch of sky"),
                            ("mock_subtract_sky", "Subtract sky brightness"),
                            ("mock_stars", "Add real stars"),
                        ):
                            with v3.VSheet(color="transparent", style=_TICK):
                                v3.VCheckbox(
                                    v_model=(model,),
                                    label=label,
                                    color="#7FDBFF",
                                    hide_details=True,
                                    density="compact",
                                )
                        with v3.VSheet(
                            color="transparent",
                            style=_TICK,
                            v_show=("mock_ics_ok",),
                        ):
                            v3.VCheckbox(
                                v_model=("mock_ics",),
                                label="Add intracluster stars",
                                color="#7FDBFF",
                                hide_details=True,
                                density="compact",
                            )
                        with v3.VSheet(color="transparent", style=_FIELD):
                            v3.VSelect(
                                v_model=("mock_format",),
                                items=("['png', 'jpeg', 'pdf']",),
                                label="Image format",
                                hide_details=True,
                                variant="outlined",
                                color="#7FDBFF",
                                density="compact",
                                menu_props=("{contentClass: 'sage-menu'}",),
                            )
                        html.Div(
                            "Centred on {{ mock_patch ? "
                            "'a random patch of sky' : mock_centre }}.",
                            style="font-size:0.68rem;color:#a3adbb;padding:2px 0 8px;",
                        )
                        v3.VBtn(
                            "Create mock image",
                            prepend_icon="mdi-telescope",
                            block=True,
                            color="#7FDBFF",
                            variant="tonal",
                            loading=("mock_busy",),
                            click=ctrl.create_mock_image,
                            id="btn-mock-image",
                            classes="sage-main",
                        )

            # ── CONSOLE tab — multi-session REPL ────────────────────
            # Layout: heading + tab strip pinned to the top, history
            # absorbs all remaining vertical space, and a bottom-anchored
            # block carries the two text fields plus the 4 action
            # buttons. `margin-top:auto` on the bottom block guarantees
            # it sits flush against the panel's bottom edge.
            with html.Div(
                v_show=("nav_active_tab === 'console'",),
                style=(
                    "display:flex;flex-direction:column;"
                    "height:100%;min-height:0;width:100%;"
                ),
            ):
                # Heading + session tab strip on one line — saves a row
                # of vertical space and keeps the buttons clearly visible.
                # `min-height` and `padding` are generous so the small
                # buttons don't visually clip inside the flex column.
                with html.Div(
                    style=(
                        "display:flex;align-items:center;gap:6px;"
                        "padding:2px 0 6px;flex-shrink:0;flex-wrap:wrap;"
                    ),
                ):
                    html.Span(
                        "CONSOLE",
                        style=(
                            "font-size:0.85rem;font-weight:700;"
                            "letter-spacing:0.08em;color:#06b6d4;"
                            "margin-right:4px;"
                        ),
                    )
                    # Per-session buttons — render the title + close X
                    # as a single contiguous span so flex-wrap keeps
                    # them together instead of breaking mid-session.
                    with html.Span(
                        v_for=("c in consoles_list",),
                        key=("c.id",),
                        style=(
                            "display:inline-flex;align-items:center;gap:2px;"
                        ),
                    ):
                        v3.VBtn(
                            "{{ c.title }}",
                            size="x-small",
                            density="compact",
                            variant=(
                                "console_active_id === c.id ? 'flat' "
                                ": 'outlined'",
                            ),
                            color=(
                                "console_active_id === c.id ? 'cyan' "
                                ": '#6b7280'",
                            ),
                            click=(
                                "trigger('console_switch_trigger', [c.id])"
                            ),
                            style=(
                                "text-transform:none;font-size:0.62rem;"
                                "min-width:0;padding:0 8px;height:22px;"
                            ),
                        )
                        v3.VBtn(
                            icon="mdi-close",
                            size="x-small",
                            density="compact",
                            variant="text",
                            color="#6b7280",
                            v_show=("consoles_list.length > 1",),
                            click=("trigger('console_close_trigger', [c.id])"),
                            style="min-width:18px;padding:0;height:22px;",
                        )
                    v3.VBtn(
                        icon="mdi-plus",
                        size="x-small",
                        density="compact",
                        variant="outlined",
                        color="cyan",
                        click=ctrl.console_new,
                        title="New console",
                        style="min-width:24px;padding:0;height:22px;",
                    )
                    # Mode selector — terminal (>_) and SAGE command mode (cmd).
                    v3.VBtn(
                        ">_",
                        size="x-small",
                        density="compact",
                        variant=(
                            "console_mode === 'terminal' ? 'flat' : 'outlined'",
                        ),
                        color=(
                            "console_mode === 'terminal' ? 'cyan' : '#6b7280'",
                        ),
                        click=ctrl.console_mode_terminal,
                        title="Terminal",
                        style=(
                            "text-transform:none;font-size:0.62rem;"
                            "min-width:0;padding:0 6px;height:22px;"
                            "font-family:monospace;margin-left:4px;"
                        ),
                    )
                    v3.VBtn(
                        "SAGE",
                        size="x-small",
                        density="compact",
                        variant=(
                            "console_mode === 'command' ? 'flat' : 'outlined'",
                        ),
                        color=(
                            "console_mode === 'command' ? 'cyan' : '#6b7280'",
                        ),
                        click=ctrl.console_mode_sage,
                        title="SAGE command mode",
                        style=(
                            "text-transform:none;font-size:0.62rem;"
                            "min-width:0;padding:0 6px;height:22px;"
                            "font-family:monospace;"
                        ),
                    )

                # Hidden relay inputs — JS dispatches native input events to these
                # to push PTY state to the server.  window.trame.set() only
                # updates the local client store; the v-model binding here goes
                # through Vue's reactivity which is the only path that actually
                # reaches @state.change handlers on the server.
                html.Input(
                    id="sage-pty-input-relay",
                    v_model=("pty_input_raw",),
                    type="text",
                    style=(
                        "position:fixed;left:-9999px;"
                        "width:1px;height:1px;opacity:0;pointer-events:none;"
                    ),
                )
                html.Input(
                    id="sage-pty-ensure-relay",
                    v_model=("pty_ensure_seq",),
                    type="text",
                    style=(
                        "position:fixed;left:-9999px;"
                        "width:1px;height:1px;opacity:0;pointer-events:none;"
                    ),
                )

                # xterm.js terminal — shown in terminal mode.
                html.Div(
                    id=("'sage-pty-' + console_active_id",),
                    v_show=("console_mode === 'terminal'",),
                    style=(
                        "flex:1 1 0;min-height:0;"
                        "border:1px solid #1f2937;border-radius:4px;"
                        "overflow:hidden;"
                    ),
                )

                # Terminal action row — pop-out + close, only in terminal mode.
                with html.Div(
                    v_show=("console_mode === 'terminal'",),
                    style=(
                        "margin-top:6px;flex-shrink:0;"
                        "display:flex;gap:6px;align-items:center;"
                    ),
                ):
                    v3.VBtn(
                        "Pop-out",
                        variant="outlined",
                        color=("console_popout_show ? 'cyan' : '#6b7280'",),
                        density="compact",
                        prepend_icon="mdi-dock-window",
                        click=ctrl.console_toggle_popout,
                        style="flex:1 1 auto;",
                    )
                    v3.VBtn(
                        icon="mdi-close",
                        variant="text",
                        color="#ef4444",
                        density="compact",
                        click=ctrl.console_close_pty,
                        title="Close terminal",
                        classes="sage-close",
                    )

                # History — shown in SAGE command mode.
                with v3.VSheet(
                    color="#0a0a0f",
                    classes="sage-console-scroll",
                    v_show=("console_mode === 'command'",),
                    style=(
                        "flex:1 1 0;min-height:0;overflow-y:auto;"
                        "padding:6px 8px;border:1px solid #1f2937;"
                        "border-radius:4px;font-family:monospace;"
                        "font-size:0.7rem;line-height:1.4;"
                    ),
                ):
                    with html.Div(
                        v_for=("entry in console_history",),
                        key=("entry.id",),
                        style=(
                            "padding:2px 0 4px;"
                            "border-bottom:1px solid #1f2937;"
                        ),
                    ):
                        html.Div(
                            "{{ entry.cmd }}",
                            style=(
                                "color:cyan;white-space:pre-wrap;"
                                "font-family:monospace;"
                            ),
                        )
                        html.Div(
                            "{{ entry.out }}",
                            style="color:#9ca3af;white-space:pre-wrap;",
                        )

                # Bottom block — input field and action buttons (command mode only).
                with html.Div(
                    v_show=("console_mode === 'command'",),
                    style=(
                        "margin-top:6px;flex-shrink:0;"
                        "display:flex;flex-direction:column;gap:6px;"
                    ),
                ):
                    with html.Div(
                        raw_attrs=['data-enter-click="btn-console-run"'],
                    ):
                        v3.VTextField(
                            v_model=("console_input",),
                            label="Commands (type exit to return)",
                            hide_details=True,
                            variant="outlined",
                            bg_color="#1a1a2e",
                            density="compact",
                            keydown_enter=ctrl.console_submit,
                        )
                    with v3.VRow(no_gutters=True, style="gap:6px;"):
                        with v3.VCol(style="padding:0;"):
                            v3.VBtn(
                                "Run",
                                block=True,
                                color="cyan",
                                density="compact",
                                prepend_icon="mdi-play",
                                click=ctrl.console_submit,
                                id="btn-console-run",
                                classes="sage-main",
                            )
                        with v3.VCol(style="padding:0;"):
                            v3.VBtn(
                                "Clear",
                                block=True,
                                variant="outlined",
                                color="red",
                                density="compact",
                                prepend_icon="mdi-delete-sweep-outline",
                                click=ctrl.console_clear,
                                classes="sage-danger",
                            )
                    v3.VBtn(
                        "Pop-out",
                        block=True,
                        variant="outlined",
                        color=("console_popout_show ? 'cyan' : '#6b7280'",),
                        density="compact",
                        prepend_icon="mdi-dock-window",
                        click=ctrl.console_toggle_popout,
                    )

            plotting.tab(ctrl)
            if not scene.is_lightcone:
                tracking.tab(ctrl)

            # ── LIBRARY tab — browse stored media ──────────────
            with v3.VSheet(
                color="transparent",
                v_show=("nav_active_tab === 'library'",),
                style=(
                    "display:flex;flex-direction:column;"
                    "height:100%;min-height:0;width:100%;"
                ),
            ):
                v3.VLabel(
                    "MEDIA LIBRARY",
                    style=(
                        "font-size:0.95rem;font-weight:700;letter-spacing:0.08em;"
                        "color:#06b6d4;padding:4px 0 4px;display:block;"
                        "flex-shrink:0;"
                    ),
                )
                v3.VLabel(
                    "Screenshots and movies from sage_library/ and "
                    "sage_outputs/ in your working directory.  Double-click a row to open as a floating viewer.",
                    style=(
                        "font-size:0.6rem;color:#9ca3af;line-height:1.35;"
                        "display:block;padding:0 0 4px;flex-shrink:0;"
                    ),
                )
                # File list — flex-fills the available vertical space so the
                # black box runs the full height of the panel.
                with v3.VSheet(
                    color="#0a0a0f",
                    style=(
                        "flex:1 1 0;min-height:0;overflow-y:auto;"
                        "border:1px solid #1f2937;border-radius:4px;"
                        "margin-top:6px;"
                    ),
                ):
                    with html.Div():
                        with html.Template(
                            v_for=("entry in library_files",),
                            key=("entry.path",),
                        ):
                            # Folder header — primary grouping. Shown above
                            # the first file of each source folder.
                            with html.Div(
                                v_if=("entry.first_in_folder",),
                                style=(
                                    "display:flex;align-items:center;gap:4px;"
                                    "padding:8px 6px 4px;"
                                    "border-top:2px solid #475569;"
                                    "background:#111827;"
                                ),
                            ):
                                v3.VIcon(
                                    "mdi-folder-outline",
                                    color="#94a3b8",
                                    size="x-small",
                                    style="flex-shrink:0;",
                                )
                                html.Div(
                                    "{{ entry.folder }}",
                                    style=(
                                        "font-size:0.65rem;color:#cbd5e1;"
                                        "font-weight:700;letter-spacing:0.04em;"
                                        "white-space:nowrap;overflow:hidden;"
                                        "text-overflow:ellipsis;"
                                    ),
                                )
                            # Type sub-divider within a folder (types sorted,
                            # files alphabetical within each type).
                            html.Div(
                                "{{ entry.ext.toUpperCase() }}",
                                v_if=("entry.first_in_group",),
                                style=(
                                    "font-size:0.6rem;color:#22d3ee;"
                                    "letter-spacing:0.08em;font-weight:600;"
                                    "padding:4px 6px 2px 14px;"
                                    "background:#0d1117;"
                                ),
                            )
                            with html.Div(
                                style=(
                                    "display:flex;align-items:center;gap:6px;"
                                    "padding:4px 6px;"
                                    "border-bottom:1px solid #1f2937;"
                                    "cursor:pointer;"
                                ),
                            ):
                                v3.VIcon(
                                    icon=(
                                        "entry.kind === 'video' "
                                        "? 'mdi-movie-open-outline' "
                                        ": 'mdi-image-outline'",
                                    ),
                                    color="cyan",
                                    size="small",
                                    style="flex-shrink:0;",
                                )
                                with html.Div(
                                    style="flex:1;min-width:0;",
                                    dblclick=(
                                        server.controller.library_open,
                                        "[entry.path]",
                                    ),
                                ):
                                    html.Div(
                                        "{{ entry.name }}",
                                        style=(
                                            "font-size:0.72rem;color:#e5e7eb;"
                                            "white-space:nowrap;overflow:hidden;"
                                            "text-overflow:ellipsis;"
                                        ),
                                    )
                                    html.Div(
                                        "{{ entry.ext.toUpperCase() }}"
                                        " · {{ entry.size_kb }} KB",
                                        style="font-size:0.6rem;color:#6b7280;",
                                    )
                                v3.VBtn(
                                    icon="mdi-delete-outline",
                                    density="compact",
                                    size="x-small",
                                    color="red",
                                    variant="text",
                                    style="flex-shrink:0;",
                                    click=(
                                        server.controller.library_delete,
                                        "[entry.path]",
                                    ),
                                )
                # Bottom block — count + action buttons anchored to the
                # panel's bottom edge, mirroring the Console tab layout.
                with html.Div(
                    style=(
                        "margin-top:6px;flex-shrink:0;"
                        "display:flex;flex-direction:column;gap:6px;"
                    ),
                ):
                    v3.VLabel(
                        "{{ library_files.length }} file"
                        "{{ library_files.length === 1 ? '' : 's' }}",
                        style=(
                            "font-size:0.6rem;color:#6b7280;display:block;"
                        ),
                    )
                    with v3.VRow(no_gutters=True, style="gap:6px;"):
                        with v3.VCol(style="padding:0;"):
                            v3.VBtn(
                                "Refresh",
                                block=True,
                                color="cyan",
                                density="compact",
                                size="small",
                                prepend_icon="mdi-refresh",
                                click=ctrl.library_refresh,
                            )
                        with v3.VCol(style="padding:0;"):
                            v3.VBtn(
                                "Close all",
                                block=True,
                                variant="outlined",
                                color="red",
                                density="compact",
                                size="small",
                                prepend_icon="mdi-close-circle-outline",
                                click=ctrl.library_close,
                                classes="sage-danger",
                            )

            # ── FILTERS tab ────────────────────────────────────
            with v3.VSheet(
                color="transparent",
                v_show=("nav_active_tab === 'filters'",),
                style=(
                    "display:flex;flex-direction:column;height:100%;min-height:0;"
                    "position:relative;"
                ),
            ):
                # Reset, in the panel's top-right corner, sized as the
                # toolbar's close button (over the panel: nothing moves).
                with html.Div(
                    style=(
                        "position:absolute;top:0;right:0;z-index:2;"
                        "display:flex;flex-direction:column;align-items:center;"
                    ),
                ):
                    with v3.VBtn(
                        variant="text",
                        color="#ef4444",
                        density="compact",
                        title="Reset filters",
                        click=ctrl.reset_filters,
                        classes="sage-close",
                        style=(
                            "margin:0;min-width:0;width:28px;height:28px;"
                            "padding:0;border:1px solid rgba(239,68,68,0.6) "
                            "!important;border-radius:9px;color:#ef4444;"
                        ),
                    ):
                        v3.VIcon("mdi-restore", size=16, color="#ef4444")
                    html.Div(
                        "Reset",
                        style="font-size:0.6rem;line-height:1;color:#ef4444;"
                        "margin-top:2px;",
                    )
                _FSEC_HALO = (
                    "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
                    "flex-shrink:0;color:#c084fc;padding:2px 0 2px;display:block;"
                    "text-align:center;"
                )
                _FSEC_GAL = (
                    "font-size:0.85rem;font-weight:700;letter-spacing:0.06em;"
                    "flex-shrink:0;color:#FFD700;padding:2px 0 2px;display:block;"
                    "text-align:center;"
                )
                # ── The dials: one for haloes, one for galaxies ──
                # The dropdown picks the property; visage.js draws the
                # ring (where they sit, lit inside the limits) and its
                # handles set the filter.  Every filter set is a chip
                # below (a click shows it on its dial, × clears it).
                for _dside, _dlabel, _dsec in (
                    ("halo", "HALOES", _FSEC_HALO),
                    ("gal", "GALAXIES", _FSEC_GAL),
                ):
                    html.Div(_dlabel, style=_dsec)
                    with html.Div(id=f"dial-{_dside}", classes="sage-dial"):
                        v3.VSelect(
                            v_model=(f"dial_{_dside}",),
                            items=(f"dial_items.{_dside} || []",),
                            item_title="title",
                            item_value="key",
                            hide_details=True,
                            variant="plain",
                            density="compact",
                            classes="sage-dial-pick",
                            menu_icon="mdi-chevron-down",
                            menu_props=("{contentClass: 'sage-menu'}",),
                        )
                html.Div(id="dial-chips")

                v3.VDivider(style="margin:4px 0 2px;")

                # ── Galaxy type: three small menus ──
                with html.Div(style="padding-top:6px;"):
                    for _tvm, _tlab, _titems, _toff in (
                        (
                            "filter_gal_type",
                            "Type",
                            [
                                {"title": "All", "value": "both"},
                                {"title": "Centrals", "value": "central"},
                                {"title": "Satellites", "value": "satellite"},
                            ],
                            None,
                        ),
                        (
                            "filter_gal_ffb",
                            "FFB regime",
                            [
                                {"title": "Any", "value": "any"},
                                {"title": "FFB only", "value": "yes"},
                                {"title": "Non-FFB only", "value": "no"},
                            ],
                            "!model_fields.ffb_regime",
                        ),
                        (
                            "filter_gal_cgm",
                            "Gas regime",
                            [
                                {"title": "Any", "value": "any"},
                                {"title": "CGM", "value": "cold"},
                                {"title": "Hot atmosphere", "value": "hot"},
                            ],
                            "!model_fields.cgm_regime",
                        ),
                    ):
                        v3.VSelect(
                            v_model=(_tvm,),
                            label=_tlab,
                            items=(_titems,),
                            hide_details=True,
                            variant="outlined",
                            color="cyan",
                            density="compact",
                            disabled=(_toff,) if _toff else False,
                            classes="sage-right sage-sel-gal",
                            style=(
                                "--v-input-control-height:30px;"
                                "--v-field-font-size:0.8rem;margin-top:-8px;"
                            ),
                            menu_props=("{contentClass: 'sage-menu'}",),
                        )

                # Find: galaxies worth a look, by preset; a click selects.
                v3.VDivider(style="margin:8px 0 8px;")
                v3.VSelect(
                    v_model=("find_preset",),
                    # (Only the presets this model can answer.)
                    items=("find_items",),
                    # (Its own height: Vuetify's inputs grow to fill a
                    # column, which took the results' room.)
                    style="flex:0 0 auto;",
                    label="Find…",
                    clearable=True,
                    hide_details=True,
                    variant="outlined",
                    color="cyan",
                    density="compact",
                    menu_props=("{contentClass: 'sage-menu'}",),
                )
                with html.Div(
                    v_show=("find_preset === 'id'",),
                    style="display:flex;gap:6px;padding-top:6px;",
                ):
                    # (Text: a number box would round a long GalaxyIndex.)
                    with html.Div(
                        raw_attrs=['data-enter-click="btn-find-id"'],
                        style="flex:1;min-width:0;",
                    ):
                        v3.VTextField(
                            v_model=("find_id",),
                            label="Galaxy ID",
                            hide_details=True,
                            variant="outlined",
                            bg_color="#1a1a2e",
                            density="compact",
                        )
                    v3.VBtn(
                        "Go",
                        id="btn-find-id",
                        click=ctrl.find_id_go,
                        color="cyan",
                        density="compact",
                        style="height:40px;",
                        classes="sage-main",
                    )
                html.Div(
                    "{{ find_note }}",
                    v_show=("find_note",),
                    style="font-size:0.72rem;color:#9ca3af;padding:6px 2px;",
                )
                # (The rest of the panel's height, for as many as fit.)
                with html.Div(
                    v_show=("find_preset && find_preset !== 'id'",),
                    style="padding-top:4px;flex:1 1 0;min-height:60px;"
                    "overflow-y:auto;",
                ):
                    with html.Div(
                        v_for="r in find_results",
                        key="r.idx",
                        click=(ctrl.find_select, "[r.idx]"),
                        title=("r.text",),
                        style=(
                            "'font-size:0.74rem;padding:3px 6px;"
                            "white-space:nowrap;overflow:hidden;"
                            "text-overflow:ellipsis;"
                            "cursor:pointer;border-radius:4px;' + "
                            "(r.idx === nav_gal_idx ? "
                            "'background:rgba(34,211,238,0.18);"
                            "color:#22d3ee;' : 'color:#e2e8f0;')",
                        ),
                    ):
                        html.Span("{{ r.text }}")

            # ── RECORD tab ─────────────────────────────────────
            with v3.VSheet(
                color="transparent",
                v_show=("nav_active_tab === 'record'",),
                style="display:flex;flex-direction:column;flex:1;min-height:0;",
            ):
                with html.Div(style="flex:1;min-height:0;overflow-y:auto;"):
                    v3.VLabel(
                        "SCREENSHOT",
                        style=(
                            "font-size:0.95rem;font-weight:700;letter-spacing:0.08em;"
                            "color:#06b6d4;padding:6px 0 8px;display:block;"
                        ),
                    )
                    with html.Div(
                        raw_attrs=['data-enter-click="btn-take-screenshot"'],
                    ):
                        v3.VTextField(
                            v_model=("screenshot_label",),
                            label="File name (optional)",
                            hide_details=True,
                            variant="outlined",
                            bg_color="#1a1a2e",
                            density="compact",
                            style="padding-bottom:8px;",
                            keydown_enter=ctrl.take_screenshot,
                        )
                    html.Div("File format", classes="sage-file-head")
                    with html.Div(classes="sage-formats"):
                        for kind in SCREENSHOT_FORMATS:
                            v3.VCheckbox(
                                v_model=("screenshot_formats",),
                                value=kind,
                                label=kind.upper(),
                                density="compact",
                                hide_details=True,
                                color="cyan",
                            )
                    v3.VBtn(
                        "Take Screenshot",
                        block=True,
                        color="cyan",
                        density="compact",
                        prepend_icon="mdi-camera",
                        click=ctrl.take_screenshot,
                        id="btn-take-screenshot",
                        classes="sage-main",
                    )
                    v3.VLabel(
                        "Saved to sage_outputs/session_*/ in your working directory",
                        style="font-size:0.62rem;color:#6b7280;display:block;padding:6px 0 2px;",
                    )
                    v3.VLabel(
                        "{{ last_screenshot ? 'Last: ' + last_screenshot : '' }}",
                        style="font-size:0.6rem;color:#6b7280;display:block;word-break:break-all;",
                    )

                    v3.VDivider(style="margin:14px 0;")

                    v3.VLabel(
                        "RECORD MOVIE",
                        style=(
                            "font-size:0.95rem;font-weight:700;letter-spacing:0.08em;"
                            "color:#06b6d4;padding:6px 0 8px;display:block;"
                        ),
                    )
                    with html.Div(
                        raw_attrs=['data-enter-click="btn-start-recording"'],
                    ):
                        v3.VTextField(
                            v_model=("movie_label",),
                            label="File name (optional)",
                            hide_details=True,
                            variant="outlined",
                            bg_color="#1a1a2e",
                            density="compact",
                            style="padding-bottom:8px;",
                            keydown_enter=ctrl.start_recording,
                        )
                    # Whole window: the tab as it looks, panels and all
                    # (the browser records it, visage.js); View only: the
                    # 3D view, cropped to the part the panel leaves clear.
                    for model, items, label in (
                        ("movie_capture", _rec.CAPTURE_ITEMS, "Capture"),
                        ("movie_quality", _rec.QUALITY_ITEMS, "Quality"),
                    ):
                        v3.VSelect(
                            v_model=(model,),
                            label=label,
                            classes="sage-right sage-sel-cyan",
                            items=(items,),
                            disabled=("recording_active",),
                            hide_details=True,
                            variant="outlined",
                            color="cyan",
                            density="compact",
                            menu_props=("{contentClass: 'sage-menu'}",),
                        )
                    v3.VLabel(
                        "FPS (output)  {{ '— ' + movie_fps }}",
                        classes="sage-select-head",
                        style="font-size:0.6rem;color:#9ca3af;display:block;padding:4px 0 2px;",
                    )
                    v3.VSlider(
                        v_model=("movie_fps",),
                        min=1,
                        max=60,
                        step=1,
                        thumb_label=True,
                        color="cyan",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSelect(
                        v_model=("movie_resolution",),
                        v_show=("movie_capture === 'view'",),
                        label="Resolution",
                        classes="sage-right sage-sel-cyan",
                        items=(
                            [
                                {"title": "Native  (1×)", "value": "native"},
                                {"title": "High   (2× window)", "value": "hd"},
                                {
                                    "title": "Ultra  (4× window)",
                                    "value": "uhd",
                                },
                            ],
                        ),
                        hide_details=True,
                        variant="outlined",
                        color="cyan",
                        density="compact",
                        menu_props=("{contentClass: 'sage-menu'}",),
                    )
                    # Playback speed and rotation: a preset, or typed in
                    # (rotation in deg/s, negative anticlockwise).
                    for model, items, label, extra in (
                        ("play_speed", "speed_items", "Speed", {}),
                        (
                            "rotate_mode",
                            "rotate_items",
                            "Rotate",
                            dict(
                                disabled=(
                                    "box_strip_items && box_strip_items.length > 1",
                                ),
                                title="Rotation disabled in multi-box mode",
                            ),
                        ),
                    ):
                        v3.VCombobox(
                            v_model=(model,),
                            items=(items,),
                            item_title="title",
                            item_value="value",
                            return_object=False,
                            label=label,
                            # (A select's look: the panel styles v-select.)
                            classes="v-select sage-right sage-sel-cyan",
                            menu_icon="mdi-chevron-down",
                            hide_details=True,
                            variant="outlined",
                            color="cyan",
                            density="compact",
                            menu_props=("{contentClass: 'sage-menu'}",),
                            **extra,
                        )

                    html.Div("Output format", classes="sage-file-head")
                    with html.Div(classes="sage-formats"):
                        for kind, name in (
                            ("gif", "GIF"),
                            ("mov", "MOV"),
                            ("png", "PNG"),
                        ):
                            v3.VCheckbox(
                                v_model=("movie_formats",),
                                value=kind,
                                label=name,
                                density="compact",
                                hide_details=True,
                                color="cyan",
                            )
                    v3.VCheckbox(
                        v_model=("movie_loop",),
                        label="Loop GIF forever",
                        v_show=("movie_formats.includes('gif')",),
                        color="cyan",
                        density="compact",
                        hide_details=True,
                        style="padding-top:4px;",
                    )
                with html.Div(style="flex:none;padding-top:6px;"):
                    with v3.VRow(
                        no_gutters=True, style="gap:6px;padding-top:10px;"
                    ):
                        with v3.VCol(style="padding:0;"):
                            v3.VBtn(
                                "Start",
                                block=True,
                                color="red",
                                density="compact",
                                prepend_icon="mdi-record-circle-outline",
                                click=ctrl.start_recording,
                                disabled=("recording_active",),
                                id="btn-start-recording",
                                classes="sage-main",
                            )
                        with v3.VCol(style="padding:0;"):
                            v3.VBtn(
                                "Stop",
                                block=True,
                                color="#6b7280",
                                density="compact",
                                prepend_icon="mdi-stop",
                                click=ctrl.stop_recording,
                                disabled=("!recording_active",),
                                id="btn-stop-recording",
                                classes="sage-danger",
                            )

                    v3.VLabel(
                        "{{ !recording_active ? 'Idle' : movie_capture === 'window' "
                        "? '● Recording the window' "
                        ": '● Recording — ' + recording_frames + ' frames' }}",
                        style="font-size:0.6rem;color:#9ca3af;display:block;padding:10px 0 2px;",
                    )
                    v3.VLabel(
                        "{{ last_movie ? 'Last: ' + last_movie : '' }}",
                        style="font-size:0.6rem;color:#6b7280;display:block;word-break:break-all;padding:4px 0;",
                    )
