"""Launch Mode's setup and run screens (mixed into WizardController).

Setup: the key choices for each tool as big buttons (SAGE26: simulation
and physics; LightSAGE: model, sky and depth, surveys; SAGEswarm:
observations to match, effort, free parameters), with every value of the
file under All settings, grouped into sections.

Run: a progress dashboard read from each tool's own output (SAGE26's
progress bar, LightSAGE's stage lines and photometry steps, SAGEswarm's
particle counts and best score), with a live view of the science: the
model's stellar mass function against GAMA, the new lightcone, or the
calibration plots.
"""

from __future__ import annotations

import asyncio
import codecs
import os
import re
import time
from collections import deque
from pathlib import Path

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[()][A-Za-z0-9]")

# SAGE26 physics switches shown as big toggles (their .par comments are the
# descriptions).  AGNrecipeOn chooses a recipe (1-3), so "on" restores the
# recipe it had.
_PHYSICS = [
    ("SupernovaRecipeOn", "Supernova feedback"),
    ("AGNrecipeOn", "AGN feedback"),
    ("ReionizationOn", "Reionization"),
    ("DiskInstabilityOn", "Disk instabilities"),
    ("CGMrecipeOn", "CGM"),
    ("FIREmodeOn", "FIRE mode"),
    ("EnhancedStarFormationOn", "Burst star formation"),
    ("SaveFullSFH", "Full star-formation histories"),
    ("DarkSAGEMode", "Radial discs"),
    ("DustySAGEMode", "Dust"),
]
# SAGE26's newer switches: older .par files lack them, so they're shown off
# and written in when turned on.  Mode 2 is typed in All settings.
_ADDED_SWITCHES = {
    "DarkSAGEMode": "%0: switch off; 1: gas and stars in 30 radial annuli",
    "DustySAGEMode": "%0: switch off; 1: dust reservoirs within the metals",
}

_LC_PRESETS = [
    (
        "sdss",
        "SDSS-like patch",
        "10° × 5° · z < 0.1",
        {
            "RAMIN": 0,
            "RAMAX": 10,
            "DECMIN": 0,
            "DECMAX": 5,
            "ZMIN": 0,
            "ZMAX": 0.1,
        },
    ),
    (
        "wide",
        "Wide & deeper",
        "20° × 5° · z < 0.2",
        {
            "RAMIN": 0,
            "RAMAX": 20,
            "DECMIN": 0,
            "DECMAX": 5,
            "ZMIN": 0,
            "ZMAX": 0.2,
        },
    ),
    (
        "pencil",
        "Deep pencil beam",
        "1° × 1° · z < 2",
        {
            "RAMIN": 0,
            "RAMAX": 1,
            "DECMIN": 0,
            "DECMAX": 1,
            "ZMIN": 0,
            "ZMAX": 2,
        },
    ),
]

_LC_TOGGLES = [
    ("SED_ENABLED", "Photometry", "Magnitudes in the chosen surveys"),
    ("SED_LINES_ENABLED", "Emission lines", "From star formation"),
    ("SED_NOISE_ENABLED", "Survey noise", "Noisy fluxes and errors"),
]


def _lc_compress_tile(vals: dict) -> dict | None:
    """The "Compress" option (off by default): gzip + shuffle the cone."""
    if "LIGHTCONE_COMPRESS_ENABLED" not in vals:
        return None
    return {
        "label": "Compress",
        "sub": "Smaller file, slower to write",
        "value": "su:tog:LIGHTCONE_COMPRESS_ENABLED",
        "on": str(vals["LIGHTCONE_COMPRESS_ENABLED"]["value"]).strip() == "1",
    }


def _lc_mpi_tile(vals: dict) -> dict | None:
    """The "Use MPI" option (off by default), shown only when the LightSAGE
    build has MPI (bin/visage-mpi, written by ViSAGE's build)."""
    if "LIGHTCONE_MPI_ENABLED" not in vals:
        return None
    lc_dir = Path(str(vals.get("LIGHTCONE_DIR", {}).get("value", "")))
    try:
        built = (lc_dir / "bin" / "visage-mpi").read_text().strip() == "ON"
    except OSError:
        built = False
    if not built:
        return None
    return {
        "label": "Use MPI",
        "sub": "Cut the cone on every core",
        "value": "su:tog:LIGHTCONE_MPI_ENABLED",
        "on": str(vals["LIGHTCONE_MPI_ENABLED"]["value"]).strip() == "1",
    }


_SW_EFFORT = [
    ("quick", "Quick look", 10, 10),
    ("standard", "Standard", 20, 30),
    ("thorough", "Thorough", 40, 50),
]

# All-settings sections: (section, test on the key).
_PAR_SECTIONS = [
    (
        "Simulation & trees",
        lambda k: k.lower()
        in (
            "filenamegalaxies outputdir firstfile lastfile numoutputs "
            "outputformat treename treetype numsimulationtreefiles "
            "simulationdir filewithsnaplist lastsnapshotnr partmass boxsize "
            "forestdistributionscheme exponentforestdistributionscheme"
        ).split(),
    ),
    (
        "Outputs & light",
        lambda k: k.startswith(("SaveFull", "Mentari", "Compress"))
        or k == "MinResolvedParticles",
    ),
    (
        "Cosmology",
        lambda k: k in ("Omega", "OmegaLambda", "BaryonFrac", "Hubble_h"),
    ),
    (
        "Star formation & feedback",
        lambda k: k.startswith(("Sfr", "SF", "Feedback", "Enhanced", "Energy"))
        or k
        in (
            "SupernovaRecipeOn ReIncorporationFactor EtaSN Yield "
            "RecycleFraction FracZleaveDisk FIREmodeOn"
        ).split(),
    ),
    (
        "Discs & dust",
        lambda k: k.startswith(("DarkSAGE", "Dust")),
    ),
    (
        "Black holes & AGN",
        lambda k: k.startswith("AGN")
        or k
        in (
            "RadioModeEfficiency",
            "QuasarModeEfficiency",
            "BlackHoleGrowthRate",
        ),
    ),
    (
        "Mergers & disks",
        lambda k: k.startswith(("Thresh", "Merger", "DiskInstab")),
    ),
    (
        "Reionization & haloes",
        lambda k: k.startswith(("Reioniz", "CGM", "Concentration")),
    ),
    ("Units", lambda k: k.startswith("Unit")),
]
_LC_SECTIONS = [
    (
        "Source model",
        lambda k: k
        in (
            "LIGHTCONE_DIR",
            "SAGE_OUTPUT_DIR",
            "PARAM_FILE",
            "ALIST_FILE",
        ),
    ),
    ("Sky & depth", lambda k: k.startswith(("RA", "DEC", "Z"))),
    ("Surveys", lambda k: k.startswith("SURVEY_")),
    (
        "Lines",
        lambda k: k.startswith("SED_LINES"),
    ),
    ("Photometry", lambda k: k.startswith(("SED_", "BAND_"))),
    ("Output", lambda k: True),
]
_SW_SECTIONS = [
    ("Model", lambda k: k in ("CONFIG_PATH", "BASE_PATH")),
    (
        "Swarm",
        lambda k: k
        in ("PARTICLES", "ITERATIONS", "TEST", "CONSTRAINTS", "SPACEFILE"),
    ),
    ("Output", lambda k: True),
]


def _resolution_group(kind: str) -> dict:
    """Setup chips: how many particles a halo needs to count as resolved
    in the viewer (sets its halo and stellar-mass cuts per snapshot;
    visage.utils.resolution)."""
    from visage.utils import resolution

    cur = resolution.particles(kind)
    return {
        "title": "Resolved haloes (sets the viewer's mass cuts)",
        "kind": "chips",
        "items": [
            {
                "label": f"{n} particles"
                + (" (default)" if n == resolution.DEFAULT_PARTICLES else ""),
                "value": f"su:res:{n}",
                "on": n == cur,
            }
            for n in resolution.CHOICES
        ],
    }


def _readable(line: str) -> bool:
    """A log line worth showing: words, not progress bars or ASCII art."""
    text = line.strip()
    if not text or text.startswith("Progress:") or "█" in text:
        return False
    chars = [ch for ch in text if not ch.isspace()]
    return sum(ch.isalnum() for ch in chars) >= 0.4 * len(chars)


def _section(key: str, sections) -> str:
    return next((name for name, test in sections if test(key)), "Other")


def _num(v) -> float | None:
    try:
        return float(str(v).strip().strip('"'))
    except ValueError:
        return None


def _model_name(m: dict) -> str:
    """The model that wrote a run, as its header records it (a MIMIC box:
    "MIMIC SAGE16"); "MIMIC" when it can't be read."""
    try:
        import h5py

        with h5py.File(m["hdf5"], "r") as f:
            v = f["Header/Misc"].attrs.get("sage_version", "")
    except (OSError, KeyError):
        return "MIMIC"
    v = v.decode() if isinstance(v, bytes) else str(v)
    return v or "MIMIC"


def _constraint_group(name: str) -> str:
    if name.startswith("SMF"):
        return "Stellar mass functions"
    if name.startswith(("BH",)):
        return "Black holes"
    if name in ("HIMF", "H2MF", "CSFRDH", "SMD"):
        return "Gas & star formation"
    return "Scaling relations"


# The live view for SAGE26 and LightSAGE: frames of a box and a lightcone
# filling up, drawn once from real outputs (a fresh Millennium box,
# microUchuu v2 lightcone).
_LIVE_NOTE = {
    "sage26": "A SAGE26 box (Millennium, z = 0) filling with galaxies as "
    "the trees are built: star-forming blue, quiescent orange",
    "sagelightcone": "A LightSAGE cone (microUchuu, z < 0.2) filling outwards "
    "from the observer: star-forming blue, quiescent orange",
    "sageswarm": "SAGEswarm's plots, the newest of each constraint",
    "mimic": "A box (Millennium, z = 0) filling with galaxies as the trees "
    "are built: star-forming blue, quiescent orange",
    "converter": "The trees are read in their own format and written as "
    "SAGE LHaloTree files",
}


def _fill_version() -> int:
    """The frames' modification time, so a browser never shows a cached
    older drawing of them."""
    d = Path(__file__).resolve().parent.parent / "static" / "wizard" / "fill"
    try:
        return int(max(f.stat().st_mtime for f in d.glob("*.webp")))
    except ValueError:
        return 0


_FILL_V = _fill_version()


def _fill_frame(mode: str, pct: float) -> str:
    if mode == "sagelightcone":
        pct = pct / 0.55  # the cone is cut by 55%; photometry follows
    step = int(min(max(pct, 0.0), 100.0) // 5 * 5)
    name = "cone" if mode == "sagelightcone" else "box"
    return f"/sage_static/wizard/fill/{name}_{step:03d}.webp?v={_FILL_V}"


def _swarm_stats(run: dict, status: str) -> list[dict]:
    """SAGEswarm's Iteration tile (a bar of rounds: the initial one, then
    each iteration, the current one filling as its particles finish) and
    Particles tile (one circle per particle, filled once it's run)."""
    m_tot = int(run["M"] or 0)
    n = int(run.get("ptot") or run["S"] or 0)
    done = int(run.get("pdone") or 0)
    it = int(run["iter"])
    finished = status == "done"
    segs = []
    for k in range(m_tot + 1 if m_tot else 0):
        if finished or k < it:
            segs.append(1.0)
        elif k == it:
            segs.append(done / n if n else 0.0)
        else:
            segs.append(0.0)
    return [
        {
            "k": "Iteration",
            "v": ("Initial round" if it == 0 else f"{it} / {m_tot or '?'}"),
            "kind": "iters",
            "segs": segs,
        },
        {
            "k": "Particles",
            "v": f"{n if finished else done} / {n}" if n else "—",
            "kind": "particles",
            "dots": [1 if (finished or i < done) else 0 for i in range(n)],
        },
    ]


def _limb(p0, c, p1, w0, w1, out, n=10):
    """A tapering curved limb (quadratic through control point c), as
    short segments narrowing from w0 to w1."""
    pts = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * c[0] + t**2 * p1[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * c[1] + t**2 * p1[1]
        pts.append((x, y))
    for i in range(n):
        w = w0 + (w1 - w0) * (i + 0.5) / n
        out.append((*pts[i], *pts[i + 1], w))
    return pts


def _twig(pts, t, dx, dy, w, out, fork=None):
    """A twig leaving a limb at fraction t, ending (dx, dy) away, nearly
    straight; `fork` adds a smaller twig off it (same form)."""
    x0, y0 = pts[round(t * (len(pts) - 1))]
    end = (x0 + dx, y0 + dy)
    ctrl = (x0 + dx * 0.5, y0 + dy * 0.5 - 2.5)  # nearly straight
    tw = _limb((x0, y0), ctrl, end, w, 0.6, out, n=6)
    if fork:
        _twig(tw, *fork, out)


def tree_svg(pct: float, accent: str) -> str:
    """A bare tree branch, thick where it leaves the text and tapering to
    forked twigs, that grows (fills) from its base to its tips as SAGE26
    builds the trees, as an SVG data URL; it stretches to its space."""
    import base64

    segs: list = []
    main = _limb((4, 46), (150, 30), (292, 38), 7.0, 1.2, segs, n=24)
    _twig(main, 0.12, 26, 18, 3.4, segs)
    _twig(main, 0.24, 48, -36, 3.0, segs, (0.5, 20, -18, 1.6))
    _twig(main, 0.42, 40, 22, 2.4, segs, (0.6, 14, 10, 1.2))
    _twig(main, 0.55, 42, -34, 2.2, segs, (0.45, 16, -16, 1.2))
    _twig(main, 0.7, 28, 18, 1.7, segs)
    _twig(main, 0.8, 30, -26, 1.5, segs, (0.6, 10, -10, 0.9))
    _twig(main, 0.93, 18, -16, 1.0, segs)
    fill = 300 * max(0.0, min(100.0, pct)) / 100
    lines = "".join(
        f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" '
        f'stroke-width="{w:.2f}" vector-effect="non-scaling-stroke"/>'
        for a, b, c, d, w in segs
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 72" '
        'preserveAspectRatio="none">'
        '<defs><clipPath id="f"><rect x="0" y="0" '
        f'width="{fill:.1f}" height="72"/></clipPath></defs>'
        f'<g stroke="#334155" stroke-linecap="round">{lines}</g>'
        f'<g stroke="{accent}" stroke-linecap="round" clip-path="url(#f)">'
        f"{lines}</g></svg>"
    )
    return (
        "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    )


class SetupRunMixin:
    """Setup (essentials + All settings) and run (dashboard + live view)."""

    # ── config text helpers ──────────────────────────────────────────────

    def _cfg(self, mode: str) -> tuple[str, str, str]:
        """(state var holding the text, 'par'|'sh', pool target)."""
        return {
            "sage26": ("wiz_par_text", "par", "par"),
            "sagelightcone": ("wiz_lc_script_text", "sh", "lc"),
            "sageswarm": ("wiz_sw_script_text", "sh", "sw"),
            "mimic": ("wiz_mimic_text", "yaml", "mimic"),
            "converter": ("wiz_conv_text", "sh", "conv"),
        }[mode]

    def _cfg_values(self, mode: str) -> dict:
        from visage.wizard.controller import _parse_params

        var, kind, _ = self._cfg(mode)
        return {
            p["key"]: p for p in _parse_params(str(self._st[var] or ""), kind)
        }

    def _cfg_set(self, mode: str, values: dict) -> None:
        from visage.wizard.controller import _apply_params

        var, kind, _ = self._cfg(mode)
        text = _apply_params(
            str(self._st[var] or ""),
            [{"key": k, "value": str(v)} for k, v in values.items()],
            kind,
        )
        have = self._cfg_values(mode)
        for k, hint in _ADDED_SWITCHES.items():
            if k in values and k not in have:
                text = f"{text.rstrip()}\n{k} {values[k]}   {hint}\n"
        self._st[var] = text

    def _refresh_pool(self, mode: str) -> None:
        """Fill the All-settings slots from the current text, each tagged
        with its section."""
        var, kind, target = self._cfg(mode)
        self._show_params(str(self._st[var] or ""), kind, target)
        vals = self._cfg_values(mode)
        if mode == "mimic":
            # The run file's own headings (Star Formation, ...).
            heads = list(dict.fromkeys(p["section"] for p in vals.values()))
            sections = [
                (h, lambda k, h=h: vals.get(k, {}).get("section") == h)
                for h in heads
            ]
        else:
            from visage.wizard.converter import SECTIONS as _CONV_SECTIONS

            sections = {
                "sage26": _PAR_SECTIONS,
                "sagelightcone": _LC_SECTIONS,
                "sageswarm": _SW_SECTIONS,
                "converter": _CONV_SECTIONS,
            }[mode]
        counts: dict[str, int] = {}
        for i, key in enumerate(self._param_keys):
            sec = _section(key, sections)
            self._st[f"wiz_pg_{i}"] = sec
            counts[sec] = counts.get(sec, 0) + 1
            if key.endswith("On") or key.startswith("SaveFull"):
                v = str(vals.get(key, {}).get("value", "")).strip()
                self._st[f"wiz_pcb_{i}"] = v in ("0", "1")
        order = [s for s, _ in sections] + ["Other"]
        self._st.wiz_sections = [
            {"name": s, "count": counts[s]} for s in order if s in counts
        ]
        if self._st.wiz_section not in counts:
            # A run file can have no settings at all (MIMIC's halos-only).
            sections = self._st.wiz_sections
            self._st.wiz_section = sections[0]["name"] if sections else ""
        self._st.flush()

    # ── setup: load, render, choose ──────────────────────────────────────

    # ── SAGE26 under MPI ─────────────────────────────────────────────────

    def _mpi_info(self) -> dict:
        """Whether SAGE26 can run on several processes here: mpirun found
        (where the tools run) and the sage binary built with MPI."""
        info = {"ok": False, "max": 1, "why": "", "openmpi": False}
        tc = self._toolchain
        d = self._sage26_dir
        rc, out = tc.capture(["sh", "-c", "command -v mpirun"], d)
        if rc != 0 or not out.strip():
            info["why"] = "mpirun not found (install Open MPI)"
            return info
        binary = (
            next(
                (b for b in (d / "bin" / "sage", d / "sage") if b.is_file()),
                None,
            )
            if d
            else None
        )
        try:
            built = binary is not None and b"MPI_Init" in binary.read_bytes()
        except OSError:
            built = False
        if not built:
            info["why"] = "SAGE26 was built without MPI (Install rebuilds it)"
            return info
        rc, out = tc.capture(
            ["sh", "-c", "nproc 2>/dev/null || sysctl -n hw.ncpu"], d
        )
        try:
            info["max"] = max(1, int(out.split()[0]))
        except (ValueError, IndexError):
            info["max"] = os.cpu_count() or 1
        rc, out = tc.capture(["mpirun", "--version"], d)
        info["openmpi"] = "Open MPI" in out or "OpenRTE" in out
        info["ok"] = info["max"] > 1
        if not info["ok"]:
            info["why"] = "only one CPU core"
        return info

    def _sage26_memory(self, vals: dict):
        """A function giving, for a number of processes, (label, note) on
        how much memory the SAGE26 run will need (wizard.sage_memory); note
        is set when that is more than this machine has.  None when the
        trees can't be read.  Only advice: a run is never stopped."""
        from visage import system
        from visage.wizard import sage_memory

        if self._par_path is None:
            return None
        try:
            from visage.io.par_reader import parse_par

            stats = sage_memory.tree_stats(parse_par(self._par_path))
        except Exception:
            return None
        if stats is None:
            return None
        histories = any(
            (_num(vals.get(k, {}).get("value")) or 0) != 0
            for k in ("SaveFullSFH", "SaveFullMH", "SaveFullICS")
        )
        ram = (system.total_memory_bytes() or 0) / 1024**3

        def mem(n: int):
            total, busiest = sage_memory.estimate(stats, n, histories)
            label = sage_memory.describe_gb(total)
            short = ""
            if ram and total > 0.85 * ram:
                short = (
                    f"This run needs {label} of memory on {n} "
                    f"process{'es' if n > 1 else ''}; this machine has "
                    f"{ram:.0f} GB. Fewer processes use less (each adds "
                    "its own working memory); it will still run, more "
                    "slowly if the machine has to swap."
                )
                if busiest > 0.85 * ram:
                    short = (
                        f"One process alone needs {sage_memory.describe_gb(busiest)} "
                        f"for this box's largest forest ({stats[1]:,} haloes); "
                        f"this machine has {ram:.0f} GB, so it may swap or "
                        "be stopped by the system. It will still be started."
                    )
            return label, short

        return mem

    def _np_counts(self) -> list[int]:
        """The process counts offered: 1, powers of two, every core."""
        top = (getattr(self, "_mpi", None) or {}).get("max", 1)
        return sorted({1, top} | {2**k for k in range(1, 8) if 2**k < top})

    def _default_np(self, vals: dict) -> int:
        """SAGE26's processes unless chosen: the most offered that the
        full-speed cores take and the memory estimate says fit (1 without
        MPI)."""
        from visage import system

        if not (getattr(self, "_mpi", None) or {}).get("ok"):
            return 1
        mem = self._sage26_memory(vals)
        fit = [
            n
            for n in self._np_counts()
            if n <= system.fast_cores() and not (mem and mem(n)[1])
        ]
        return max(fit or [1])

    def _sage26_command(self, sage_bin, par) -> list:
        """The command that runs SAGE26: under mpirun with the chosen
        number of processes, or on its own."""
        n = int(getattr(self, "_mpi_np", 1) or 1)
        mpi = getattr(self, "_mpi", None) or {}
        if n > 1 and mpi.get("ok"):
            cmd = ["mpirun", "-np", str(n)]
            if mpi.get("openmpi"):
                # Count hardware threads as slots, as the core count does.
                cmd.append("--use-hwthread-cpus")
            return [*cmd, sage_bin, par]
        return [sage_bin, par]

    async def _show_setup(self, mode: str) -> None:
        """Load the tool's config (as the old editor steps did) and show
        its essentials screen."""
        self._setup_mode = mode
        self._st.wiz_section = ""
        if mode == "sage26":
            pars = self._find_par_files()
            if self._par_path is None or self._par_path not in pars:
                # The .par used most recently.
                self._par_path = (
                    max(pars, key=lambda q: q.stat().st_mtime)
                    if pars
                    else None
                )
            if self._par_path is not None:
                self._st.wiz_par_text = self._read_text(self._par_path)
            loop = asyncio.get_running_loop()
            self._mpi = await loop.run_in_executor(None, self._mpi_info)
            if not hasattr(self, "_mpi_np"):
                self._mpi_np = self._default_np(self._cfg_values("sage26"))
        elif mode == "mimic":
            await self._mimic_setup()
            self._mb_show()
            return
        elif mode == "sagelightcone":
            await self._step_lc_config()
            self._st.wiz_lc_config_show = False
        elif mode == "converter":
            await self._conv_setup()
        else:
            await self._step_sw_config()
            self._st.wiz_sw_config_show = False
            self._st.pso_gallery_show = False
        self._render_setup()
        self._st.wiz_view = "setup"
        self._st.wiz_mode = mode
        self._st.wiz_step = 3
        self._set_choices([])

    def _render_setup(self) -> None:
        mode = self._setup_mode
        from visage.wizard.controller import _MODE_META

        meta = _MODE_META[mode]
        vals = self._cfg_values(mode)
        groups: list[dict] = []
        note = ""
        if mode == "sage26":
            # The run's name is where its output goes (OutputDir), so the
            # Name box and All settings always agree.
            od = str(vals.get("OutputDir", {}).get("value", "")).strip()
            name = (
                Path(od.rstrip("/")).name
                if od
                else (self._par_path.stem if self._par_path else "my_run")
            )
            sims = []
            for p in self._find_par_files():
                from visage.wizard.controller import _parse_params

                try:
                    # (names in any case, as SAGE26 reads them)
                    pv = {
                        q["key"].lower(): q["value"].split(";")[0].strip()
                        for q in _parse_params(self._read_text(p), "par")
                    }
                except OSError:
                    continue
                bits = []
                if "boxsize" in pv:
                    bits.append(f"{pv['boxsize']} Mpc/h box")
                if "lastsnapshotnr" in pv:
                    bits.append(
                        f"{int(_num(pv['lastsnapshotnr']) or 0) + 1} snapshots"
                    )
                if "treetype" in pv:
                    bits.append(pv["treetype"])
                sims.append(
                    {
                        "label": p.stem,
                        "sub": " · ".join(bits),
                        "value": f"su:sim:{p}",
                        "on": p == self._par_path,
                    }
                )
            groups.append(
                {"title": "Which simulation", "kind": "cards", "items": sims}
            )
            tiles = []
            for key, label in _PHYSICS:
                if key not in vals and key not in _ADDED_SWITCHES:
                    continue
                par = vals.get(
                    key, {"value": "0", "hint": _ADDED_SWITCHES.get(key)}
                )
                v = _num(par["value"]) or 0
                tiles.append(
                    {
                        "label": label,
                        "sub": par["hint"],
                        "code": f"{key} = {par['value']}",
                        "value": f"su:tog:{key}",
                        "on": v != 0,
                    }
                )
            groups.append(
                {"title": "Physics", "kind": "toggles", "items": tiles}
            )
            mpi = getattr(self, "_mpi", None) or {}
            mem = self._sage26_memory(vals)
            if mpi.get("ok"):
                counts = self._np_counts()
                procs = [
                    {
                        "label": (
                            ("1 process" if n == 1 else f"{n} processes (MPI)")
                            + (f" · {mem(n)[0]}" if mem else "")
                        ),
                        "value": f"su:np:{n}",
                        "on": n == getattr(self, "_mpi_np", 1),
                    }
                    for n in counts
                ]
                groups.append(
                    {"title": "Run on", "kind": "chips", "items": procs}
                )
            elif mpi:
                groups.append(
                    {
                        "title": "Run on",
                        "kind": "chips",
                        "static": True,
                        "items": [
                            {
                                "label": f"1 process · MPI: {mpi['why']}",
                                "value": "",
                                "on": True,
                            }
                        ],
                    }
                )
            groups.append(_resolution_group("box"))
            if mem:
                n_run = (
                    int(getattr(self, "_mpi_np", 1) or 1)
                    if mpi.get("ok")
                    else 1
                )
                _, short = mem(n_run)
                if short:
                    note = short
            if not self._status.get("sage26", {}).get("ready"):
                note = "SAGE26 isn't compiled yet: use Install first."
            handoff = getattr(self, "_conv_handoff_info", None)
            if (
                handoff
                and handoff["par"] == self._par_path
                and handoff["notes"]
            ):
                groups.insert(
                    0,
                    {
                        "title": "From the tree converter: check these",
                        "kind": "heading",
                        "items": [],
                        "note": "; ".join(handoff["notes"]) + ".",
                    },
                )
            run_label = "Run SAGE26"
        elif mode == "sagelightcone":
            name = Path(
                str(vals.get("OUTFILE", {}).get("value", "lightcone.h5"))
            ).stem
            cur_out = str(vals.get("SAGE_OUTPUT_DIR", {}).get("value", ""))
            models = []
            chosen_sfh = True
            for m in self._lc_models():
                out = Path(m["hdf5"]).parent
                sfh = self._has_light(Path(m["hdf5"]))
                on = self._tc_path(out).rstrip("/") == cur_out.rstrip("/")
                if on:
                    chosen_sfh = sfh
                history = (
                    "SAGE26's light saved"
                    if sfh
                    else "no SAGE26 spectra (MentariOutput 2): no photometry"
                )
                from visage.io.sage_files import no_lightcone

                why = no_lightcone(m["hdf5"])
                if why:
                    history, sfh = why, False
                models.append(
                    {
                        "label": m["name"],
                        "sub": (
                            f"{m['family']} · {history}"
                            if m["family"] != "SAGE26"
                            else history
                        ),
                        "value": f"su:lcm:{m['key']}",
                        "on": on,
                        "dim": not sfh,
                        # Not made to give a lightcone: can't be chosen.
                        "off": bool(why),
                    }
                )
            groups.append(
                {
                    "title": "From which model",
                    "kind": "cards",
                    "items": models,
                }
            )
            # Photometry observes SAGE26's own spectra (its SED files,
            # MentariOutput 2); a model without them (MIMIC never has them)
            # gets none.
            no_light = (
                None
                if chosen_sfh
                else "This model has no SAGE26 spectra (run SAGE26 with "
                "MentariSEDOn 1 and MentariOutput 2), so its lightcone has "
                "no photometry."
            )
            cur = {
                k: _num(vals.get(k, {}).get("value"))
                for k in _LC_PRESETS[0][3]
            }
            presets = []
            for pid, label, sub, pv in _LC_PRESETS:
                presets.append(
                    {
                        "label": label,
                        "sub": sub,
                        "value": f"su:preset:{pid}",
                        "on": all(cur[k] == float(v) for k, v in pv.items()),
                    }
                )
            custom = not any(p["on"] for p in presets)
            presets.append(
                {
                    "label": "Custom",
                    "sub": (
                        f"RA {cur['RAMIN']:g}–{cur['RAMAX']:g}°, Dec "
                        f"{cur['DECMIN']:g}–{cur['DECMAX']:g}°, z "
                        f"{cur['ZMIN']:g}–{cur['ZMAX']:g}"
                        if None not in cur.values()
                        else "set RA, Dec and z in All settings"
                    ),
                    "value": "su:custom",
                    "on": custom,
                }
            )
            groups.append(
                {
                    "title": "How much sky, how deep",
                    "kind": "cards",
                    "items": presets,
                }
            )
            from visage.sed.filters import SURVEYS

            chips = []
            for key, label, _f, _d in SURVEYS:
                k = f"SURVEY_{key}_ENABLED"
                if k in vals:
                    chips.append(
                        {
                            "label": label,
                            "value": f"su:tog:{k}",
                            "on": not no_light
                            and str(vals[k]["value"]).strip() == "1",
                        }
                    )
            groups.append(
                {
                    "title": "Observe it with",
                    "kind": "chips",
                    "items": chips,
                    "static": bool(no_light),
                    "off": bool(no_light),
                }
            )
            tiles = [
                {
                    "label": label,
                    "sub": sub,
                    "value": f"su:tog:{key}",
                    # Without photometry none of the light happens.
                    "on": not no_light
                    and str(vals[key]["value"]).strip() == "1",
                }
                for key, label, sub in _LC_TOGGLES
                if key in vals
            ]
            groups.append(
                {
                    "title": "Light",
                    "kind": "toggles",
                    "items": tiles,
                    "static": bool(no_light),
                    "note": no_light,
                }
            )
            run_tiles = [
                t for t in (_lc_compress_tile(vals), _lc_mpi_tile(vals)) if t
            ]
            if run_tiles:
                groups.append(
                    {"title": "Run", "kind": "toggles", "items": run_tiles}
                )
            groups.append(_resolution_group("cone"))
            run_label = "Build lightcone"
        elif mode == "converter":
            groups, note, name = self._conv_groups(vals)
            from visage.wizard.converter import AI as _CONV_AI

            run_label = (
                "Start AI-guided conversion"
                if str(vals.get("FORMAT_ID", {}).get("value", "")) == _CONV_AI
                else "Convert"
            )
        else:
            name = Path(
                str(vals.get("OUTPUT_PATH", {}).get("value", "pso"))
            ).name
            on = self._sw_constraints(vals)
            avail = self._sw_available_constraints() or sorted(on)
            by_group: dict[str, list] = {}
            for c in avail:
                by_group.setdefault(_constraint_group(c), []).append(
                    {"label": c, "value": f"su:con:{c}", "on": c in on}
                )
            for title, items in by_group.items():
                groups.append(
                    {
                        "title": title,
                        "kind": "chips",
                        "items": items,
                        "small": True,
                    }
                )
            groups.insert(
                0,
                {
                    "title": f"Match these observations ({len(on)} chosen)",
                    "kind": "heading",
                    "items": [],
                },
            )
            s = _num(vals.get("PARTICLES", {}).get("value"))
            it = _num(vals.get("ITERATIONS", {}).get("value"))
            effort = [
                {
                    "label": label,
                    "sub": f"{p} particles × {n} iterations · {p * (n + 1):,} SAGE26 runs",
                    "value": f"su:effort:{eid}",
                    "on": s == p and it == n,
                }
                for eid, label, p, n in _SW_EFFORT
            ]
            groups.append(
                {
                    "title": "How hard to search",
                    "kind": "cards",
                    "items": effort,
                }
            )
            free = [
                {"label": f"{n}  {lo} – {hi}", "value": "", "on": True}
                for n, lo, hi in self._sw_space(vals)
            ]
            groups.append(
                {
                    "title": "Free parameters (space file)",
                    "kind": "chips",
                    "items": free,
                    "static": True,
                }
            )
            run_label = "Start calibration"
        self._st.wiz_setup_name = name
        self._st.wiz_setup = {
            "mode": mode,
            "title": {
                "sage26": "Run SAGE26",
                "sagelightcone": "Build a lightcone",
                "sageswarm": "Calibrate SAGE26",
                "mimic": "Make a box with MIMIC",
                "converter": "Convert merger trees",
            }[mode],
            "back_label": meta["title"],
            "accent": meta["accent"],
            "accent2": meta["accent2"],
            "groups": groups,
            "run_label": run_label,
            "note": note,
            # Names already used: running under one replaces its output.
            "taken": self._taken_names(mode),
        }
        self._st.flush()

    def _taken_names(self, mode: str) -> list[str]:
        if mode == "sage26":
            return [m["name"] for m in self._find_models()]
        if mode == "sagelightcone":
            return [f.stem for f in self._discover_lightcones()]
        if mode == "mimic":
            return [m["name"] for m in self._mimic_models()]
        if mode == "converter":
            return self._conv_taken()
        return []

    def _has_light(self, hdf5: Path) -> bool:
        """True when SAGE26 wrote its spectra beside the run (its SED files,
        MentariSEDOn 1 with MentariOutput 2), which photometry observes."""
        from visage.io.sage_files import galaxy_files, sed_file

        try:
            import h5py

            seds = [sed_file(p) for p in galaxy_files(hdf5)]
            if not seds or any(p is None for p in seds):
                return False
            with h5py.File(seds[0], "r") as h:
                snaps = [k for k in h.keys() if k.startswith("Snap_")]
                return any("Spectrum" in h[k] for k in snaps)
        except Exception:
            return False

    def _sw_constraints(self, vals: dict) -> dict[str, str]:
        """Chosen constraint name -> its full token (keeping any range or
        weight suffix)."""
        raw = str(vals.get("CONSTRAINTS", {}).get("value", ""))
        out = {}
        for tok in [t.strip() for t in raw.split(",") if t.strip()]:
            out[re.split(r"[(*]", tok, maxsplit=1)[0]] = tok
        return out

    def _sw_space(self, vals: dict) -> list[tuple[str, str, str]]:
        raw = str(vals.get("SPACEFILE", {}).get("value", "")).strip()
        if not raw or not self._sw_dir:
            return []
        p = self._toolchain.native(raw)
        p = p if p.is_absolute() else self._sw_dir / p
        rows = []
        try:
            for line in p.read_text().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 5 and not line.lstrip().startswith("#"):
                    rows.append((parts[0], parts[3], parts[4]))
        except OSError:
            pass
        return rows

    async def _setup_choose(self, what: str) -> None:
        mode = self._setup_mode
        vals = self._cfg_values(mode)
        if mode == "converter" and await self._conv_choose(what):
            pass
        elif what.startswith("sim:"):
            self._par_path = Path(what[len("sim:") :])
            self._st.wiz_par_text = self._read_text(self._par_path)
        elif what.startswith("tog:"):
            key = what[len("tog:") :]
            v = str(vals.get(key, {}).get("value", "0")).strip()
            if key == "AGNrecipeOn":
                if _num(v):
                    self._agn_recipe = v
                    new = "0"
                else:
                    new = getattr(self, "_agn_recipe", "2")
            else:
                new = "0" if _num(v) else "1"
            self._cfg_set(mode, {key: new})
        elif what.startswith("lcm:"):
            m = next(
                (
                    x
                    for x in self._lc_models()
                    if x["key"] == what[len("lcm:") :]
                ),
                None,
            )
            if m is not None:
                self._cfg_set(mode, self._lc_model_paths(m))
                self._lc_photometry(mode, self._has_light(Path(m["hdf5"])))
        elif what.startswith("preset:"):
            pv = next(
                p[3] for p in _LC_PRESETS if p[0] == what[len("preset:") :]
            )
            self._cfg_set(mode, {k: f"{v:g}" for k, v in pv.items()})
        elif what == "custom":
            await self._show_all_settings(section="Sky & depth")
            return
        elif what.startswith("con:"):
            name = what[len("con:") :]
            on = self._sw_constraints(vals)
            if name in on:
                if len(on) > 1:
                    on.pop(name)
            else:
                on[name] = name
            self._cfg_set(mode, {"CONSTRAINTS": ",".join(on.values())})
        elif what.startswith("effort:"):
            _, _, p, n = next(
                e for e in _SW_EFFORT if e[0] == what[len("effort:") :]
            )
            self._cfg_set(mode, {"PARTICLES": p, "ITERATIONS": n})
        elif what.startswith("np:"):
            self._mpi_np = int(what[len("np:") :])
        elif what.startswith("res:"):
            from visage.utils import resolution

            resolution.set_particles(
                "cone" if mode == "sagelightcone" else "box",
                int(what[len("res:") :]),
            )
        elif what == "all":
            await self._show_all_settings()
            return
        elif what == "back":
            self._sync_params_to_text()
            if mode == "mimic":
                self._mb_show()
                return
            self._render_setup()
            self._st.wiz_view = "setup"
            self._set_choices([])
            return
        elif what == "run":
            await self._setup_run()
            return
        self._render_setup()
        self._set_choices([])

    def _lc_models(self) -> list[dict]:
        """The models a lightcone can be built from: SAGE26's, then every
        MIMIC box. Each has its "key" (for the page) and "family"."""
        out = [
            {**m, "key": m["name"], "family": "SAGE26"} for m in self._models
        ]
        for m in self._mimic_models():
            out.append(
                {**m, "key": f"MIMIC/{m['name']}", "family": _model_name(m)}
            )
        return out

    def _lc_photometry(self, mode: str, sfh: bool) -> None:
        """Photometry off for a model without SAGE26's spectra; the
        user's own choice back for one with them."""
        vals = self._cfg_values(mode)
        cur = str(vals.get("SED_ENABLED", {}).get("value", "1")).strip()
        if not sfh:
            if not getattr(self, "_lc_no_sfh", False):
                self._lc_sed_choice = cur
            self._lc_no_sfh = True
            self._cfg_set(mode, {"SED_ENABLED": "0"})
        elif getattr(self, "_lc_no_sfh", False):
            self._lc_no_sfh = False
            self._cfg_set(
                mode, {"SED_ENABLED": getattr(self, "_lc_sed_choice", "1")}
            )

    def _lc_model_paths(self, m: dict) -> dict:
        """run_lightcone.sh paths for a SAGE26 model: its output folder,
        .par and a_list (from the .par)."""
        from visage.wizard.controller import _parse_params

        out = Path(m["hdf5"]).parent
        par = Path(m["par"])
        vals = {
            "SAGE_OUTPUT_DIR": self._tc_path(out),
            "PARAM_FILE": self._tc_path(par),
        }
        try:
            pv = {
                q["key"]: q["value"].split(";")[0].strip()
                for q in _parse_params(self._read_text(par), "par")
            }
            alist = Path(pv.get("FileWithSnapList", ""))
            if alist and not alist.is_absolute() and self._sage26_dir:
                alist = self._sage26_dir / alist
            if str(alist):
                vals["ALIST_FILE"] = self._tc_path(alist)
        except OSError:
            pass
        return vals

    async def _show_all_settings(self, section: str | None = None) -> None:
        self._refresh_pool(self._setup_mode)
        if section and any(
            s["name"] == section for s in self._st.wiz_sections
        ):
            self._st.wiz_section = section
        self._st.wiz_param_search = ""
        self._st.wiz_view = "all"
        self._set_choices([])

    def _name_values(self, mode: str, name: str) -> dict:
        """The output settings a run name means: SAGE26 OutputDir
        <folder>/<name>/; LightSAGE OUTDIR <folder>/<name>, OUTFILE
        <name>.h5; SAGEswarm OUTPUT_PATH ./<name> and its CSV."""
        vals = self._cfg_values(mode)
        if mode == "sage26":
            od = str(vals.get("OutputDir", {}).get("value", ""))
            if not od:
                return {}
            trail = "/" if od.endswith("/") else ""
            parent = (
                od.rstrip("/").rsplit("/", 1)[0]
                if "/" in od.rstrip("/")
                else ""
            )
            return {
                "OutputDir": (
                    f"{parent}/{name}{trail}" if parent else f"{name}{trail}"
                )
            }
        if mode == "sagelightcone":
            od = str(vals.get("OUTDIR", {}).get("value", ""))
            parent = od.rstrip("/").rsplit("/", 1)[0] if "/" in od else od
            return {"OUTDIR": f"{parent}/{name}", "OUTFILE": f"{name}.h5"}
        if mode == "mimic":
            return {}  # the name is the run's folder, set when it runs
        if mode == "converter":
            return self._conv_name_values(name)
        return {"OUTPUT_PATH": f"./{name}", "CSVOUTPUT": f"./{name}/pso.csv"}

    def _on_setup_name(self, wiz_setup_name="", **_) -> None:
        """Typing a run name updates the output settings at once, so All
        settings shows them (and they show here when changed there)."""
        mode = getattr(self, "_setup_mode", None)
        if not mode or self._st.wiz_view != "setup":
            return
        name = re.sub(r"[^\w.-]+", "_", str(wiz_setup_name or "").strip())
        if not name:
            return
        new = self._name_values(mode, name)
        vals = self._cfg_values(mode)
        if any(
            str(vals.get(k, {}).get("value", "")) != v for k, v in new.items()
        ):
            self._cfg_set(mode, new)
            self._st.flush()

    def _apply_setup_name(self) -> None:
        """At Run: the name's output settings, and for SAGE26 a .par of
        that name (so ViSAGE pairs the model and its .par)."""
        mode = self._setup_mode
        name = re.sub(
            r"[^\w.-]+", "_", str(self._st.wiz_setup_name or "").strip()
        )
        if not name:
            return
        if mode == "sage26" and self._par_path is not None:
            if name != self._par_path.stem:
                self._par_path = self._par_path.with_name(f"{name}.par")
        new = self._name_values(mode, name)
        if new:
            self._cfg_set(mode, new)

    # ── run: dashboard + live view ───────────────────────────────────────

    def _run_init(self, mode: str) -> None:
        from visage.wizard.controller import _MODE_META

        meta = _MODE_META[mode]
        vals = self._cfg_values(mode)
        stages = {
            "sage26": [
                "Read parameters",
                "Build galaxies",
                "Write output",
                "Open in Explore",
            ],
            "sagelightcone": [
                "Index the box",
                "Cut the cone",
                (
                    "Photometry"
                    if str(
                        vals.get("SED_ENABLED", {}).get("value", "0")
                    ).strip()
                    == "1"
                    else "No photometry"
                ),
                "Open in Lightcone view",
            ],
            "sageswarm": ["Start the swarm", "Search", "Best fit"],
            "mimic": [
                "Compile",
                "Build galaxies",
                "Convert for ViSAGE",
                "Ready",
            ],
            "converter": ["Read the job", "Convert the trees", "Done"],
        }[mode]
        self._run = {
            "mode": mode,
            "t0": time.time(),
            "stage": 0,
            "pct": 0.0,
            "eta": "",
            "lines": deque(maxlen=400),
            "partial": "",
            "decoder": codecs.getincrementaldecoder("utf-8")("replace"),
            "last_push": 0.0,
            "best": None,
            "iter": 0,
            "parts": "",
            "S": _num(vals.get("PARTICLES", {}).get("value")) or 0,
            "M": _num(vals.get("ITERATIONS", {}).get("value")) or 0,
            "photometry": str(
                vals.get("SED_ENABLED", {}).get("value", "0")
            ).strip()
            == "1",
            # SAGE26 processes that must each report done.
            "ntasks": (
                int(getattr(self, "_mpi_np", 1) or 1)
                if mode == "sage26"
                and (getattr(self, "_mpi", None) or {}).get("ok")
                else (
                    int(getattr(self, "_mimic_np", 1) or 1)
                    if mode == "mimic"
                    and (getattr(self, "_mimic_mpi", None) or {}).get("ok")
                    else 1
                )
            ),
        }
        sub = {
            "sage26": (self._par_path.name if self._par_path else "")
            + (
                f" · {self._mpi_np} MPI processes"
                if getattr(self, "_mpi_np", 1) > 1
                and (getattr(self, "_mpi", None) or {}).get("ok")
                else ""
            ),
            "sagelightcone": str(self._st.wiz_setup_name or ""),
            "sageswarm": ", ".join(self._sw_constraints(vals)),
            "mimic": self._mimic_sub() if mode == "mimic" else "",
            "converter": " · ".join(
                x
                for x in (
                    str(vals.get("FORMAT_ID", {}).get("value", "")),
                    Path(str(vals.get("INPUT", {}).get("value", ""))).name,
                )
                if x
            ),
        }[mode]
        self._st.wiz_run = {
            "mode": mode,
            "title": {
                "sage26": "Running SAGE26",
                "sagelightcone": "Building a lightcone",
                "sageswarm": "Calibrating SAGE26",
                "mimic": "Running MIMIC",
                "converter": "Converting merger trees",
            }[mode],
            "sub": sub,
            "accent": meta["accent"],
            "accent2": meta["accent2"],
            "stages": [{"label": s, "state": "next"} for s in stages],
            "pct": 0,
            "stats": [],
            "log": [],
            "status": "running",
            "live_img": "",
            "live_note": "",
            "actions": [],
        }
        if mode == "mimic":
            self._st.wiz_run = {**self._st.wiz_run, **self._mb_board_start()}
        self._run_publish(force=True)

    def _run_output(self, data: bytes) -> None:
        """Every chunk a run prints: keep the readable lines and read the
        progress out of them."""
        run = getattr(self, "_run", None)
        if not run or self._st.wiz_view not in ("run", "term"):
            return
        # Decode across chunk edges (multi-byte characters split between
        # reads).
        text = _ANSI.sub("", run["decoder"].decode(data))
        text = run["partial"] + text
        parts = text.split("\n")
        run["partial"] = parts.pop()
        for raw in parts:
            # A terminal ends lines with \r\n; a bare \r redraws the line.
            line = raw.rstrip("\r").split("\r")[-1].rstrip()
            self._run_parse(line)
            if _readable(line):
                run["lines"].append(line)
        tail = [t for t in run["partial"].split("\r") if t.strip()]
        if tail:  # a line still being redrawn (progress bars)
            self._run_parse(tail[-1])
        self._run_publish()

    def _run_parse(self, line: str) -> None:
        run = self._run
        mode = run["mode"]
        if mode == "sage26":
            if "reading parameter file" in line:
                run["stage"] = max(run["stage"], 0)
            m = re.search(
                r"Progress:.*?(\d+)%\s*\|\s*ETA:\s*(\d+):(\d+):(\d+)", line
            )
            if m:
                run["stage"] = max(run["stage"], 1)
                run["pct"] = float(m.group(1))
                h, mi, s = (int(m.group(i)) for i in (2, 3, 4))
                run["eta"] = f"{h}:{mi:02d}:{s:02d}" if h else f"{mi}:{s:02d}"
            if "done processing all forests" in line:
                # Under MPI each process says so; done when all have.
                run["done_tasks"] = run.get("done_tasks", 0) + 1
                if run["done_tasks"] >= run.get("ntasks", 1):
                    run["stage"], run["pct"] = 2, 100.0
        elif mode == "mimic":
            # MIMIC's first error is why a box stopped (the board says so).
            m = re.search(r"ERROR:\s*(.+)", line)
            if m and not run.get("error_line"):
                run["error_line"] = m.group(1).strip()
            m = re.search(r"Processing (\d+) input files", line)
            if m:
                run["nfiles"] = int(m.group(1))
                run["done_files"] = 0
            m = re.search(r"Processing (\d+) snapshots", line)
            if m:  # horizontal: one bar over the snapshots
                run["nsnaps"] = int(m.group(1))
                run["done_snaps"] = 0
            m = re.search(r"(\d+)% \((\d+)/(\d+)\)", line)
            if m and run.get("nsnaps"):
                run["done_snaps"] = max(run["done_snaps"], int(m.group(2)))
                box = run["done_snaps"] / max(int(m.group(3)), 1)
                run["pct"] = (
                    100.0 * (run.get("box_i", 0) + box) / run.get("nbox", 1)
                )
            elif m and run.get("nfiles"):
                if "\u2713" in line:  # a tree file finished
                    run["done_files"] = run.get("done_files", 0) + 1
                    frac = 0.0
                else:
                    frac = int(m.group(2)) / max(int(m.group(3)), 1)
                # Under MPI only finished files count.
                if run.get("ntasks", 1) > 1:
                    frac = 0.0
                box = min(1.0, (run["done_files"] + frac) / run["nfiles"])
                # Overall: the boxes before this one, and this one so far.
                run["pct"] = (
                    100.0 * (run.get("box_i", 0) + box) / run.get("nbox", 1)
                )
        elif mode == "converter":
            self._conv_parse(run, line)
        elif mode == "sagelightcone":
            if "==> Stage 1" in line:
                run["stage"] = 0
            elif "==> Stage 2" in line:
                run["stage"], run["pct"] = 1, 25.0
            elif "==> Lightcone written" in line:
                run["stage"], run["pct"] = 2, 55.0
                path = line.split("==> Lightcone written to", 1)[-1].strip()
                asyncio.ensure_future(self._run_live_cone(path))
            m = re.search(r"\[(\d+)/(\d+)\]\s+snap=", line)
            if m:
                run["stage"] = 2
                run["pct"] = 55.0 + 45.0 * int(m.group(1)) / max(
                    int(m.group(2)), 1
                )
        else:
            m = re.search(
                r"(Init|Iter (\d+))\s+\[[^\]]*\]\s+(\d+)/(\d+) particles", line
            )
            if m:
                run["stage"] = 1
                it = int(m.group(2) or 0)
                done, tot = int(m.group(3)), int(m.group(4))
                run["iter"], run["parts"] = it, f"{done} / {tot}"
                run["pdone"], run["ptot"] = done, tot
                total = tot * (run["M"] + 1) if run["M"] else tot
                run["pct"] = 100.0 * (it * tot + done) / max(total, 1)
            m = re.search(r"swarm best=\s*([-\d.eE+]+)", line) or re.search(
                r"New swarm best:\s*([-\d.eE+]+)", line
            )
            if m:
                run["best"] = m.group(1)
            if "Stopping search" in line:
                run["stage"], run["pct"] = 2, 100.0

    def _run_publish(self, force: bool = False) -> None:
        run = self._run
        now = time.time()
        if not force and now - run["last_push"] < 0.3:
            return
        run["last_push"] = now
        info = dict(self._st.wiz_run)
        status = info["status"]
        stages = []
        for i, s in enumerate(info["stages"]):
            if status == "done":
                state = "done"
            elif i < run["stage"]:
                state = "done"
            elif i == run["stage"]:
                state = "failed" if status == "failed" else "now"
            else:
                state = "next"
            stages.append({**s, "state": state})
        el = int(now - run["t0"])
        elapsed = (
            f"{el // 3600}:{el // 60 % 60:02d}:{el % 60:02d}"
            if el >= 3600
            else f"{el // 60}:{el % 60:02d}"
        )
        mode = run["mode"]
        stats = [{"k": "Elapsed", "v": elapsed}]
        if mode == "sage26":
            stats.append({"k": "Time left", "v": run["eta"] or "—"})
            pct_t = 100.0 if status == "done" else run["pct"]
            stats.append(
                {
                    "k": "Galaxies built",
                    "v": f"{pct_t:.0f}% of trees",
                    "kind": "tree",
                    "img": tree_svg(pct_t, info["accent"]),
                }
            )
        elif mode == "mimic":
            pct_t = 100.0 if status == "done" else run["pct"]
            files = run.get("nfiles")
            if run.get("nsnaps"):
                stats.append(
                    {
                        "k": "Snapshots",
                        "v": f"{run.get('done_snaps', 0)} of {run['nsnaps']}",
                    }
                )
            if run.get("nbox", 1) > 1:
                stats.append(
                    {
                        "k": "Box",
                        "v": f"{run.get('box_i', 0) + 1} of {run['nbox']}",
                    }
                )
            if not run.get("nsnaps"):
                stats.append(
                    {
                        "k": "Tree files",
                        "v": (
                            f"{run.get('done_files', 0)} of {files}"
                            if files
                            else "—"
                        ),
                    }
                )
            stats.append(
                {
                    "k": "Galaxies built",
                    "v": f"{pct_t:.0f}% of "
                    + ("snapshots" if run.get("nsnaps") else "trees"),
                    "kind": "tree",
                    "img": tree_svg(pct_t, info["accent"]),
                }
            )
        elif mode == "converter":
            pct_t = 100.0 if status == "done" else run["pct"]
            stats.append(
                {
                    "k": "Trees converted",
                    "v": f"{pct_t:.0f}%",
                    "kind": "tree",
                    "img": tree_svg(pct_t, info["accent"]),
                }
            )
        elif mode == "sagelightcone":
            stats.append(
                {
                    "k": "Stage",
                    "v": (
                        "Done"
                        if status == "done"
                        else stages[min(run["stage"], 2)]["label"]
                    ),
                }
            )
            if run.get("ngal"):
                stats.append(
                    {"k": "Galaxies in the cone", "v": f"{run['ngal']:,}"}
                )
        else:
            stats += _swarm_stats(run, status)
            stats.append({"k": "Best score", "v": run["best"] or "—"})
        pct = 100.0 if status == "done" else run["pct"]
        info.update(
            stages=stages,
            pct=round(pct, 1),
            stats=stats,
            log=list(run["lines"])[-6:],
        )
        if mode == "converter":
            # The card's picture (the panel is too big for the branch).
            from visage.wizard.controller import _MODE_META

            info["live_img"] = _MODE_META["converter"]["bg"]
        elif mode != "sageswarm":
            info["live_img"] = _fill_frame(mode, pct)
        self._st.wiz_run = info
        self._st.flush()

    async def _run_live_cone(self, path: str) -> None:
        """How many galaxies the new cone holds (for the stats)."""
        cone = self._toolchain.native(path.strip().strip('"'))
        if not cone.is_absolute():
            cone = self._lc_script_path().parent / cone
        try:
            import h5py

            with h5py.File(cone, "r") as h:
                self._run["ngal"] = int(h["ra"].shape[0])
        except Exception:
            return
        self._run_publish(force=True)

    async def _setup_run(self) -> None:
        """Save the config and run it on the progress screen."""
        mode = self._setup_mode
        if self._st.wiz_view == "all":
            self._sync_params_to_text()
        self._apply_setup_name()
        if mode == "converter":
            from visage.wizard.converter import AI as _CONV_AI

            fmt = self._cfg_values(mode).get("FORMAT_ID", {}).get("value")
            if str(fmt or "") == _CONV_AI:
                # An interactive session: the full terminal, not the
                # progress screen.
                await self._conv_ai_run()
                return
        self._refresh_pool(mode)  # keep the slots in step with the text
        self._run_init(mode)
        self._st.wiz_view = "run"
        self._wiz_buf = bytearray()
        self._push_bytes(b"\x1b[2J\x1b[3J\x1b[H")
        self._last_rc = None
        self._run_cancelled = False
        info = dict(self._st.wiz_run)
        info["live_note"] = _LIVE_NOTE[mode]
        self._st.wiz_run = info
        self._st.flush()
        # Let the page's terminal settle into its box and report its size,
        # so the run starts as wide as the terminal showing it.
        await asyncio.sleep(0.6)
        step = {
            "sage26": self._step_run_sage26,
            "sagelightcone": self._step_lc_run,
            "sageswarm": self._step_sw_run,
            "mimic": self._step_mimic_run,
            "converter": self._step_conv_run,
        }[mode]

        async def _tick() -> None:
            # The clock keeps counting while a run prints nothing
            # (SAGEswarm's particles).
            while True:
                await asyncio.sleep(1.0)
                self._run_publish(force=True)

        ticker = asyncio.ensure_future(_tick())
        try:
            await step()
        finally:
            ticker.cancel()
        self._st.pso_gallery_show = False
        await self._run_finish(mode)

    def _record_provenance(self, mode: str) -> None:
        """Write what just ran (tool version, settings, inputs) to the
        output's visage_manifest.json (visage.utils.provenance): a SAGE26
        run's output folder, or beside a cone.  Nothing is written inside a
        tool's own checkout.  Never allowed to spoil a finished run."""
        from visage.utils import provenance

        try:
            if mode == "sage26":
                out = self._sage26_output_dir()
                if out is None:
                    return
                stage = {
                    "tool": "SAGE26",
                    **provenance.git_info(self._sage26_dir),
                    "par_path": str(self._par_path or ""),
                    "ranks": (
                        int(getattr(self, "_mpi_np", 1) or 1)
                        if (getattr(self, "_mpi", None) or {}).get("ok")
                        else 1
                    ),
                }
                try:
                    from visage.io import halo_reader
                    from visage.io.par_reader import parse_par

                    cfg = parse_par(self._par_path)
                    files = halo_reader._resolve_tree_files(
                        Path(cfg.tree_dir),
                        cfg.tree_name,
                        cfg.first_file,
                        cfg.last_file,
                        getattr(cfg, "tree_type", ""),
                    )
                    stage["trees"] = [provenance.file_entry(f) for f in files]
                except Exception:
                    pass
                provenance.write_stage(out, stage)
            elif mode == "sagelightcone":
                cone = self._lc_output_file()
                if cone is None or not Path(cone).is_file():
                    return
                stage = {
                    "tool": "LightSAGE",
                    **provenance.git_info(self._lc_dir),
                    "settings": {
                        k: v.get("value")
                        for k, v in self._cfg_values(mode).items()
                    },
                }
                provenance.write_stage(cone, stage)
            elif mode == "converter":
                last = getattr(self, "_conv_last", None)
                if not last:
                    return
                stage = {
                    "tool": "sage_tree_converter",
                    **provenance.git_info(self._conv_dir),
                    "settings": {
                        k: v.get("value")
                        for k, v in self._cfg_values(mode).items()
                    },
                }
                provenance.write_stage(last["dir"], stage)
        except Exception as exc:  # noqa: BLE001 (record-keeping only)
            self._emit(
                f"(Couldn't record this run's provenance: {exc})", "warn"
            )

    async def _run_finish(self, mode: str) -> None:
        from visage.wizard.controller import _MODE_META

        rc = self._last_rc
        info = dict(self._st.wiz_run)
        back = {
            "label": f"Back to {_MODE_META[mode]['title']}",
            "value": f"mode:{mode}",
            "icon": "mdi-arrow-left",
        }
        if rc is None and info["status"] == "running":
            info["status"] = "failed"
            info["error"] = "It didn't start: see the full terminal."
        elif rc not in (0, None) and getattr(self, "_run_cancelled", False):
            info["status"] = "failed"
            info["error"] = "Cancelled."
        elif rc not in (0, None):
            info["status"] = "failed"
            info["error"] = (
                f"It stopped with an error (exit code {rc}): see the full terminal."
            )
        else:
            info["status"] = "done"
        actions = []
        if info["status"] == "done":
            self._record_provenance(mode)
            self._run["stage"] = len(info["stages"])
            if mode == "sage26":
                out = self._sage26_output_dir()
                name = out.name if out else ""
                self._models = self._find_models()
                if any(m["name"] == name for m in self._models):
                    actions.append(
                        {
                            "label": "Open in Explore",
                            "value": f"model:{name}",
                            "icon": "mdi-play",
                            "primary": True,
                        }
                    )
            elif mode == "mimic":
                actions += self._mb_finish_actions()
            elif mode == "converter":
                actions += self._conv_finish()
            elif mode == "sagelightcone":
                # As the lightcone picker does, so the page shows Opening
                # and reloads itself once ViSAGE has restarted on it.
                cone = self._lc_output_file()
                actions.append(
                    {
                        "label": "Open in Lightcone view",
                        "value": f"lc_open:{cone}" if cone else "lc_visualize",
                        "icon": "mdi-telescope",
                        "primary": True,
                    }
                )
        else:
            if mode == "mimic":
                # Boxes that finished before one stopped still open.
                actions += self._mb_finish_actions()
            actions.append(
                {
                    "label": "Change settings",
                    "value": "su:reopen",
                    "icon": "mdi-tune",
                }
            )
        actions.append(back)
        info["actions"] = actions
        self._st.wiz_run = info
        self._run_publish(force=True)
        self._set_choices([])

    def _sage26_output_dir(self) -> Path | None:
        vals = self._cfg_values("sage26")
        od = str(vals.get("OutputDir", {}).get("value", "")).strip()
        if not od:
            return None
        p = self._toolchain.native(od)
        if not p.is_absolute() and self._sage26_dir:
            p = self._sage26_dir / p
        return p
