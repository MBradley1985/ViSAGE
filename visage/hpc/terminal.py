"""visage-hpc.sh's questions: what to do, and the Slurm jobs that do it.

Plain prompts with defaults (Enter keeps them), a review screen showing the
jobs and their resources before anything is submitted, and a way to watch
what was submitted.  Every prompt reads through `ask`, so the flow can be
driven by a script (tests) as well as by a person.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from visage.hpc import cluster as cl
from visage.hpc import jobs as jb
from visage.hpc import tasks as tk

PRESETS = (
    # key, label, (ra), (dec), (z), bands
    (
        "gama",
        "GAMA (KiDS r < 19.65)",
        (0, 12),
        (0, 5),
        (0, 0.6),
        "kids_u,kids_g,kids_r,kids_i,sdss_u,sdss_g,sdss_r,sdss_i,sdss_z,galex_fuv,galex_nuv",
    ),
    (
        "sdss",
        "SDSS main (r < 17.77)",
        (0, 10),
        (0, 5),
        (0, 0.3),
        "sdss_u,sdss_g,sdss_r,sdss_i,sdss_z,galex_fuv,galex_nuv",
    ),
    (
        "wide",
        "Wide and deeper",
        (0, 20),
        (0, 5),
        (0, 0.2),
        "sdss_u,sdss_g,sdss_r,sdss_i,sdss_z",
    ),
    (
        "pencil",
        "Deep pencil beam",
        (0, 1),
        (0, 1),
        (0, 2.0),
        "sdss_u,sdss_g,sdss_r,sdss_i,sdss_z,2mass_j,2mass_h,2mass_ks",
    ),
)


# GAMA's three equatorial fields (Driver et al. 2011, MNRAS 413, 971;
# Liske et al. 2015, MNRAS 452, 2087): 12 x 5 deg each, at their real
# positions, every one cut from the same KD-tree.
GAMA_FIELDS = [
    ("G09", (129.0, 141.0), (-2.0, 3.0)),
    ("G12", (174.0, 186.0), (-3.0, 2.0)),
    ("G15", (211.5, 223.5), (-2.0, 3.0)),
]
GAMA3 = "GAMA G09 + G12 + G15 (three fields, their real positions)"


class UI:
    """Prompts and output (input/print by default; replaceable)."""

    def __init__(self, ask=None, say=None) -> None:
        self._ask = ask or input
        self.say = say or print

    def ask(self, prompt: str, default: str = "") -> str:
        shown = f"{prompt} [{default}]: " if default != "" else f"{prompt}: "
        try:
            got = self._ask(shown).strip()
        except EOFError:
            got = ""
        return got or str(default)

    def yes(self, prompt: str, default: bool = True) -> bool:
        got = self.ask(prompt + (" (Y/n)" if default else " (y/N)"), "")
        if not got:
            return default
        return got.lower().startswith("y")

    def number(self, prompt: str, default: float) -> float:
        while True:
            got = self.ask(prompt, f"{default:g}")
            try:
                return float(got)
            except ValueError:
                self.say("  a number, please")

    def choose(self, prompt: str, options: list[str], default: int = 1) -> int:
        """1-based index of the chosen option."""
        for i, o in enumerate(options, 1):
            self.say(f"  {i}  {o}")
        while True:
            got = self.ask(prompt, str(default))
            if got.isdigit() and 1 <= int(got) <= len(options):
                return int(got)
            self.say(f"  1 to {len(options)}, please")


# ── Setup: where things are ──────────────────────────────────────────────


def _git(folder: str, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", folder, *args],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def status_lines(s: tk.Settings, c: cl.Cluster) -> list[str]:
    from visage import _version

    vis = Path(s.visage_dir or Path(__file__).resolve().parents[2])
    branch = _git(str(vis), "rev-parse", "--abbrev-ref", "HEAD")
    commit = _git(str(vis), "log", "-1", "--format=%h")
    lines = [
        f"  ViSAGE ........... {_version.__version__}"
        + (f" ({branch} {commit})" if commit else ""),
        f"  Python venv ...... {s.venv or sys.prefix}",
    ]
    sage = Path(s.sage26_dir) if s.sage26_dir else None
    lines.append(
        "  SAGE26 ........... "
        + (
            f"built ({sage})"
            if sage and (sage / "sage").is_file()
            else (f"not built ({sage})" if sage else "not set")
        )
    )
    ls = Path(s.lightsage_dir) if s.lightsage_dir else None
    if ls and (ls / "bin" / "cli_lightcone").is_file():
        tag = _git(str(ls), "describe", "--tags", "--always")
        mpi = (ls / "bin" / "visage-mpi").is_file() and (
            ls / "bin" / "visage-mpi"
        ).read_text().strip() == "ON"
        lines.append(
            f"  LightSAGE ........ {tag or 'built'}"
            + (", MPI build" if mpi else "")
        )
    else:
        lines.append(
            "  LightSAGE ........ "
            + (f"not built ({ls})" if ls else "not set")
        )
    lines += ["  " + x for x in cl.describe(c)]
    return lines


def first_setup(ui: UI, s: tk.Settings, c: cl.Cluster) -> tk.Settings:
    """Ask for what isn't known yet (kept for next time)."""
    here = Path(__file__).resolve().parents[2]
    s.visage_dir = s.visage_dir or str(here)
    s.venv = os.environ.get("VISAGE_HPC_VENV") or s.venv or sys.prefix
    if not s.sage26_dir:
        guess = here.parent / "SAGE26"
        s.sage26_dir = ui.ask("SAGE26 folder", str(guess))
    if not s.lightsage_dir:
        guess = here.parent / "LightSAGE"
        s.lightsage_dir = ui.ask("LightSAGE folder (the fork)", str(guess))
    if not s.jobs_dir:
        s.jobs_dir = ui.ask(
            "Folder for job scripts and logs", str(Path.cwd() / "visage_jobs")
        )
    if not s.python_module:
        s.python_module = c.site.python_module
    s.jobfs = c.site.jobfs
    s.modules = dict(c.site.modules)
    s.save()
    return s


# ── Choosing a run ───────────────────────────────────────────────────────


def choose_par(
    ui: UI, s: tk.Settings, prompt: str = "Which SAGE26 run?"
) -> str:
    found = list(dict.fromkeys(s.runs))
    if s.sage26_dir:
        found += [
            p
            for p in sorted(
                glob.glob(str(Path(s.sage26_dir) / "input" / "*.par"))
            )
            if p not in found
        ]
    found = found[:20]
    options = [Path(p).name for p in found] + ["another .par (type its path)"]
    ui.say(prompt)
    i = ui.choose("Run", options, 1)
    if i <= len(found):
        par = found[i - 1]
    else:
        while True:  # until it names a .par that exists
            par = ui.ask("Path to the .par")
            if par and Path(par).expanduser().is_file():
                break
            ui.say("  no such file")
    par = str(Path(par).expanduser().resolve())
    if par in s.runs:
        s.runs.remove(par)
    s.runs.insert(0, par)
    s.save()
    return par


# ── Reviewing and submitting ─────────────────────────────────────────────


def review(
    ui: UI, chain: jb.Chain, s: tk.Settings, c: cl.Cluster, sbatch=None
):
    """Show the jobs, let resources be changed, then submit (or not)."""
    while True:
        ui.say("")
        ui.say(
            f"Jobs ({'chained, each after the one before' if len(chain.jobs) > 1 else 'one'}):"
        )
        for i, j in enumerate(chain.jobs, 1):
            gpu = f", {j.tmp_gb} GB local disk" if j.tmp_gb else ""
            ui.say(
                f"  {i}  {j.name:<11} {j.cpus:>3} cores {j.memory_gb:>4g} GB "
                f"{j.time_limit():>11}{gpu}   {j.note}"
            )
        act = ui.ask(
            "[s]ubmit  [w]rite the scripts only  [v]iew a script"
            "  [e]dit resources  [b]ack",
            "s",
        )
        act = act[:1].lower()
        if act == "b":
            return None
        if act == "e":
            i = int(ui.number("Which job", 1)) - 1
            if 0 <= i < len(chain.jobs):
                j = chain.jobs[i]
                j.cpus = int(ui.number("  cores", j.cpus))
                j.memory_gb = float(ui.number("  memory (GB)", j.memory_gb))
                j.hours = ui.number("  hours", j.hours)
                if j.tmp_gb:
                    j.tmp_gb = int(
                        ui.number("  node-local disk (GB)", j.tmp_gb)
                    )
            continue
        if act == "v":
            i = int(ui.number("Which job", 1)) - 1
            if 0 <= i < len(chain.jobs):
                ui.say(jb.render(chain.jobs[i], Path(s.jobs_dir), chain.name))
            continue
        if act == "w":  # to submit by hand, one at a time
            folder = chain.write(Path(s.jobs_dir))
            ui.say(f"Scripts written, nothing submitted: {folder}")
            for i, j in enumerate(chain.jobs, 1):
                ui.say(f"  sbatch {chain.script_path(i, j)}")
            ui.say(
                "Each needs the one before to have finished: submit the next"
                " once it has, and check it (seff <jobid>)."
            )
            return chain
        if act == "s":
            folder = chain.write(Path(s.jobs_dir))
            if not c.slurm and sbatch is None:
                ui.say(f"No Slurm here: the scripts are in {folder}")
                return chain
            try:
                ids = chain.submit(sbatch)
            except RuntimeError as exc:
                ui.say(f"Not submitted: {exc}\nThe scripts are in {folder}")
                return chain
            ui.say(f"Submitted: {' -> '.join(ids)}")
            ui.say(f"Scripts and logs: {folder}")
            ui.say("Watch:  ./visage-hpc.sh watch    (or squeue -u $USER)")
            return chain


# ── The tasks ─────────────────────────────────────────────────────────────


def do_lightcone(ui: UI, s: tk.Settings, c: cl.Cluster, sbatch=None):
    from visage.io.par_reader import parse_par
    from visage.wizard import controller as ctl

    why = (
        ctl.lightsage_too_old(
            s.lightsage_dir, "Update it with 'Install / update tools'."
        )
        if s.lightsage_dir
        else ""
    )
    if why:
        ui.say(why)
        return

    par = choose_par(ui, s)
    cfg = parse_par(par)
    ui.say("Survey preset?")
    i = ui.choose("Preset", [p[1] for p in PRESETS] + [GAMA3, "my own"], 1)
    fields = []
    if i <= len(PRESETS):
        key, _, ra, dec, z, bands = PRESETS[i - 1]
    elif i == len(PRESETS) + 1:  # GAMA's three fields
        key, ra, dec, z, bands = (
            "gama3",
            (0, 0),
            (0, 0),
            (0, 0.6),
            PRESETS[0][5],
        )
        fields = list(GAMA_FIELDS)
        for name, fra, fdec in fields:
            ui.say(
                f"  {name}: RA {fra[0]:g}-{fra[1]:g}, Dec {fdec[0]:g}-{fdec[1]:g}"
            )
    else:
        key, ra, dec, z, bands = (
            "cone",
            (0, 10),
            (0, 5),
            (0, 0.5),
            PRESETS[0][5],
        )
    if not fields:
        ra = (
            ui.number("RA from (deg)", ra[0]),
            ui.number("RA to (deg)", ra[1]),
        )
        dec = (
            ui.number("Dec from (deg)", dec[0]),
            ui.number("Dec to (deg)", dec[1]),
        )
    z = (ui.number("z from", z[0]), ui.number("z to", z[1]))
    bands = ask_bands(ui, bands)
    cores = int(
        ui.number(
            "Cores for the cone and photometry",
            min(
                32,
                (c.default_partition.cpus if c.default_partition else 16)
                or 16,
            ),
        )
    )
    run = Path(par).stem
    plan = tk.ConePlan(
        par=par,
        output_dir=str(cfg.output_dir),
        alist=str(cfg.snap_list_path),
        out_dir=ui.ask(
            "Where to write the cone",
            str(Path(cfg.output_dir).parent / f"{run}_{key}_cone"),
        ),
        name=f"{run}_{key}",
        ra=ra,
        dec=dec,
        z=z,
        bands=bands,
        fields=fields,
        split_gb=ui.number(
            "Files of about how many GB, by redshift (0: one file)", 3.5
        ),
        compress=ui.yes("Compress the cone files?", True),
        kd_compress=ui.yes(
            "Compress the temporary KD-tree? (~4x smaller on disk; no: ~4.5x"
            " faster to build, suits small runs)",
            True,
        ),
        no_disc=ui.yes(
            "Leave out DarkSAGE's per-annulus disc columns? (about 3x smaller;"
            " photometry and validation don't use them)",
            True,
        ),
        photometry=ui.yes(
            "Photometry (needs SAGE26 run with MentariOutput 2)?", True
        ),
        report=ui.yes("Validation report?", True),
        cores=cores,
        nodes=c.cpu_nodes(),
    )
    ui.say(
        "Measuring the snapshots the cone needs, to size its jobs"
        " (a minute or two on a large run)..."
    )
    return review(ui, tk.lightcone_chain(plan, s), s, c, sbatch)


def ask_bands(ui: UI, default: str) -> str:
    """Bands and/or survey names (SDSS, KiDS, ...), checked now rather than
    hours into the photometry."""
    from visage.sed.filters import SURVEYS, expand_bands

    while True:
        bands, unknown = expand_bands(ui.ask("Photometry bands", default))
        if bands and not unknown:
            return ",".join(bands)
        ui.say(
            (
                f"Not a band or survey: {', '.join(unknown)}. "
                if unknown
                else ""
            )
            + "Give bands (e.g. sdss_r) or surveys: "
            + ", ".join(k for k, *_ in SURVEYS)
        )


def do_sage26(ui: UI, s: tk.Settings, c: cl.Cluster, sbatch=None):
    par = choose_par(ui, s)
    ranks = int(ui.number("MPI ranks", 16))
    est = tk.sage26_memory_gb(par, ranks)
    if est:
        ui.say(f"  SAGE26 should need about {est} GB on {ranks} ranks")
    chain = tk.sage26_chain(
        par,
        s,
        ranks=ranks,
        memory_gb=int(ui.number("Memory (GB)", est or 64)),
        hours=ui.number("Hours", 24),
    )
    return review(ui, chain, s, c, sbatch)


def do_report(ui: UI, s: tk.Settings, c: cl.Cluster, sbatch=None):
    par = (
        choose_par(ui, s) if ui.yes("Check a box (SAGE26 run)?", True) else ""
    )
    cone = ui.ask("Lightcone file to check (Enter for none)", "")
    name = Path(cone).stem if cone else Path(par).stem
    out = ui.ask(
        "Report file", str(Path(s.jobs_dir) / f"{name}_validation.pdf")
    )
    return review(ui, tk.report_chain(par, cone, out, s), s, c, sbatch)


def do_viewer(ui: UI, s: tk.Settings, c: cl.Cluster, sbatch=None):
    par = choose_par(ui, s)
    # Drawing on a CPU node (llvmpipe) kept a median 8 cores busy.
    cores = int(ui.number("Cores", 8))
    mem = int(ui.number("Memory (GB) (ViSAGE uses 85% of it)", 64))
    hours = ui.number("Hours", 4)
    port = int(ui.number("Port", 8765))
    if ui.yes("Run it as a batch job (or no: an interactive session)?", True):
        chain = tk.viewer_chain(par, s, cores, mem, hours, port)
        return review(ui, chain, s, c, sbatch)
    # The site's sinteractive where it has one (OzSTAR's guide asks for it:
    # sessions limited by core-time, more cores, shorter sessions).
    cmd = "sinteractive" if shutil.which("sinteractive") else "salloc"
    ui.say("Start an interactive session (if it's refused, ask for fewer")
    ui.say("cores or hours, or run it as a batch job):")
    ui.say(
        f"  {cmd} --cpus-per-task={cores} --mem={mem}G"
        f" --time={jb.Job('session', [], hours=hours).time_limit()}"
    )
    ui.say("then, on the node it gives you:")
    for line in tk.setup_lines(s):
        ui.say(f"  {line}")
    ui.say(f"  python -m visage --par {par} --port {port} --no-browser")
    ui.say("and on your own computer:")
    ui.say(
        "  "
        + tk.tunnel_command(
            c.user or "$USER", c.address or c.host or "LOGIN", "NODE", port
        )
    )
    return None


def do_index(ui: UI, s: tk.Settings, c: cl.Cluster, sbatch=None):
    par = choose_par(ui, s)
    return review(
        ui,
        tk.index_chain(par, s, int(ui.number("Cores for the crowding", 8))),
        s,
        c,
        sbatch,
    )


def watch(ui: UI, s: tk.Settings, c: cl.Cluster) -> None:
    found = jb.chains(Path(s.jobs_dir)) if s.jobs_dir else []
    if not found:
        ui.say("No jobs made from here yet.")
        return
    for ch in found[:8]:
        st = jb.states(ch.get("ids", []))
        parts = [
            f"{j['name']} {st.get(i, '?')}"
            for j, i in zip(ch["jobs"], ch.get("ids", []), strict=False)
        ]
        ui.say(
            f"{ch['made']}  {ch['name']}: "
            + (", ".join(parts) or "not submitted")
        )
        for j, i in zip(ch["jobs"], ch.get("ids", []), strict=False):
            if j["name"] == "viewer" and st.get(i) == "RUNNING":
                node = _node_of(i)
                got = re.search(r"--port (\d+)", " ".join(j["commands"]))
                port = int(got.group(1)) if got else 8765
                ui.say("   open it from your computer:")
                ui.say(
                    "   "
                    + tk.tunnel_command(
                        c.user, c.address or c.host, node or "NODE", port
                    )
                )
        ui.say(f"   logs: {ch['folder']}")


def _node_of(job_id: str) -> str:
    try:
        return subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%N"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def do_update(ui: UI, s: tk.Settings, c: cl.Cluster) -> None:
    """Bring ViSAGE up to date and (re)build the LightSAGE fork."""
    if s.visage_dir:
        ui.say(_git(s.visage_dir, "pull", "--ff-only") or "ViSAGE: no change")
        # Its dependencies may have changed: reinstall (editable, quick).
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--no-cache-dir",
                "-e",
                f"{s.visage_dir}[sed]",
            ],
            check=False,
        )
    ls = Path(s.lightsage_dir) if s.lightsage_dir else None
    if ls is None:
        return
    if not (ls / ".git").is_dir():
        if not ui.yes(f"Clone the LightSAGE fork into {ls}?", True):
            return
        subprocess.run(
            [
                "git",
                "clone",
                "https://github.com/MBradley1985/LightSAGE",
                str(ls),
            ],
            check=False,
        )
    else:
        from visage.wizard import controller as ctl

        if ctl.lightsage_follow_fork(ls):
            ui.say(
                f"LightSAGE now updates from ViSAGE's fork ({ctl._LIGHTSAGE_REPO});"
                " upstream is kept as 'upstream'."
            )
        _git(str(ls), "fetch", "--tags", "origin")
        ui.say(_git(str(ls), "pull", "--ff-only") or "LightSAGE: no change")
    if ui.yes("Build LightSAGE now (with MPI when available)?", True):
        from visage.wizard import controller as ctl

        script = Path(s.jobs_dir or ".") / "build_lightsage.sh"
        script.parent.mkdir(parents=True, exist_ok=True)
        # Built with the site's LightSAGE modules, the ones its jobs load.
        # (Without `set -u`: the build script isn't written for it.)
        mods = [x for x in tk.module_lines(s, "lightsage") if x != "set -u"]
        for x in mods:
            if x.startswith("module load "):
                ui.say("  with modules: " + x[len("module load ") :])
        script.write_text(
            "#!/bin/bash\n"
            + "".join(line + "\n" for line in mods)
            + ctl._LC_BUILD_SCRIPT_TEMPLATE.format(
                lc_dir=str(ls), patch_dir=str(ctl._LC_PATCH_DIR)
            )
        )
        subprocess.run(["bash", str(script)], check=False)


MENU = (
    ("Run a SAGE26 box", do_sage26),
    ("Make a lightcone (cone, photometry, report)", do_lightcone),
    ("Validation report (box and/or cone)", do_report),
    ("Open ViSAGE (compute node + SSH tunnel)", do_viewer),
    ("Prepare a run (once: fast, light viewing after)", do_index),
    ("Watch my jobs", None),
    ("Install / update tools", None),
)


def main(argv: list[str] | None = None, ui: UI | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    ui = ui or UI()
    c = cl.detect()
    s = first_setup(ui, tk.Settings.load(), c)
    if argv and argv[0] == "watch":
        watch(ui, s, c)
        return
    ui.say("")
    ui.say(f"ViSAGE on HPC  ({c.site.name}, {c.host})")
    for line in status_lines(s, c):
        ui.say(line)
    if c.slurm and not c.compute_node:
        ui.say("  (a login node: heavy work goes to jobs, which this sets up)")
    while True:
        ui.say("")
        ui.say("What would you like to do?")
        for i, (label, _) in enumerate(MENU, 1):
            ui.say(f"  {i}  {label}")
        ui.say("  q  Quit")
        got = ui.ask(">", "q").lower()
        if got.startswith("q"):
            return
        if not got.isdigit() or not 1 <= int(got) <= len(MENU):
            continue
        label, fn = MENU[int(got) - 1]
        try:
            if label.startswith("Watch"):
                watch(ui, s, c)
            elif label.startswith("Install"):
                do_update(ui, s, c)
            else:
                fn(ui, s, c)
        except KeyboardInterrupt:
            ui.say("\n(cancelled)")
        except Exception as exc:  # say it and carry on
            ui.say(f"Something went wrong: {exc}")


if __name__ == "__main__":
    main()
