"""The tree converter in Launch Mode: the SAGE Universal Merger Tree
Converter (github.com/MBradley1985/sage_tree_converter, a fork of
darrencroton/sage_tree_converter), cloned and run like the other tools.
Fixes go in as commits on the fork; ViSAGE never changes the checkout.

It turns merger trees from other halo finders and tree builders (AHF,
Rockstar with Consistent Trees, Subfind from Gadget-2 or Gadget-4) into
the LHaloTree files SAGE26 reads.  For a format it already knows, the
setup screen writes a job for its direct mode (runner/batch_runner.py)
and runs it in the terminal; no AI is involved.

For a format it doesn't know yet, its AI route runs instead: the AI
assistant command the converter supports (whichever is installed) starts
in the checkout, in ViSAGE's terminal, and works through the converter's
four checked stages with the person, who types their answers there.  The
trees are linked in as input/<name>/ (the converter reads its input from
there).  A format that passes is added to the checkout by the converter
itself, ready to commit to the fork.

It runs natively: its few Python packages go in an environment of its own
(~/.visage/converter-venv, Python 3.13 or newer, as it requires), so the
checkout stays as cloned.  ViSAGE's job files and the converted trees go
under the checkout's output/visage/<name>/ (the converter ignores
output/), unless the job says another folder.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CONVERTER_REPO = "https://github.com/MBradley1985/sage_tree_converter"
FOLDER = "sage_tree_converter"
NAMES = ("sage_tree_converter", "sage-tree-converter")
# Its own Python environment, outside the checkout.
VENV = Path.home() / ".visage" / "converter-venv"
# Written once the packages installed, so a half-made environment isn't
# taken for a ready one.
_READY = ".visage-ready"
# What it is written as: value, title, what SAGE26 calls it (TreeType).
OUTPUT_FORMATS = (
    ("lhalo_hdf5", "SAGE HDF5", "lhalo_hdf5"),
    ("lhalo_binary", "SAGE binary", "lhalo_binary"),
)
FILE_COUNTS = (1, 2, 4, 8, 16)
# A quick test converts only the first trees, as the converter's own
# test stage does.
TEST_TREES = 100
# The format choice that hands the trees to the AI route.
AI = "ai"

# ViSAGE's job (a VAR=value file, so the setup screen and All settings
# edit it as they do SAGEswarm's script); turned into the converter's
# TOML job at Run.  A blank value: the converter works it out.
JOB_TEMPLATE = """\
# ViSAGE's tree-converter job.  At Run, ViSAGE writes it as a TOML job
# for the converter's runner/batch_runner.py (job.toml beside this file).
INPUT=""                      # the folder holding the merger trees
FORMAT_ID=""                  # the converter's name for their format
OUTPUT_FORMAT="lhalo_hdf5"    # lhalo_hdf5 or lhalo_binary (SAGE26's TreeType)
N_OUTPUT_FILES=1              # how many files to split the trees over
N_TREES=""                    # only the first N trees (a quick test); blank: all
OUTPUT_DIR=""                 # where the converted trees go
OMEGA_M=""                    # matter density; blank: from the files
OMEGA_L=""                    # dark-energy density; blank: from the files
H0=""                         # h (H0 / 100 km/s/Mpc); blank: from the files
BOX_SIZE_MPC_PER_H=""         # box side in Mpc/h; blank: from the files
PARTICLE_MASS_MSUN_PER_H=""   # particle mass in Msun/h; blank: from the files
N_PARTICLES_PER_SIDE=""       # particles per side; blank: from the files
AI_CLI=""                     # AI route: the assistant command; blank: the first installed
"""
# The job's keys -> the TOML's [job.<name>.sim_params] keys.
SIM_KEYS = {
    "OMEGA_M": "omega_m",
    "OMEGA_L": "omega_l",
    "H0": "h0",
    "BOX_SIZE_MPC_PER_H": "box_size_mpc_per_h",
    "PARTICLE_MASS_MSUN_PER_H": "particle_mass_msun_per_h",
    "N_PARTICLES_PER_SIDE": "n_particles_per_side",
}
_INT_SIM = ("N_PARTICLES_PER_SIDE",)

SECTIONS = [
    ("Trees", lambda k: k in ("INPUT", "FORMAT_ID", "AI_CLI")),
    (
        "Output",
        lambda k: k
        in ("OUTPUT_FORMAT", "N_OUTPUT_FILES", "N_TREES", "OUTPUT_DIR"),
    ),
    ("Simulation", lambda k: k in SIM_KEYS),
]


def _toml_str(s: str) -> str:
    return json.dumps(str(s))  # a TOML basic string is JSON-compatible


def _num(v: str) -> float | None:
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def job_toml(name: str, vals: dict[str, str]) -> str:
    """The converter's TOML job for ViSAGE's job values (blank ones left
    out, so the converter works them out)."""
    out_dir = Path(vals["OUTPUT_DIR"])
    fmt = vals.get("OUTPUT_FORMAT") or "lhalo_hdf5"
    first = out_dir / (
        f"{name}_STC.0.hdf5" if fmt == "lhalo_hdf5" else f"{name}_STC.0"
    )
    lines = [
        "# Written by ViSAGE from job.conf; edit that, not this.",
        f"[job.{_toml_str(name)}]",
        f"format_id = {_toml_str(vals['FORMAT_ID'])}",
        f"input = {_toml_str(vals['INPUT'])}",
        f"output = {_toml_str(first)}",
        f"output_format = {_toml_str(fmt)}",
        f"n_output_files = {int(_num(vals.get('N_OUTPUT_FILES', '1')) or 1)}",
    ]
    n_trees = _num(vals.get("N_TREES", ""))
    if n_trees:
        lines.append(f"n_trees = {int(n_trees)}")
    sim = []
    for key, toml_key in SIM_KEYS.items():
        v = _num(vals.get(key, ""))
        if v is None:
            continue
        sim.append(f"{toml_key} = {int(v) if key in _INT_SIM else v!r}")
    if sim:
        lines += ["", f"[job.{_toml_str(name)}.sim_params]", *sim]
    return "\n".join(lines) + "\n"


def output_files(name: str, out_dir: Path, fmt: str) -> list[Path]:
    """The converted tree files a job wrote (<name>_STC.N[.hdf5])."""
    pat = re.compile(
        rf"{re.escape(name)}_STC\.(\d+)"
        + (r"\.hdf5" if fmt == "lhalo_hdf5" else "")
    )
    found = [f for f in out_dir.glob(f"{name}_STC.*") if pat.fullmatch(f.name)]
    return sorted(found, key=lambda f: int(pat.fullmatch(f.name).group(1)))


def formats(conv_dir: Path | None) -> list[dict]:
    """The formats the converter can convert without AI: those with a
    knowledge-database entry whose driver is present and registered.  Read
    from the checkout each time, so formats its AI route adds show up."""
    if conv_dir is None:
        return []
    try:
        reg = set(
            re.findall(
                r'^\s*"(\w+)"\s*:',
                (
                    conv_dir / "conversion-engine" / "main_driver.py"
                ).read_text(),
                re.MULTILINE,
            )
        )
    except OSError:
        return []
    found = []
    for f in sorted((conv_dir / "format-database").glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        fid = d.get("format_id")
        # Written as "name.py" (or a bare name, or a path).
        mod = Path(str(d.get("driver_module") or fid or "")).name
        mod = mod.removesuffix(".py")
        drv = conv_dir / "conversion-engine" / "drivers" / f"{mod}.py"
        if not fid or fid not in reg or not drv.is_file():
            continue
        kind = str(d.get("file_format") or "")
        found.append(
            {
                "id": fid,
                "finder": d.get("halo_finder") or fid,
                "tool": d.get("tree_tool") or "",
                "file": (
                    kind.upper()
                    if kind.lower() in ("hdf5", "ascii")
                    else kind.capitalize()
                ),
            }
        )
    return found


def scan_input(folder: str | Path) -> dict:
    """What's in a tree folder: how many files and bytes, and which known
    format its files look like (a guess, by their names and, for HDF5, the
    datasets inside).  Only a suggestion: the person picks the format."""
    out = {"ok": False, "n": 0, "bytes": 0, "guess": None, "why": ""}
    raw = str(folder or "").strip()
    if not raw:
        out["why"] = "Type the folder that holds the merger trees"
        return out
    p = Path(raw).expanduser()
    if not p.is_dir():
        out["why"] = f"No folder at {p}"
        return out
    files = [
        f for f in p.iterdir() if f.is_file() and not f.name.startswith(".")
    ]
    out["n"] = len(files)
    out["bytes"] = sum(f.stat().st_size for f in files)
    if not files:
        out["why"] = "The folder has no files"
        return out
    out["ok"] = True
    names = [f.name for f in files]
    if any(n.endswith(".AHF_halos") for n in names) and any(
        n.endswith("_croco") for n in names
    ):
        out["guess"] = "ahf_mergetree_ascii"
    elif any(re.fullmatch(r"tree_[\w.]*\.dat", n) for n in names):
        out["guess"] = "rockstar_consistent_trees_ascii"
    else:
        h5 = [f for f in files if f.suffix in (".hdf5", ".h5")]
        if h5:
            try:
                import h5py

                with h5py.File(h5[0], "r") as h:
                    if "TreeHalos" in h and "TreeTable" in h:
                        out["guess"] = "subfind_gadget4_hdf5"
            except Exception:
                pass
        elif any(re.fullmatch(r"trees_\d+\.\d+", n) for n in names):
            out["guess"] = "subfind_lhalotree_binary"
    return out


def _size(n: int) -> str:
    for unit, div in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{n} B"


def assistants(conv_dir: Path | None) -> list[str]:
    """The AI assistant commands the converter supports, in its own order
    of preference (read from its scripts/run_auditor.sh, which picks one
    the same way)."""
    if conv_dir is None:
        return []
    try:
        text = (conv_dir / "scripts" / "run_auditor.sh").read_text()
    except OSError:
        return []
    m = re.search(r"for candidate in ([\w\s-]+?);\s*do", text)
    return m.group(1).split() if m else []


def assistant(conv_dir: Path | None, chosen: str = "") -> str | None:
    """The assistant the AI route runs: the chosen one if it's installed,
    else the first supported one that is."""
    names = assistants(conv_dir)
    if chosen and chosen in names and shutil.which(chosen):
        return chosen
    return next((n for n in names if shutil.which(n)), None)


def write_env(conv_dir: Path, values: dict[str, str]) -> None:
    """Set these keys in the converter's .env (git-ignored), keeping every
    other line as it is (API keys and the person's own settings)."""
    env = conv_dir / ".env"
    try:
        lines = env.read_text().splitlines()
    except OSError:
        lines = []
    left = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip()
        if "=" in line and not line.lstrip().startswith("#") and key in left:
            out.append(f"{key}={left.pop(key)}")
        else:
            out.append(line)
    if left:
        out += ["", "# Set by ViSAGE"] + [f"{k}={v}" for k, v in left.items()]
    env.write_text("\n".join(out) + "\n")


def link_input(conv_dir: Path, name: str, folder: Path) -> Path:
    """The trees as input/<name>/ in the checkout (git-ignored): a link to
    their folder, so nothing is copied.  An old link of that name is
    replaced; a real folder there is left alone (and used as it is)."""
    link = conv_dir / "input" / name
    link.parent.mkdir(exist_ok=True)
    if link.is_symlink():
        link.unlink()
    if not link.exists():
        link.symlink_to(folder.resolve(), target_is_directory=True)
    return link


def new_formats(conv_dir: Path) -> list[str]:
    """Knowledge-database entries the converter has added to the checkout
    but not committed (what an AI route session registers)."""
    try:
        r = subprocess.run(
            ["git", "status", "--porcelain", "--", "format-database"],
            cwd=conv_dir,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [
        Path(line[3:]).stem
        for line in r.stdout.splitlines()
        if line[3:].endswith(".json")
    ]


def _floats(path: Path, limit: int = 5000) -> list[float] | None:
    """A file holding one number per line (comments and blanks skipped),
    or None if it holds anything else or too many lines."""
    vals = []
    try:
        with open(path) as fh:
            for i, raw in enumerate(fh):
                if i > limit:
                    return None
                line = raw.split("#")[0].strip()
                if not line:
                    continue
                vals.append(float(line.split()[0]))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return vals or None


def scale_factors(folder: Path) -> tuple[list[float] | None, str]:
    """The simulation's snapshot scale factors, from what's beside its
    trees: a list file (one scale factor per line, rising, all in (0, 1],
    as SAGE26's FileWithSnapList) or Gadget-4's own table in its tree
    file.  (None, why) when neither is there."""
    if not folder.is_dir():
        return None, "no trees folder"
    files = sorted(f for f in folder.iterdir() if f.is_file())
    small = [f for f in files if f.stat().st_size < 1_000_000]
    # Names that say what they are first (a_list, snap times, ...).
    hint = re.compile(r"a_?list|snap|scale|times|output_list|expansion", re.I)
    for f in sorted(small, key=lambda f: not hint.search(f.name)):
        vals = _floats(f)
        if (
            vals
            and len(vals) >= 2
            and all(0 < v <= 1.0 + 1e-6 for v in vals)
            and all(b > a for a, b in zip(vals, vals[1:], strict=False))
        ):
            return vals, f"from {f.name}"
    for f in files:
        if f.suffix not in (".hdf5", ".h5"):
            continue
        try:
            import h5py

            with h5py.File(f, "r") as h:
                if "TreeTimes" in h:
                    vals = [float(v) for v in h["TreeTimes"][()]]
                    return vals, f"from {f.name} (TreeTimes)"
        except Exception:
            continue
    return None, "no scale-factor list beside the trees"


def tree_header(first: Path) -> dict:
    """What a converted HDF5 tree file says of itself: particle mass
    (1e10 Msun/h), how many files, and the highest snapshot in its first
    trees."""
    out: dict = {}
    try:
        import h5py

        with h5py.File(first, "r") as h:
            a = h["Header"].attrs
            out["part_mass"] = float(a["ParticleMass"])
            out["n_files"] = int(a["NumberOfOutputFiles"])
            snaps = [
                int(h[f"Tree{i}/SnapNum"][()].max())
                for i in range(min(int(a["NtreesPerFile"]), 200))
                if f"Tree{i}/SnapNum" in h
            ]
            if snaps:
                out["max_snap"] = max(snaps)
    except Exception:
        pass
    return out


def sage26_par(template: str, settings: dict[str, str]) -> str:
    """SAGE26's .par for converted trees: the template's physics and
    output choices with the simulation's own settings put in."""
    from visage.wizard.controller import _apply_params

    return _apply_params(
        template, [{"key": k, "value": v} for k, v in settings.items()], "par"
    )


def repeated_keys(par_text: str) -> list[str]:
    """Keys a .par sets more than once (SAGE26 stops on any)."""
    seen: dict[str, int] = {}
    for line in par_text.splitlines():
        code = line.split("%")[0].split()
        if code and not code[0].startswith("->"):
            seen[code[0]] = seen.get(code[0], 0) + 1
    return [k for k, n in seen.items() if n > 1]


def find_python() -> str | None:
    """A Python 3.13 or newer to make the converter's environment with."""
    cands = []
    for v in ("3.13", "3.14", "3.15"):
        cands += [
            f"python{v}",
            f"/opt/homebrew/bin/python{v}",
            f"/usr/local/bin/python{v}",
        ]
    cands += ["python3", sys.executable]
    for c in cands:
        exe = (
            shutil.which(c)
            if not os.path.isabs(c)
            else (c if os.path.isfile(c) else None)
        )
        if not exe:
            continue
        try:
            r = subprocess.run(
                [exe, "-c", "import sys; print(sys.version_info >= (3, 13))"],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if r.stdout.strip() == "True":
            return exe
    return None


def venv_python() -> Path:
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def ready() -> bool:
    return (VENV / _READY).is_file() and venv_python().is_file()


class ConverterMixin:
    """The tree converter's clone, install, setup and run."""

    # ── where it is ──────────────────────────────────────────────────────

    def _find_converter(self) -> Path | None:
        roots = [Path.cwd().parent, Path.cwd(), Path.home()]
        if self._sage26_dir:
            roots.insert(0, self._sage26_dir.parent)
        for root in roots:
            for name in NAMES:
                p = root / name
                if (p / "conversion-engine" / "main_driver.py").is_file():
                    return p
        return None

    def _conv_out(self) -> Path:
        return self._conv_dir / "output" / "visage"

    def _conv_jobs(self) -> list[Path]:
        """ViSAGE's jobs, newest first."""
        if (
            not getattr(self, "_conv_dir", None)
            or not self._conv_out().is_dir()
        ):
            return []
        jobs = list(self._conv_out().glob("*/job.conf"))
        return sorted(jobs, key=lambda p: p.stat().st_mtime, reverse=True)

    # ── install ──────────────────────────────────────────────────────────

    async def _install_converter(self) -> tuple[bool, str]:
        d = getattr(self, "_conv_dir", None)
        if not d:
            return False, "The tree converter isn't cloned yet"
        self._inline_step("Looking for Python 3.13 or newer")
        loop = asyncio.get_running_loop()
        py = await loop.run_in_executor(None, find_python)
        if py is None:
            hint = (
                "brew install python@3.13"
                if sys.platform == "darwin"
                else "install Python 3.13"
            )
            self._emit(
                "The tree converter needs Python 3.13 or newer, and none was "
                f"found. Install one ({hint}), then Install again.",
                "err",
            )
            return False, f"Needs Python 3.13 or newer ({hint})"
        self._emit(f"Using {py}", "out")
        if not venv_python().is_file():
            self._inline_step("Making its Python environment")
            VENV.parent.mkdir(parents=True, exist_ok=True)
            if await self._run_cmd([py, "-m", "venv", VENV]) != 0:
                return False, "Couldn't make its Python environment"
        deps = self._conv_deps(d)
        self._inline_step("Installing its Python packages")
        (VENV / _READY).unlink(missing_ok=True)
        rc = await self._run_cmd(
            [venv_python(), "-m", "pip", "install", "--upgrade", *deps], cwd=d
        )
        if rc != 0:
            return False, "pip install failed"
        (VENV / _READY).write_text(py + "\n")
        n = len(formats(d))
        return True, f"Installed: {n} formats ready to convert"

    @staticmethod
    def _conv_deps(d: Path) -> list[str]:
        """Its packages, from its pyproject.toml."""
        try:
            import tomllib

            with open(d / "pyproject.toml", "rb") as fh:
                deps = tomllib.load(fh)["project"]["dependencies"]
            if deps:
                return list(deps)
        except Exception:
            pass
        return ["numpy", "h5py", "pandas", "matplotlib", "tqdm"]

    # ── setup ────────────────────────────────────────────────────────────

    async def _conv_setup(self) -> None:
        """Load the newest job (or a fresh one) for the setup screen."""
        jobs = self._conv_jobs()
        text = ""
        if jobs:
            try:
                text = self._read_text(jobs[0])
            except OSError:
                text = ""
        if not text:
            text = JOB_TEMPLATE
        self._st.wiz_conv_text = text
        self._refresh_pool("converter")
        vals = self._cfg_values("converter")
        if not str(vals.get("OUTPUT_DIR", {}).get("value", "")).strip():
            self._cfg_set(
                "converter", {"OUTPUT_DIR": str(self._conv_out() / "my_trees")}
            )
        self._st.wiz_conv_input = str(vals.get("INPUT", {}).get("value", ""))
        self._conv_scan = scan_input(self._st.wiz_conv_input)

    def _on_conv_input(self, wiz_conv_input="", **_) -> None:
        """Typing the trees' folder: write it into the job, look at what's
        there and, if the format isn't chosen yet, pick the one it looks
        like."""
        if getattr(self, "_setup_mode", None) != "converter":
            return
        if self._st.wiz_view != "setup":
            return
        raw = str(wiz_conv_input or "").strip()
        vals = self._cfg_values("converter")
        if str(vals.get("INPUT", {}).get("value", "")) == raw:
            return
        new = {"INPUT": str(Path(raw).expanduser()) if raw else ""}
        self._conv_scan = scan_input(raw)
        guess = self._conv_scan.get("guess")
        ids = [f["id"] for f in formats(self._conv_dir)]
        if guess in ids and not str(
            vals.get("FORMAT_ID", {}).get("value", "")
        ):
            new["FORMAT_ID"] = guess
        self._cfg_set("converter", new)
        self._render_setup()

    def _conv_groups(self, vals: dict) -> tuple[list[dict], str, str]:
        """The setup screen's groups, its warning (if any) and its name."""
        v = {k: str(p.get("value", "")).strip() for k, p in vals.items()}
        scan = getattr(self, "_conv_scan", None) or scan_input(v.get("INPUT"))
        groups: list[dict] = []
        found = (
            f"{scan['n']} files · {_size(scan['bytes'])}"
            if scan["ok"]
            else scan["why"]
        )
        fmts = formats(self._conv_dir)
        guess = next((f for f in fmts if f["id"] == scan.get("guess")), None)
        if guess:
            found += f" · these look like {guess['finder']} trees"
        groups.append(
            {
                "title": "Merger trees",
                "kind": "path",
                "items": [],
                "note": found,
                "bad": not scan["ok"],
            }
        )
        ai = v.get("FORMAT_ID") == AI
        cli = assistant(self._conv_dir, v.get("AI_CLI", ""))
        cards = [
            {
                "label": f["finder"],
                "sub": " · ".join(x for x in (f["tool"], f["file"]) if x)
                + (" · matches the files" if guess is f else ""),
                "value": f"su:fmt:{f['id']}",
                "on": v.get("FORMAT_ID") == f["id"],
            }
            for f in fmts
        ]
        cards.append(
            {
                "label": "Something else",
                "sub": (
                    "An AI assistant works out the format with you"
                    if cli
                    else "Needs an AI assistant the converter supports "
                    "(none is installed)"
                ),
                "value": f"su:fmt:{AI}",
                "on": ai,
                "off": not cli,
            }
        )
        groups.append(
            {
                "title": "Their format",
                "kind": "cards",
                "items": cards,
                "note": (
                    "The converter's AI route runs in the terminal: it reads "
                    "the files, maps them to SAGE's fields, tests, converts "
                    "and checks, and asks you to approve each stage. You "
                    "type your answers in the terminal."
                    if ai
                    else ""
                ),
            }
        )
        if ai:
            note = ""
            if not self._status.get("converter", {}).get("ready"):
                note = "The tree converter isn't installed yet: use Install first."
            name = Path(v.get("OUTPUT_DIR") or "my_trees").name
            return groups, note, name
        groups.append(
            {
                "title": "Write them as",
                "kind": "cards",
                "items": [
                    {
                        "label": title,
                        "sub": f"SAGE26 TreeType {tree_type}",
                        "value": f"su:ofmt:{val}",
                        "on": (v.get("OUTPUT_FORMAT") or "lhalo_hdf5") == val,
                    }
                    for val, title, tree_type in OUTPUT_FORMATS
                ],
            }
        )
        n_files = int(_num(v.get("N_OUTPUT_FILES", "1")) or 1)
        groups.append(
            {
                "title": "Split over",
                "kind": "chips",
                "items": [
                    {
                        "label": f"{n} file" + ("s" if n > 1 else ""),
                        "value": f"su:nfiles:{n}",
                        "on": n == n_files,
                    }
                    for n in FILE_COUNTS
                ],
            }
        )
        test = bool(_num(v.get("N_TREES", "")))
        groups.append(
            {
                "title": "How much",
                "kind": "cards",
                "items": [
                    {
                        "label": "Every tree",
                        "sub": "The full conversion",
                        "value": "su:ntrees:0",
                        "on": not test,
                    },
                    {
                        "label": "Quick test",
                        "sub": f"The first {TEST_TREES} trees, to check it works",
                        "value": f"su:ntrees:{TEST_TREES}",
                        "on": test,
                    },
                ],
            }
        )
        note = ""
        if not self._status.get("converter", {}).get("ready"):
            note = "The tree converter isn't installed yet: use Install first."
        elif not fmts:
            note = "The converter lists no formats: Install again."
        name = Path(v.get("OUTPUT_DIR") or "my_trees").name
        return groups, note, name

    async def _conv_choose(self, what: str) -> bool:
        """A setup button of the converter's; True when it was one."""
        if what.startswith("fmt:"):
            self._cfg_set("converter", {"FORMAT_ID": what[len("fmt:") :]})
        elif what.startswith("ofmt:"):
            self._cfg_set("converter", {"OUTPUT_FORMAT": what[len("ofmt:") :]})
        elif what.startswith("nfiles:"):
            self._cfg_set(
                "converter", {"N_OUTPUT_FILES": what[len("nfiles:") :]}
            )
        elif what.startswith("ntrees:"):
            n = int(what[len("ntrees:") :])
            self._cfg_set("converter", {"N_TREES": str(n) if n else ""})
        else:
            return False
        return True

    def _conv_name_values(self, name: str) -> dict:
        vals = self._cfg_values("converter")
        od = str(vals.get("OUTPUT_DIR", {}).get("value", "")).rstrip("/")
        parent = str(Path(od).parent) if od else str(self._conv_out())
        return {"OUTPUT_DIR": str(Path(parent) / name)}

    def _conv_taken(self) -> list[str]:
        return [p.parent.name for p in self._conv_jobs()]

    # ── run ──────────────────────────────────────────────────────────────

    async def _step_conv_run(self) -> None:
        d = self._conv_dir
        vals = {
            k: str(p.get("value", "")).strip()
            for k, p in self._cfg_values("converter").items()
        }
        problems = []
        if not ready():
            problems.append("the tree converter isn't installed (Install)")
        if not scan_input(vals.get("INPUT")).get("ok"):
            problems.append(
                "no merger trees at " + (vals.get("INPUT") or "(no folder)")
            )
        if vals.get("FORMAT_ID") not in [f["id"] for f in formats(d)]:
            problems.append("no format chosen")
        if not vals.get("OUTPUT_DIR"):
            problems.append("no output folder")
        if problems:
            self._emit(
                "Can't convert yet: " + "; ".join(problems) + ".", "err"
            )
            self._last_rc = 1
            return
        out_dir = Path(vals["OUTPUT_DIR"]).expanduser()
        if not out_dir.is_absolute():
            out_dir = d / out_dir
        vals["OUTPUT_DIR"] = str(out_dir)
        name = out_dir.name
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            self._write_unix_text(
                out_dir / "job.conf", str(self._st.wiz_conv_text or "")
            )
            toml = out_dir / "job.toml"
            self._write_unix_text(toml, job_toml(name, vals))
        except OSError as exc:
            self._emit(f"Couldn't write the job: {exc}", "err")
            self._last_rc = 1
            return
        # Files a run before this one under the same name wrote go first,
        # so the new trees aren't mixed with old ones.
        fmt = vals.get("OUTPUT_FORMAT") or "lhalo_hdf5"
        for old in output_files(name, out_dir, fmt):
            old.unlink(missing_ok=True)
        self._emit(f"Job written to {toml}", "ok")
        self._conv_last = {"name": name, "dir": out_dir, "fmt": fmt}
        self._st.wiz_step = 4
        await self._run_cmd(
            [venv_python(), "runner/batch_runner.py", toml], cwd=d
        )

    def _conv_parse(self, run: dict, line: str) -> None:
        if "Driver imported" in line or "Conversion started" in line:
            run["stage"] = max(run["stage"], 1)
        m = re.search(r"(\d+)%\|", line)
        if m:
            run["stage"] = max(run["stage"], 1)
            run["pct"] = float(m.group(1))
        if "Conversion complete" in line:
            run["stage"], run["pct"] = 2, 100.0
        m = re.search(r"Summary: (\d+)/(\d+) jobs succeeded", line)
        if m and m.group(1) != m.group(2):
            run["error_line"] = "The conversion failed"

    def _conv_finish(self) -> list[dict]:
        """After a good run: what was written (the files' count and size),
        and the way on to SAGE26."""
        last = getattr(self, "_conv_last", None)
        if not last:
            return []
        self._st.wiz_step = 5
        files = output_files(last["name"], last["dir"], last["fmt"])
        if files:
            size = sum(f.stat().st_size for f in files)
            self._emit(
                f"Wrote {len(files)} tree file"
                + ("s" if len(files) > 1 else "")
                + f" ({_size(size)}) to {last['dir']}",
                "ok",
            )
            return [self._conv_sage26_choice()]
        return []

    @staticmethod
    def _conv_sage26_choice() -> dict:
        return {
            "label": "Run SAGE26 on these trees",
            "value": "conv_sage26",
            "icon": "mdi-play",
            "primary": True,
            "disabled": False,
        }

    # ── on to SAGE26 ─────────────────────────────────────────────────────

    async def _conv_handoff(self) -> None:
        """SAGE26's setup for the trees just converted: a .par of the run's
        name (in SAGE26's input/), from SAGE26's own with the simulation's
        settings put in, and a snapshot list beside the trees.  What the
        converter couldn't know is listed on the setup screen."""
        last = getattr(self, "_conv_last", None)
        sage = self._sage26_dir
        if not last or sage is None:
            self._emit("SAGE26 isn't installed: install it first.", "err")
            return
        name, out_dir, fmt = last["name"], last["dir"], last["fmt"]
        files = output_files(name, out_dir, fmt)
        vals = {
            k: str(p.get("value", "")).strip()
            for k, p in self._cfg_values("converter").items()
        }
        folder = Path(vals.get("INPUT") or "").expanduser()
        notes: list[str] = []
        settings = {
            "TreeName": f"{name}_STC",
            "TreeType": fmt,
            "SimulationDir": f"{out_dir}/",
            "FirstFile": "0",
            "LastFile": str(len(files) - 1),
            "NumSimulationTreeFiles": str(len(files)),
            "OutputDir": f"output/{name}/",
            # Every snapshot: the template's list is its own simulation's.
            "NumOutputs": "-1",
        }
        # Snapshot list.
        scales, src = scale_factors(folder)
        if scales is None and vals.get("FORMAT_ID", "").startswith("rockstar"):
            scales, src = await self._conv_ct_scales(folder, out_dir, name)
        alist = out_dir / f"{name}.a_list"
        head = tree_header(files[0]) if fmt == "lhalo_hdf5" else {}
        if scales:
            alist.write_text("".join(f"{a:.8f}\n" for a in scales))
            settings["FileWithSnapList"] = str(alist)
            settings["LastSnapShotNr"] = str(len(scales) - 1)
            top = head.get("max_snap")
            if top is not None and top > len(scales) - 1:
                notes.append(
                    f"the trees reach snapshot {top} but the list ({src}) "
                    f"has {len(scales)}"
                )
        else:
            notes.append(
                f"snapshot list: {src}; set FileWithSnapList and "
                "LastSnapShotNr"
            )
        # Particle mass: SAGE26 insists on the file's own value.
        if "part_mass" in head:
            settings["PartMass"] = f"{head['part_mass']:.8g}"
            if not vals.get("PARTICLE_MASS_MSUN_PER_H"):
                notes.append(
                    f"particle mass {head['part_mass']:.4g} (1e10 Msun/h) "
                    "was estimated by the converter: if you know it, set it "
                    "in the converter's All settings and convert again"
                )
        elif vals.get("PARTICLE_MASS_MSUN_PER_H"):
            pm = (_num(vals["PARTICLE_MASS_MSUN_PER_H"]) or 0) / 1e10
            settings["PartMass"] = f"{pm:.8g}"
        else:
            notes.append("particle mass unknown: set PartMass")
        # Cosmology and box: what the job set; the rest is the template's.
        given = {
            "Omega": vals.get("OMEGA_M"),
            "OmegaLambda": vals.get("OMEGA_L"),
            "Hubble_h": vals.get("H0"),
            "BoxSize": vals.get("BOX_SIZE_MPC_PER_H"),
        }
        settings.update({k: v for k, v in given.items() if v})
        templ = self._conv_template()
        unset = [k for k, v in given.items() if not v]
        if unset:
            notes.append(
                ", ".join(unset)
                + f" are still {templ.name}'s values: check them"
            )
        twice = repeated_keys(self._read_text(templ))
        if twice:
            notes.append(
                f"{templ.name} sets {', '.join(twice)} more than once, which "
                "SAGE26 refuses: keep one of each (All settings)"
            )
        par = sage / "input" / f"{name}.par"
        try:
            par.write_text(sage26_par(self._read_text(templ), settings))
        except OSError as exc:
            self._emit(f"Couldn't write {par}: {exc}", "err")
            return
        self._conv_handoff_info = {"par": par, "notes": notes}
        self._emit(f"SAGE26 parameter file: {par}", "ok")
        for n in notes:
            self._emit(f"  check: {n}", "warn")
        self._par_path = par
        self._set_flow("sage26")
        await self._show_setup("sage26")

    def _conv_template(self) -> Path:
        """The .par a converted run starts from: SAGE26's millennium.par,
        else its most recent."""
        sage = self._sage26_dir
        mill = sage / "input" / "millennium.par"
        if mill.is_file():
            return mill
        pars = self._find_par_files()
        return max(pars, key=lambda q: q.stat().st_mtime)

    async def _conv_ct_scales(
        self, folder: Path, out_dir: Path, name: str
    ) -> tuple[list[float] | None, str]:
        """Consistent Trees files carry each halo's scale factor: the
        converter's own extract_snaplist.py reads them out (it streams the
        first tree file, which takes a while for a big one)."""
        trees = sorted(folder.glob("tree_*.dat"))
        if not trees:
            return None, "no tree_*.dat to read the scale factors from"
        out = out_dir / f"{name}.ct_scales"
        self._st.wiz_view = "term"
        self._emit(
            f"Reading the snapshots' scale factors from {trees[0].name} ...",
            "info",
        )
        rc = await self._run_cmd(
            [
                venv_python(),
                "scripts/extract_snaplist.py",
                "ascii",
                "--input",
                trees[0],
                "--out",
                out,
            ],
            cwd=self._conv_dir,
        )
        vals = _floats(out) if rc == 0 else None
        out.unlink(missing_ok=True)
        if not vals:
            return None, "couldn't read them from the tree files"
        return vals, f"from {trees[0].name}"

    # ── the AI route ─────────────────────────────────────────────────────

    async def _conv_ai_run(self) -> None:
        """A format the converter doesn't know: its AI route, in the full
        terminal, with typing passed through to it."""
        import tempfile

        d = self._conv_dir
        vals = {
            k: str(p.get("value", "")).strip()
            for k, p in self._cfg_values("converter").items()
        }
        self._run = None  # not a progress-screen run
        self._st.wiz_view = "term"
        self._st.wiz_mode = "converter"
        self._st.wiz_step = 4
        self._wiz_buf = bytearray()
        self._push_bytes(b"\x1b[2J\x1b[3J\x1b[H")
        self._emit("ViSAGE  ::  Tree converter (AI route)", "title")
        self._emit("=" * 52, "sep")
        back = [self._mode_back_choice("converter")]
        folder = Path(vals.get("INPUT") or "").expanduser()
        cli = assistant(d, vals.get("AI_CLI", ""))
        problems = []
        if not ready():
            problems.append("the tree converter isn't installed (Install)")
        if not scan_input(folder).get("ok"):
            problems.append(f"no merger trees at {folder}")
        if cli is None:
            problems.append(
                "no AI assistant the converter supports is installed "
                "(its README lists them)"
            )
        if problems:
            self._emit("Can't start: " + "; ".join(problems) + ".", "err")
            self._set_choices(back)
            return
        name = Path(vals.get("OUTPUT_DIR") or "my_trees").name
        try:
            link = link_input(d, name, folder)
            env_vals = {"PYTHON_BIN": str(venv_python())}
            sage = self._locate_sage_bin()
            if sage is not None:
                # Its test stage then runs SAGE on the converted trees.
                env_vals["SAGE_BINARY_PATH"] = str(sage)
            write_env(d, env_vals)
        except OSError as exc:
            self._emit(f"Couldn't prepare the converter: {exc}", "err")
            self._set_choices(back)
            return
        self._conv_ai_name = name
        before = set(new_formats(d))
        self._emit(f"Trees: {folder}  (linked as input/{name}/)", "out")
        self._emit(f"Converted trees go to {d / 'output'}", "out")
        self._emit(
            "Click in the terminal and type your answers there. It asks you "
            "to approve each stage; Cancel stops it.",
            "info",
        )
        self._emit("", "info")
        # Plots cache matplotlib's fonts: in a temporary folder, as the
        # assistant's shell may write only in the checkout and there.
        mpl = Path(tempfile.gettempdir()) / "visage-converter-mpl"
        env = {"MPLCONFIGDIR": str(mpl), "PYTHON_BIN": str(venv_python())}
        prompt = (
            f"Convert the merger trees in input/{name}/ into SAGE "
            "LHaloTree files."
        )
        self._st.wiz_term_input = True
        self._st.flush()
        try:
            rc = await self._run_cmd([cli, prompt], cwd=d, env=env)
        finally:
            self._st.wiz_term_input = False
            self._st.flush()
        self._emit("", "info")
        files = sorted((d / "output").glob(f"{name}_STC.*"))
        if files:
            size = sum(f.stat().st_size for f in files)
            self._emit(
                f"Converted trees: {len(files)} file"
                + ("s" if len(files) > 1 else "")
                + f" ({_size(size)}) in {d / 'output'}",
                "ok",
            )
        added = [f for f in new_formats(d) if f not in before]
        if added:
            self._emit(
                "New format added to the converter: "
                + ", ".join(added)
                + ". It's in the checkout, not yet committed: commit it to "
                "your fork to keep it.",
                "warn",
            )
        if link.is_symlink():
            self._emit(f"(input/{name} is a link to {folder})", "out")
        if rc not in (0, None) and not files:
            self._emit(f"The session ended (exit code {rc}).", "warn")
        self._st.wiz_step = 5
        self._set_choices(back)
