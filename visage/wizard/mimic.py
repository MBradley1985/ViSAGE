"""MIMIC in Launch Mode: Darren Croton's modular SAGE framework
(github.com/darrencroton/mimic), cloned, built and run like the other
tools. ViSAGE never changes its checkout.

MIMIC builds one program per model package and simulation. ViSAGE keeps
each as build/visage/mimic-<package>-<simulation> (MIMIC ignores build/),
and writes its own run files, output and .par files under output/visage/
(MIMIC ignores output/). A run file starts as the package's own one for
that simulation, comments and all; the setup screen edits its parameters
and turns its physics modules on and off. MIMIC runs on trees already on
this machine (SAGE26's or its own), its output is converted for ViSAGE
(visage.io.mimic_hdf5), and the run opens as any other model.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import time
from pathlib import Path

import yaml

from visage.io import mimic_hdf5
from visage.wizard import mimic_pipeline as mp

MIMIC_REPO = "https://github.com/darrencroton/mimic.git"
FOLDER = "mimic"
NAMES = ("mimic", "MIMIC")

# Model packages: name, title, what it is.
PACKAGES = (
    ("sage16", "SAGE16", "The published SAGE (Croton et al. 2016)"),
    ("sage26", "SAGE26", "SAGE26, built from MIMIC's modules"),
    ("halos-only", "Halos only", "Dark-matter haloes, no galaxy physics"),
    (
        "hod",
        "HOD",
        "Galaxies placed in haloes by a halo occupation distribution, "
        "with positions but no masses",
    ),
    (
        "sham",
        "SHAM",
        "Stellar masses matched to halo rank from an observed mass function",
    ),
)
# Packages whose run file's own output snapshots are kept (SHAM's target
# holds only at low redshift, and MIMIC refuses snapshots outside it).
OWN_SNAPSHOTS = ("sham",)
# Simulations ViSAGE can open (its halo reader takes these tree types),
# and where SAGE26 keeps the same trees (folder, tree name).
SIMS = {
    "mini-millennium": (
        "mini-Millennium",
        "input/millennium/trees",
        "trees_063",
    ),
    "millennium": ("Millennium", "input/millennium/trees", "trees_063"),
    "micro-uchuu": (
        "micro-Uchuu",
        "input/microuchuu/trees/lhalo-binary-mergertree",
        "tree_49",
    ),
    "micro-uchuu-ascii": (
        "micro-Uchuu (text trees)",
        "input/microuchuu/trees",
        "tree_0_0_0.dat",
    ),
    "mini-uchuu": ("mini-Uchuu", "", ""),
}
TREE_TYPES = ("lhalo_binary", "consistent_trees_ascii")
# How MIMIC walks the trees: value, label, what it means.
ORDERS = (
    ("vertical", "Tree by tree", "Each merger tree from its leaves to z = 0"),
    (
        "horizontal",
        "Snapshot by snapshot",
        "The whole box one snapshot at a time, from trees MIMIC converts once",
    ),
)
_TOP = re.compile(r"^([A-Za-z_]\w*):")


def set_key(text: str, section: str, key: str, value: str) -> str:
    """Set `section: key: value` in a run file's text, keeping everything
    else; adds the key (or the section) when missing."""
    lines = text.splitlines()
    start = next(
        (i for i, s in enumerate(lines) if s.rstrip() == f"{section}:"), None
    )
    if start is None:
        lines += ["", f"{section}:", f"  {key}: {value}"]
        return "\n".join(lines) + "\n"
    end = next(
        (i for i in range(start + 1, len(lines)) if _TOP.match(lines[i])),
        len(lines),
    )
    pat = re.compile(rf"^(\s+){re.escape(key)}:(\s*)([^#]*?)(\s*#.*)?$")
    for i in range(start + 1, end):
        m = pat.match(lines[i])
        if m:
            lines[i] = f"{m.group(1)}{key}:{m.group(2) or ' '}{value}" + (
                m.group(4) or ""
            )
            return "\n".join(lines) + "\n"
    lines.insert(start + 1, f"  {key}: {value}")
    return "\n".join(lines) + "\n"


# Short words a module name spells in capitals.
_CAPS = {"ffb": "FFB", "sfr": "SFR", "cgm": "CGM", "agn": "AGN", "bh": "BH"}


def pretty_module(name: str) -> str:
    """sage26_apply_cooling -> Apply cooling; ffb -> FFB."""
    words = re.sub(r"^sage\d*_", "", name).split("_")
    words = [_CAPS.get(w, w) for w in words]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


class MimicMixin:
    """Find, install, set up and run MIMIC."""

    # ── where things are ─────────────────────────────────────────────────

    def _find_mimic(self) -> Path | None:
        roots = [Path.cwd().parent, Path.cwd(), Path.home()]
        if self._sage26_dir:
            roots.insert(0, self._sage26_dir.parent)
        for root in roots:
            for name in NAMES:
                p = root / name
                if (p / "models").is_dir() and (p / "src" / "core").is_dir():
                    return p
        return None

    def _mimic_bin(self, pkg: str, sim: str) -> Path:
        return self._mimic_dir / "build" / "visage" / f"mimic-{pkg}-{sim}"

    def _mimic_ready(self) -> bool:
        d = getattr(self, "_mimic_dir", None)
        return bool(d) and any((d / "build" / "visage").glob("mimic-*-*"))

    def _mimic_out(self) -> Path:
        return self._mimic_dir / "output" / "visage"

    def _mimic_models(self) -> list[dict]:
        """Every MIMIC box ViSAGE made: its .par and converted file (in the
        run's visage/ folder; a box made before that, beside MIMIC's own
        files)."""
        if not getattr(self, "_mimic_dir", None):
            return []
        out = self._mimic_out()
        if not out.is_dir():
            return []
        found = []
        for par in sorted(out.glob("*.par")):
            run = out / par.stem
            for hdf5 in (mimic_hdf5.converted(run), run / "model_0.hdf5"):
                if hdf5.is_file():
                    found.append({"name": par.stem, "par": par, "hdf5": hdf5})
                    break
        return found

    def _mimic_info(self, sim: str) -> dict:
        path = self._mimic_dir / "simulations" / sim / "simulation_info.yaml"
        return yaml.safe_load(path.read_text())

    def _mimic_order(self) -> str:
        pick = getattr(self, "_mimic_pick", None) or {}
        return pick.get("order", "vertical")

    def _mimic_package_sim(self, sim: str, order: str | None = None) -> str:
        """MIMIC's simulation package for `sim` walked in `order`: the
        horizontal one is its own package (`<sim>-horizontal`)."""
        order = order or self._mimic_order()
        return f"{sim}-horizontal" if order == "horizontal" else sim

    def _mimic_runfile(
        self, pkg: str, sim: str, order: str | None = None
    ) -> Path | None:
        """The package's run file for `sim`: its real-data one where it has
        one, never one that reads MIMIC's test fixtures; None without."""
        name = self._mimic_package_sim(sim, order)
        folder = self._mimic_dir / "models" / pkg / "input"
        for path in (
            folder / f"{pkg}_{name}-realdata.yaml",
            folder / f"{pkg}_{name}.yaml",
        ):
            if path.is_file() and not _reads_fixture(path.read_text()):
                return path
        return None

    def _mimic_hz_dir(self, sim: str) -> Path:
        """Where ViSAGE keeps MIMIC's horizontal dataset of `sim`."""
        return self._mimic_out() / "horizontal" / sim

    def _mimic_hz_ready(self, sim: str) -> bool:
        d = self._mimic_hz_dir(sim)
        return (d / "forests.h5").is_file() and (d / "visage.source").is_file()

    def _mimic_trees(self, sim: str) -> dict | None:
        """The run's input with its trees found on this machine (MIMIC's
        own folder first, then SAGE26's), or None."""
        try:
            inp = dict(self._mimic_info(sim)["input"])
        except (OSError, KeyError, TypeError):
            return None
        if inp.get("tree_type") not in TREE_TYPES:
            return None
        places = [(self._mimic_dir / inp["simulation_dir"], inp["tree_name"])]
        _label, s26, s26_name = SIMS[sim]
        if s26 and self._sage26_dir:
            places.append((self._sage26_dir / s26, s26_name))
        for folder, name in places:
            if inp["tree_type"] == "lhalo_binary":
                files = [
                    folder / f"{name}.{i}"
                    for i in range(inp["first_file"], inp["last_file"] + 1)
                ]
            else:
                files = [folder / name]
            if all(f.is_file() for f in files):
                inp.update(simulation_dir=folder, tree_name=name)
                inp["snapshot_list_file"] = (
                    self._mimic_dir / inp["snapshot_list_file"]
                )
                return inp
        return None

    # ── install ──────────────────────────────────────────────────────────

    async def _install_mimic(self) -> tuple[bool, str]:
        """Its libraries (libyaml, HDF5), then one build to prove it."""
        import sys

        d = getattr(self, "_mimic_dir", None)
        if not d:
            return False, "MIMIC isn't cloned yet"
        if sys.platform == "darwin":
            brew = shutil.which("brew") or (
                "/opt/homebrew/bin/brew"
                if Path("/opt/homebrew/bin/brew").is_file()
                else None
            )
            if brew:
                self._inline_step("Checking libyaml and HDF5")
                missing = []
                if await self._run_quiet([brew, "list", "libyaml"]) != 0:
                    missing.append("libyaml")
                hdf5 = [
                    await self._run_quiet([brew, "list", f])
                    for f in ("hdf5", "hdf5-mpi")
                ]
                if all(rc != 0 for rc in hdf5):
                    missing.append("hdf5")
                if missing:
                    self._inline_step("Installing " + ", ".join(missing))
                    if await self._run_cmd([brew, "install", *missing]) != 0:
                        return False, "Homebrew couldn't install " + ", ".join(
                            missing
                        )
        if not await self._mimic_build("sage16", "mini-millennium"):
            return False, "Compiling failed"
        return True, "Installed: MIMIC compiled (SAGE16, mini-Millennium)"

    def _mimic_commit(self) -> str:
        rc, out = self._toolchain.capture(
            ["git", "rev-parse", "HEAD"], self._mimic_dir
        )
        return out.strip() if rc == 0 else ""

    async def _mimic_build(self, pkg: str, sim: str) -> bool:
        """Compile MIMIC for one package and simulation, unless that build
        is already there for the checkout as it stands."""
        binary = self._mimic_bin(pkg, sim)
        stamp = binary.with_suffix(".commit")
        commit = self._mimic_commit()
        if binary.is_file() and stamp.is_file():
            if stamp.read_text().strip() == commit:
                return True
        d = self._mimic_dir
        say = f"Compiling MIMIC for {pkg} on {sim}"
        if getattr(self, "_inline", None):
            self._inline_step(say)
        else:
            self._emit(say, "info")
        from visage import system

        cmd = ["make", f"-j{system.workers()}"]
        cmd += [f"MODEL={pkg}", f"SIMULATION={sim}"]
        # Homebrew's HDF5 is often the MPI build, whose headers need MPI.
        if shutil.which("mpicc"):
            cmd.append("USE-MPI=yes")
        if await self._run_cmd(cmd, cwd=d) != 0:
            return False
        if not (d / "mimic").is_file():
            return False
        binary.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(d / "mimic", binary)
        stamp.write_text(commit)
        return True

    # ── builder: tabs of run files ───────────────────────────────────────

    def _mimic_sims(self, pkg: str, order: str | None = None) -> list[str]:
        return [
            s for s in SIMS if self._mimic_runfile(pkg, s, order) is not None
        ]

    def _mb_lib(self) -> dict:
        pkg = self._mimic_pick["pkg"]
        return mp.library(self._mimic_dir / "models" / pkg)

    def _mb_default(self) -> str:
        p = self._mimic_pick
        return self._mimic_runfile(p["pkg"], p["sim"]).read_text()

    def _mimic_load(self, pkg: str, sim: str) -> None:
        """Start over from the package's own run file: one tab, the base."""
        self._mimic_pick = {
            "pkg": pkg,
            "sim": sim,
            "order": self._mimic_order(),
        }
        self._mb_tabs = [{"label": "Base", "text": self._mb_default()}]
        self._mb_cur = 0
        self._mb_sel = None
        self._st.wiz_mimic_text = self._mb_tabs[0]["text"]
        self._st.wiz_setup_name = _auto_name(pkg, sim)

    def _mb_use_sim(self, sim: str) -> None:
        """Another simulation for every tab, keeping each tab's physics:
        the new run file with the old `modules:` block."""
        self._mb_save()
        old = self._mimic_pick["sim"]
        pkg = self._mimic_pick["pkg"]
        self._mimic_pick["sim"] = sim
        # A name still as it was made follows the simulation.
        if self._mimic_name() == _auto_name(pkg, old):
            self._st.wiz_setup_name = _auto_name(pkg, sim)
        fresh = self._mb_default()
        for tab in self._mb_tabs:
            tab["text"] = _swap_modules(fresh, tab["text"])
        self._st.wiz_mimic_text = self._mb_tabs[self._mb_cur]["text"]

    def _mb_use_order(self, order: str) -> None:
        """Walk the trees the other way for every tab: the package's run
        file for that order, keeping each tab's physics."""
        pkg, sim = self._mimic_pick["pkg"], self._mimic_pick["sim"]
        sims = self._mimic_sims(pkg, order)
        if not sims:
            return
        self._mb_save()
        self._mimic_pick["order"] = order
        if sim not in sims:
            have = [s for s in sims if self._mimic_trees(s)]
            self._mimic_pick["sim"] = (have or sims)[0]
        fresh = self._mb_default()
        for tab in self._mb_tabs:
            tab["text"] = _swap_modules(fresh, tab["text"])
        self._st.wiz_mimic_text = self._mb_tabs[self._mb_cur]["text"]

    def _mb_save(self) -> None:
        """Keep the text being edited in its tab."""
        tabs = getattr(self, "_mb_tabs", None)
        if tabs:
            tabs[self._mb_cur]["text"] = str(self._st.wiz_mimic_text or "")

    async def _mimic_setup(self) -> None:
        if not getattr(self, "_mb_tabs", None):
            sims = self._mimic_sims("sage16")
            have = [s for s in sims if self._mimic_trees(s)]
            self._mimic_load("sage16", (have or sims)[0])
        loop = asyncio.get_running_loop()
        self._mimic_mpi = await loop.run_in_executor(
            None, self._mimic_mpi_info
        )
        if not hasattr(self, "_mimic_np"):
            self._mimic_np = 1  # until the counts are known (_mb_render)

    def _mimic_mpi_info(self) -> dict:
        info = {"ok": False, "max": 1, "openmpi": False}
        tc = self._toolchain
        rc, out = tc.capture(["sh", "-c", "command -v mpirun"], None)
        if rc != 0 or not out.strip() or not shutil.which("mpicc"):
            return info
        info["max"] = os.cpu_count() or 1
        rc, out = tc.capture(["mpirun", "--version"], None)
        info["openmpi"] = "Open MPI" in out or "OpenRTE" in out
        info["ok"] = info["max"] > 1
        return info

    def _mb_show(self) -> None:
        self._mb_save()
        self._setup_mode = "mimic"
        self._mb_render()
        # All settings shows the tab being built, under this title.
        tab = self._mb_tabs[self._mb_cur]["label"]
        many = len(self._mb_tabs) > 1
        self._st.wiz_setup = {
            "mode": "mimic",
            "title": f"Build a model · {tab}" if many else "Build a model",
            "back_label": "MIMIC",
            "accent": "#2dbeba",
            "accent2": "#1e3754",
            "groups": [],
            "run_label": self._st.wiz_mb["run_label"],
            "note": "",
            "taken": [],
        }
        self._st.wiz_view = "mimic"
        self._st.wiz_mode = "mimic"
        self._st.wiz_step = 3
        self._set_choices([])

    @staticmethod
    def _mb_params(text: str) -> dict:
        from visage.wizard.controller import _parse_params

        return {p["key"]: p for p in _parse_params(text, "yaml")}

    def _mb_changes(self, i: int) -> list[str]:
        """What tab i changes: from the base, or the base from the package
        as it ships."""
        base = self._mb_default() if i == 0 else self._mb_tabs[0]["text"]
        out = mp.changes(
            base,
            self._mb_tabs[i]["text"],
            lambda t: {k: p["value"] for k, p in self._mb_params(t).items()},
        )
        return [_words(c) for c in out]

    def _mb_box_names(self) -> list[str]:
        name = self._mimic_name()
        if len(self._mb_tabs) == 1:
            return [name]
        return [f"{name}_{_slug(t['label'])}" for t in self._mb_tabs]

    def _mb_render(self) -> None:
        pkg, sim = self._mimic_pick["pkg"], self._mimic_pick["sim"]
        text = str(self._st.wiz_mimic_text or "")
        lib = self._mb_lib()
        sel = getattr(self, "_mb_sel", None)
        stages = mp.stages(text)
        st_items = []
        used = set()
        for st in stages:
            items = []
            for it in st["items"]:
                used.add(it["name"])
                items.append(
                    {
                        "label": pretty_module(it["name"]),
                        "mode": mp.MODES.get(it["mode"], it["mode"]),
                        "on": it["on"],
                        "line": it["line"],
                        "sel": bool(sel) and sel["line"] == it["line"],
                    }
                )
            st_items.append(
                {
                    "key": st["key"],
                    "title": st["title"],
                    "sub": st["sub"],
                    "items": items,
                }
            )
        libs = [
            {
                "name": n,
                "label": pretty_module(n),
                "used": n in used,
                "sel": bool(sel) and sel["name"] == n,
            }
            for n in sorted(lib, key=pretty_module)
        ]
        horizontal = self._mimic_order() == "horizontal"
        sims = []
        for s in self._mimic_sims(pkg):
            trees = self._mimic_trees(s)
            box = self._mimic_info(s)["simulation"]["box_size"]["value"]
            sub = f"{box:g} Mpc/h" if trees else "trees not found"
            if trees and horizontal and not self._mimic_hz_ready(s):
                sub += " · trees converted first"
            sims.append(
                {
                    "label": SIMS[s][0],
                    "sub": sub,
                    "value": s,
                    "on": s == sim,
                    "dim": not trees,
                }
            )
        orders = [
            {
                "label": label,
                "sub": "",
                "tip": tip,
                "value": o,
                "on": o == self._mimic_order(),
                "dim": not self._mimic_sims(pkg, o),
            }
            for o, label, tip in ORDERS
        ]
        problems = []
        for tab in self._mb_tabs:
            for p in mp.check(tab["text"], lib):
                where = f"{tab['label']}: " if len(self._mb_tabs) > 1 else ""
                problems.append(where + _words(p))
        trees = self._mimic_trees(sim)
        on = sum(it["on"] for st in stages for it in st["items"])
        off = sum(not it["on"] for st in stages for it in st["items"])
        check = (
            problems[0]
            if problems
            else (
                f"Pipeline checked: {on} modules on"
                + (f", {off} off" if off else "")
                + ". MIMIC checks the rest when it starts."
            )
        )
        mpi = getattr(self, "_mimic_mpi", None) or {}
        nps = []
        if mpi.get("ok") and trees:
            # Vertical runs share out tree files, horizontal ones forests.
            files = trees["last_file"] - trees["first_file"] + 1
            top = min(mpi["max"], 8 if horizontal else files)
            counts = sorted(
                {1, top} | {2**k for k in range(1, 8) if 2**k < top}
            )
            if not getattr(self, "_mimic_np_chosen", False):
                # Unless chosen: as SAGE26, the most the full-speed
                # cores take.
                from visage import system

                self._mimic_np = max(
                    n for n in counts if n <= system.fast_cores()
                )
            for n in counts:
                nps.append(
                    {
                        "label": "1 process" if n == 1 else f"{n} processes",
                        "value": n,
                        "on": n == self._mimic_np,
                    }
                )
        note = ""
        if not trees:
            note = "No trees for this simulation here: pick another."
        elif horizontal and not self._mimic_hz_ready(sim):
            note = (
                "MIMIC converts these trees for snapshot-by-snapshot runs "
                "first (once)."
            )
        elif not self._mimic_bin(pkg, self._mimic_package_sim(sim)).is_file():
            note = "MIMIC compiles this model first (a few seconds)."
        taken = [
            n
            for n in self._mb_box_names()
            if any(m["name"] == n for m in self._mimic_models())
        ]
        n_tabs = len(self._mb_tabs)
        self._st.wiz_mb = {
            "pkg_title": {p: t for p, t, _ in PACKAGES}[pkg],
            "pkgs": [
                {"label": t, "sub": "", "tip": d, "value": p, "on": p == pkg}
                for p, t, d in PACKAGES
            ],
            "sims": sims,
            "orders": orders,
            "tabs": [
                {
                    "label": t["label"],
                    "on": i == self._mb_cur,
                    "n": len(self._mb_changes(i)) if i else 0,
                }
                for i, t in enumerate(self._mb_tabs)
            ],
            "cur": self._mb_cur,
            "tab_name": self._mb_tabs[self._mb_cur]["label"],
            "stages": st_items,
            "lib": libs,
            "sel": self._mb_inspector(text, lib, stages),
            "check": check,
            "check_ok": not problems,
            "can_run": bool(trees) and not problems,
            "nps": nps,
            "note": note,
            "run_label": "Run MIMIC" if n_tabs == 1 else f"Run all {n_tabs}",
            "taken": ", ".join(taken),
            "taken_n": len(taken),
        }
        self._st.flush()

    def _mb_target(self, stages: list[dict]) -> dict | None:
        """The stage an added module goes to: the selected module's, else
        the first substep phase, else the first stage."""
        sel = getattr(self, "_mb_sel", None)
        if sel and sel["line"] >= 0:
            for st in stages:
                if any(it["line"] == sel["line"] for it in st["items"]):
                    return st
        phases = [s for s in stages if s["key"] not in mp.STAGE_TITLES]
        return (phases or stages or [None])[0]

    def _mb_inspector(self, text, lib, stages) -> dict | None:
        sel = getattr(self, "_mb_sel", None)
        if not sel or sel["name"] not in lib:
            return None
        info = lib[sel["name"]]
        params = self._mb_params(text)
        where, mode = "", ""
        for st in stages:
            for it in st["items"]:
                if it["line"] == sel["line"]:
                    where, mode = st["title"], mp.MODES.get(it["mode"], "")
        on_names = {
            it["name"] for st in stages for it in st["items"] if it["on"]
        }
        shared = sorted(
            pretty_module(n)
            for n in on_names
            if n != info["name"]
            and n in lib
            and set(lib[n]["params"]) & set(info["params"])
        )
        target = self._mb_target(stages)
        code = info["name"] + (
            f" · {mode} · {where}" if where else " · not in this pipeline"
        )
        return {
            "name": info["name"],
            "line": sel["line"],
            "label": info["display"] or pretty_module(info["name"]),
            "code": code,
            "desc": info["desc"],
            "params": [
                {
                    "key": k,
                    "value": params[k]["value"],
                    "hint": params[k]["hint"],
                }
                for k in info["params"]
                if k in params
            ],
            "props": info["props"],
            "shared": shared,
            "readme": info["readme"],
            "add_to": target["title"] if target else "",
        }

    def _mb_select(self, text: str, stage: str, pos: int) -> None:
        st = next((s for s in mp.stages(text) if s["key"] == stage), None)
        if st and 0 <= pos < len(st["items"]):
            it = st["items"][pos]
            self._mb_sel = {"name": it["name"], "line": it["line"]}

    def _mb_where(self, text: str, line: int) -> tuple[str, int] | None:
        for st in mp.stages(text):
            for pos, it in enumerate(st["items"]):
                if it["line"] == line:
                    return st["key"], pos
        return None

    async def _mb_choose(self, what: str) -> None:
        """A choice on the builder page."""
        text = str(self._st.wiz_mimic_text or "")
        verb, _, arg = what.partition(":")
        if verb == "pkg":
            sims = self._mimic_sims(arg)
            if not sims:
                # This package only walks the trees the other way.
                other = {"vertical": "horizontal", "horizontal": "vertical"}
                self._mimic_pick["order"] = other[self._mimic_order()]
                sims = self._mimic_sims(arg)
            sim = self._mimic_pick["sim"]
            have = [s for s in sims if self._mimic_trees(s)]
            self._mimic_load(arg, sim if sim in have else (have or sims)[0])
        elif verb == "sim" and arg:
            self._mb_use_sim(arg)
        elif verb == "order" and arg:
            self._mb_use_order(arg)
        elif verb == "np":
            self._mimic_np = int(arg)
            self._mimic_np_chosen = True
        elif verb == "sel":
            line = int(arg)
            name = mp.MODULE.match(text.splitlines()[line]).group(3)
            self._mb_sel = {"name": name, "line": line}
        elif verb == "lib":
            spot = next(
                (
                    it["line"]
                    for st in mp.stages(text)
                    for it in st["items"]
                    if it["name"] == arg
                ),
                -1,
            )
            self._mb_sel = {"name": arg, "line": spot}
        elif verb == "tog":
            text = mp.toggle(text, int(arg))
        elif verb == "del":
            line = int(arg)
            name = mp.MODULE.match(text.splitlines()[line]).group(3)
            text = mp.remove(text, line)
            self._mb_sel = {"name": name, "line": -1}
        elif verb in ("up", "down"):
            here = self._mb_where(text, int(arg))
            if here:
                stage, pos = here
                new = pos - 1 if verb == "up" else pos + 1
                n = next(
                    len(s["items"])
                    for s in mp.stages(text)
                    if s["key"] == stage
                )
                if 0 <= new < n:
                    text = mp.move(text, int(arg), stage, new)
                    self._mb_select(text, stage, new)
        elif verb == "drop":
            src, stage, pos = arg.split(":")
            src, pos = int(src), int(pos)
            here = self._mb_where(text, src) if src >= 0 else None
            if here:
                if here[0] == stage and here[1] < pos:
                    pos -= 1
                text = mp.move(text, src, stage, pos)
                self._mb_select(text, stage, pos)
        elif verb == "add":
            lib = self._mb_lib()
            stages = mp.stages(text)
            target = self._mb_target(stages)
            if target and arg in lib:
                modes = lib[arg]["modes"] or ["process_by_galaxy"]
                like = (
                    "process_full_halo"
                    if target["key"] in mp.STAGE_TITLES
                    else "process_by_galaxy"
                )
                mode = like if like in modes else modes[0]
                text = mp.add(text, target["key"], arg, mode)
                pos = len(target["items"])
                self._mb_select(text, target["key"], pos)
        elif what.startswith("param:"):
            from visage.wizard.controller import _apply_params

            key, _, value = what[len("param:") :].partition("=")
            if value.strip():
                text = _apply_params(
                    text, [{"key": key, "value": value.strip()}], "yaml"
                )
        elif verb == "tab":
            self._mb_save()
            self._mb_cur = int(arg)
            self._mb_sel = None
            text = self._mb_tabs[self._mb_cur]["text"]
        elif verb == "tabadd":
            self._mb_save()
            n = len(self._mb_tabs)
            self._mb_tabs.append({"label": f"Variant {n}", "text": text})
            self._mb_cur = n
        elif verb == "tabdel" and self._mb_cur > 0:
            del self._mb_tabs[self._mb_cur]
            self._mb_cur -= 1
            self._mb_sel = None
            text = self._mb_tabs[self._mb_cur]["text"]
        elif what.startswith("tabname="):
            label = what[len("tabname=") :].strip()
            if label:
                self._mb_tabs[self._mb_cur]["label"] = label
        elif verb == "reset":
            text = self._mb_default()
            self._mb_sel = None
        elif verb == "all":
            self._mb_save()
            self._setup_mode = "mimic"
            await self._show_all_settings()
            return
        elif verb == "run":
            self._mb_save()
            self._setup_mode = "mimic"
            await self._setup_run()
            return
        elif verb == "openall":
            await self._mb_open_all()
            return
        if verb not in ("pkg", "sim", "order", "tab", "tabdel"):
            self._st.wiz_mimic_text = text
        else:
            self._st.wiz_mimic_text = self._mb_tabs[self._mb_cur]["text"]
        self._mb_save()
        self._mb_render()

    # ── run: every tab as its own box, on the board ──────────────────────

    def _mimic_name(self) -> str:
        name = re.sub(
            r"[^\w.-]+", "_", str(self._st.wiz_setup_name or "").strip()
        )
        return name or "mimic_run"

    def _mimic_sub(self) -> str:
        """The run screen's subtitle: model, simulation, processes."""
        pkg, sim = self._mimic_pick["pkg"], self._mimic_pick["sim"]
        title = {p: t for p, t, _ in PACKAGES}[pkg]
        n = int(getattr(self, "_mimic_np", 1) or 1)
        mpi = (getattr(self, "_mimic_mpi", None) or {}).get("ok")
        procs = f" · {n} MPI processes" if n > 1 and mpi else ""
        boxes = len(self._mb_tabs)
        many = f"{boxes} boxes · " if boxes > 1 else ""
        walk = (
            " · snapshot by snapshot"
            if self._mimic_order() == "horizontal"
            else ""
        )
        return f"{many}{title} on {SIMS[sim][0]}{walk}{procs}"

    def _mimic_command(self, binary: Path, runfile: Path) -> list:
        n = int(getattr(self, "_mimic_np", 1) or 1)
        mpi = getattr(self, "_mimic_mpi", None) or {}
        if n > 1 and mpi.get("ok"):
            cmd = ["mpirun", "-np", str(n)]
            if mpi.get("openmpi"):
                cmd.append("--use-hwthread-cpus")
            return [*cmd, binary, runfile]
        return [binary, runfile]

    def _mb_board_start(self) -> dict:
        """The board's rows before anything runs."""
        rows = []
        for i, (tab, name) in enumerate(
            zip(self._mb_tabs, self._mb_box_names(), strict=True)
        ):
            changes = self._mb_changes(i)
            rows.append(
                {
                    "label": tab["label"],
                    "name": name,
                    "changes": (
                        "; ".join(changes)
                        if changes
                        else ("as the package ships" if i == 0 else "none")
                    ),
                    "status": "waiting",
                    "state": "waiting",
                    "colour": _COLOURS[i % len(_COLOURS)],
                    "ngal": "—",
                    "rho": "—",
                    "fq": "—",
                    "why": "",
                }
            )
        self._mb_done = []
        return {"board": rows, "smf_img": ""}

    def _mb_row(self, i: int, **fields) -> None:
        info = dict(self._st.wiz_run)
        rows = [dict(r) for r in info.get("board", [])]
        rows[i].update(fields)
        info["board"] = rows
        self._st.wiz_run = info
        self._st.flush()

    async def _step_mimic_run(self) -> None:
        """Compile if needed, then make every tab's box in turn: run file,
        MIMIC, conversion, .par, and its numbers on the board."""
        pkg, sim = self._mimic_pick["pkg"], self._mimic_pick["sim"]
        trees = self._mimic_trees(sim)
        self._last_rc = 1
        self._st.wiz_step = 4
        if trees is None:
            self._emit(f"No trees for {sim} on this machine.", "err")
            return
        run = self._run
        run["nbox"] = len(self._mb_tabs)
        run["box_i"] = 0
        self._mimic_stage(0)
        if self._mimic_order() == "horizontal":
            if not await self._mimic_horizontal_data(sim, trees):
                self._emit("Converting the trees failed: see above.", "err")
                return
        if not await self._mimic_build(pkg, self._mimic_package_sim(sim)):
            self._emit("Compiling MIMIC failed: see above.", "err")
            return
        names = self._mb_box_names()
        for i, (tab, name) in enumerate(
            zip(self._mb_tabs, names, strict=True)
        ):
            run.update(
                box_i=i,
                stage=0,
                nfiles=None,
                done_files=0,
                nsnaps=None,
                done_snaps=0,
                pct=0.0,
                error_line="",
            )
            t0 = time.time()
            self._mb_row(i, status="running", state="running")
            self._emit("", "info")
            self._emit(f"== {tab['label']} ({name}) ==", "title")
            rc = await self._mimic_one(name, tab["text"], trees, pkg, sim)
            took = int(time.time() - t0)
            if rc != 0:
                self._last_rc = rc
                why = _words(run.get("error_line") or "")
                self._mb_row(i, status="stopped", state="failed", why=why)
                for j in range(i + 1, len(names)):
                    self._mb_row(j, status="not run", state="waiting")
                return
            self._mb_done.append(name)
            loop = asyncio.get_running_loop()
            path = mimic_hdf5.converted(self._mimic_out() / name)
            nums = await loop.run_in_executor(None, _summary, path)
            self._mb_row(
                i,
                status=f"done {took // 60}:{took % 60:02d}",
                state="done",
                **nums,
            )
            img = await loop.run_in_executor(
                None,
                _smf_png,
                [
                    (r["label"], r["colour"], self._mimic_out() / r["name"])
                    for r in self._st.wiz_run["board"]
                    if r["state"] == "done"
                ],
            )
            info = dict(self._st.wiz_run)
            info["smf_img"] = img
            self._st.wiz_run = info
            self._st.flush()
        self._last_rc = 0

    async def _mimic_one(self, name, text, trees, pkg, sim) -> int:
        """One box: run file, MIMIC, conversion and .par; MIMIC's exit
        code (1 if the conversion failed)."""
        out = self._mimic_out()
        run_dir = out / name
        if run_dir.exists():
            shutil.rmtree(run_dir)  # never mix in an older run's files
        run_dir.mkdir(parents=True)
        tc = self._tc_path
        text = set_key(text, "output", "output_filename", "model")
        text = set_key(text, "output", "output_directory", tc(run_dir))
        text = set_key(text, "output", "output_format", "hdf5")
        if pkg not in OWN_SNAPSHOTS:
            text = set_key(text, "output", "snapshot_list", "[]")
        if self._mimic_order() == "horizontal":
            # MIMIC's own converted dataset of these trees.
            text = set_key(
                text, "input", "simulation_dir", tc(self._mimic_hz_dir(sim))
            )
        else:
            text = set_key(
                text, "input", "simulation_dir", tc(trees["simulation_dir"])
            )
            text = set_key(text, "input", "tree_name", trees["tree_name"])
        try:
            yaml.safe_load(text)
        except yaml.YAMLError as exc:
            self._emit(f"The run file isn't valid YAML: {exc}", "err")
            return 1
        runfile = out / f"{name}.yaml"
        self._write_unix_text(runfile, text)
        self._emit(f"Run file: {runfile}", "ok")
        self._mimic_stage(1)
        binary = self._mimic_bin(pkg, self._mimic_package_sim(sim))
        rc = await self._run_cmd(
            self._mimic_command(binary, runfile),
            cwd=self._mimic_dir,
        )
        if rc != 0:
            return rc
        self._mimic_stage(2)
        self._emit("Converting MIMIC's output for ViSAGE ...", "info")
        info = self._mimic_dir / "simulations" / sim / "simulation_info.yaml"
        title = {p: t for p, t, _ in PACKAGES}[pkg]
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: mimic_hdf5.convert(
                    run_dir,
                    info,
                    trees["snapshot_list_file"],
                    f"MIMIC {title}",
                ),
            )
            mimic_hdf5.write_par(out / f"{name}.par", run_dir, info, trees)
        except (OSError, ValueError, KeyError) as exc:
            self._emit(f"Could not convert its output: {exc}", "err")
            return 1
        self._mimic_stage(3)
        self._emit(f"MIMIC run {name} ready.", "ok")
        return 0

    async def _mimic_horizontal_data(self, sim: str, trees: dict) -> bool:
        """MIMIC's horizontal dataset of `sim`'s trees, made once with its
        own converter (convert/mimic-convert) and kept for later runs."""
        import sys

        dest = self._mimic_hz_dir(sim)
        source = f"{trees['simulation_dir']}/{trees['tree_name']}"
        stamp = dest / "visage.source"
        if self._mimic_hz_ready(sim) and stamp.read_text() == source:
            return True
        d = self._mimic_dir
        pkg = d / "simulations" / sim
        info = yaml.safe_load((pkg / "simulation_info.yaml").read_text())
        work = self._mimic_out() / "horizontal" / f"work-{sim}"
        for old in (work, dest):
            if old.exists():
                shutil.rmtree(old)
        alist = d / info["input"]["snapshot_list_file"]
        src = [
            "--source-format",
            trees["tree_type"],
            "--simulation-info",
            pkg / "simulation_info.yaml",
            "--a-list",
            alist,
            "--column-map",
            pkg / "converter_columns.yaml",
        ]
        folder = Path(trees["simulation_dir"])
        if trees["tree_type"] == "lhalo_binary":
            src += [
                "--halo-properties",
                pkg / "halo_properties.yaml",
                "--source-dir",
                folder,
                "--tree-name",
                trees["tree_name"],
                "--first-file",
                str(trees["first_file"]),
                "--last-file",
                str(trees["last_file"]),
            ]
        else:
            src += [
                "--forests-list",
                folder / "forests.list",
                "--tree-file",
                folder / trees["tree_name"],
            ]
        tool = d / "convert" / "mimic-convert" / "convert_trees.py"
        steps = [
            ["ingest", "--workdir", work, *src],
            ["transpose", "--workdir", work],
            [
                "write",
                "--workdir",
                work,
                "--simulation-info",
                pkg / "simulation_info.yaml",
            ],
            ["validate", "--workdir", work],
        ]
        self._emit(
            f"Converting {SIMS[sim][0]}'s trees for snapshot-by-snapshot "
            "runs (once) with MIMIC's converter",
            "info",
        )
        for step in steps:
            if await self._run_cmd([sys.executable, tool, *step], cwd=d) != 0:
                return False
        written = sorted((work / "write").glob("attempt_*"))
        if not written:
            return False
        dest.mkdir(parents=True)
        for f in [
            *written[-1].glob("snapshot_*.h5"),
            written[-1] / "forests.h5",
        ]:
            shutil.move(str(f), dest / f.name)
        shutil.rmtree(work)
        stamp.write_text(source)
        self._emit(f"Converted trees kept in {dest}", "ok")
        return True

    def _mimic_stage(self, stage: int) -> None:
        run = getattr(self, "_run", None)
        if run:
            run["stage"] = stage
            self._run_publish(force=True)

    def _mb_finish_actions(self) -> list[dict]:
        done = list(getattr(self, "_mb_done", []))
        if len(done) > 1:
            return [
                {
                    "label": f"Open all {len(done)} side by side",
                    "value": "mb:openall",
                    "icon": "mdi-view-column",
                    "primary": True,
                },
                {
                    "label": "Open one",
                    "value": "act:mimic:load",
                    "icon": "mdi-folder-open",
                },
            ]
        if done:
            return [
                {
                    "label": "Open in Explore",
                    "value": f"model:{done[0]}",
                    "icon": "mdi-play",
                    "primary": True,
                }
            ]
        return []

    async def _mb_open_all(self) -> None:
        """Open the first box, with the others beside it (Multi-box)."""
        done = list(getattr(self, "_mb_done", []))
        if not done:
            return
        par = self._mimic_out() / f"{done[0]}.par"
        extra = []
        for name in done[1:]:
            extra += ["--side-by-side", name]
        await self._launch_explore(par, model_name=done[0], extra=extra)


# Box colours on the board and in its plot.
_COLOURS = ("#2dbeba", "#fcd34d", "#c084fc", "#fb7185", "#60a5fa", "#86efac")


def _reads_fixture(text: str) -> bool:
    """A run file pointed at MIMIC's synthetic test data, not trees."""
    return bool(re.search(r"^\s*config:.*_tests/", text, re.M))


def _auto_name(pkg: str, sim: str) -> str:
    return f"{pkg}_{sim}".replace("-", "_")


def _slug(label: str) -> str:
    return re.sub(r"[^\w.-]+", "_", label.strip().lower()).strip("_") or "box"


def _words(text: str) -> str:
    """Module names in a message, as the page writes them."""
    return re.sub(r"\bsage\d*_\w+", lambda m: pretty_module(m.group(0)), text)


def _swap_modules(fresh: str, old: str) -> str:
    """`fresh` with the `modules:` block of `old`."""

    def block(text):
        lines = text.splitlines()
        start = next(
            (i for i, s in enumerate(lines) if s.rstrip() == "modules:"), None
        )
        if start is None:
            return lines, None, None
        end = next(
            (i for i in range(start + 1, len(lines)) if _TOP.match(lines[i])),
            len(lines),
        )
        return lines, start, end

    f, fs, fe = block(fresh)
    o, os_, oe = block(old)
    if fs is None or os_ is None:
        return fresh
    return "\n".join(f[:fs] + o[os_:oe] + f[fe:]) + "\n"


def _galaxies(path: Path):
    """The last snapshot's stellar masses (Msun), total SFRs (Msun/yr) and
    the box volume (Mpc^3), h taken out."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        sim = f["Header/Simulation"].attrs
        h, box = float(sim["hubble_h"]), float(sim["box_size"])
        snaps = sorted(
            (int(k.split("_")[1]) for k in f if k.startswith("Snap_")),
        )
        g = f[f"Snap_{snaps[-1]}"]
        mstar = g["StellarMass"][:] * 1e10 / h
        sfr = (
            g["StarFormationRate"][:]
            if "StarFormationRate" in g
            else g["SfrDisk"][:] + g["SfrBulge"][:]
        )
    return np.asarray(mstar, float), np.asarray(sfr, float), (box / h) ** 3


def _summary(path: Path) -> dict:
    """Headline numbers at z = 0 for the board."""
    import numpy as np

    try:
        mstar, sfr, vol = _galaxies(path)
    except (OSError, KeyError, IndexError):
        return {}
    big = mstar > 1e9
    if not big.any():
        return {"ngal": "0", "rho": "—", "fq": "—"}
    # A model that forms no stars (SHAM) has no quenched fraction.
    if not sfr.any():
        fq = "no SFRs"
    else:
        fq = f"{100 * np.mean(sfr[big] / mstar[big] < 1e-11):.0f}%"
    return {
        "ngal": f"{int(big.sum()):,}",
        "rho": f"{mstar.sum() / vol:.2e} Msun Mpc^-3",
        "fq": fq,
    }


def _smf_png(boxes: list) -> str:
    """The finished boxes' z = 0 stellar mass functions, as a data URL."""
    import base64
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from visage.utils import labels

    fig, ax = plt.subplots(figsize=(4.6, 3.3), dpi=130)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    bins = np.arange(8.0, 12.61, 0.2)
    drawn = 0
    for label, colour, folder in boxes:
        try:
            mstar, _sfr, vol = _galaxies(mimic_hdf5.converted(folder))
        except (OSError, KeyError, IndexError):
            continue
        if not (mstar > 0).any():
            continue  # a model with no stellar masses (HOD)
        n, _ = np.histogram(np.log10(mstar[mstar > 0]), bins)
        ok = n > 0
        drawn += 1
        x = 10 ** (0.5 * (bins[1:] + bins[:-1]))
        ax.plot(x[ok], n[ok] / vol / 0.2, color=colour, lw=2, label=label)
    if not drawn:
        plt.close(fig)
        return ""  # nothing with a stellar mass to draw
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(labels.axis("stellar_mass"), color="#cbd5e1", fontsize=8)
    ax.set_ylabel(
        r"Number density $\Phi$ (Mpc$^{-3}$ dex$^{-1}$)",
        color="#cbd5e1",
        fontsize=8,
    )
    ax.set_title("Stellar mass function, z = 0", color="#e2e8f0", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for side in ax.spines.values():
        side.set_color("#334155")
    ax.grid(alpha=0.15)
    if boxes:
        ax.legend(fontsize=7, frameon=False, labelcolor="#e2e8f0")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
