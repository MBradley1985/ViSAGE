"""A MIMIC run file's physics pipeline, read and edited as text.

The run file stays the one source of truth: switching a module off
comments its line out, moving one moves its line, adding one inserts a
line. MIMIC's own comments survive, and what the builder shows is what
MIMIC runs. A module's details come from its package's module_info.yaml.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

# A module line, and the same line switched off.
MODULE = re.compile(r"^(\s*)(# )?- (\w+):(\s*)(process_\w+)(.*)$")
_KEY = re.compile(r"^(\s*)([A-Za-z_]\w*):\s*(#.*)?$")
_TOP = re.compile(r"^[A-Za-z_]\w*:")
STAGE_TITLES = {
    "pre_timestep": ("Before each step", "once per FoF group"),
    "post_timestep": ("After each step", "once per FoF group"),
    "post_snapshot": ("After each snapshot", "whole snapshot"),
}
MODES = {
    "process_full_halo": "full halo",
    "process_by_galaxy": "by galaxy",
    "process_per_event": "per event",
    "process_rates": "rates",
    "process_snapshot": "snapshot",
}


def _stage_title(key: str) -> tuple[str, str]:
    if key in STAGE_TITLES:
        return STAGE_TITLES[key]
    return f"Each substep · {key.replace('_', ' ')}", "every substep"


def stages(text: str) -> list[dict]:
    """The pipeline's stages in order: key, title, sub, the indent its
    module lines take, the line after which a new one goes, and its items
    (name, mode, on, line)."""
    lines = text.splitlines()
    start = next(
        (i for i, s in enumerate(lines) if s.rstrip() == "modules:"), None
    )
    if start is None:
        return []
    out: list[dict] = []
    level1 = None
    in_phases = False
    cur = None
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if _TOP.match(line):
            break
        m = _KEY.match(line)
        if m and not line.lstrip().startswith("#"):
            indent, key = len(m.group(1)), m.group(2)
            if level1 is None:
                level1 = indent
            if indent == level1:
                in_phases = key == "phases"
                cur = None
                if key in STAGE_TITLES:
                    cur = {"key": key, "head": i, "indent": indent + 2}
            elif in_phases and indent > level1:
                cur = {"key": key, "head": i, "indent": indent + 2}
            if cur is not None and cur.get("head") == i:
                title, sub = _stage_title(key)
                cur.update(title=title, sub=sub, items=[], last=i)
                out.append(cur)
            continue
        mod = MODULE.match(line)
        if mod and cur is not None:
            cur["items"].append(
                {
                    "name": mod.group(3),
                    "mode": mod.group(5),
                    "on": mod.group(2) is None,
                    "line": i,
                }
            )
            cur["indent"] = len(mod.group(1))
            cur["last"] = i
    return out


def _join(lines: list[str], text: str) -> str:
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def toggle(text: str, line: int) -> str:
    """Switch one module line on or off."""
    lines = text.splitlines()
    m = MODULE.match(lines[line])
    if m:
        mark = "" if m.group(2) else "# "
        lines[line] = (
            f"{m.group(1)}{mark}- {m.group(3)}:{m.group(4)}"
            f"{m.group(5)}{m.group(6)}"
        )
    return _join(lines, text)


def remove(text: str, line: int) -> str:
    lines = text.splitlines()
    if MODULE.match(lines[line]):
        del lines[line]
    return _join(lines, text)


def insert(text: str, stage: str, pos: int, entry: str) -> str:
    """Put a module line (`- name: mode  # ...`, unindented) into a stage
    at position `pos` among its items (or last)."""
    st = next((s for s in stages(text) if s["key"] == stage), None)
    if st is None:
        return text
    lines = text.splitlines()
    items = st["items"]
    at = items[pos]["line"] if pos < len(items) else st["last"] + 1
    lines.insert(at, " " * st["indent"] + entry.strip())
    return _join(lines, text)


def move(text: str, line: int, stage: str, pos: int) -> str:
    """Move a module line to position `pos` of `stage` (counted without
    the moved line)."""
    lines = text.splitlines()
    if not MODULE.match(lines[line]):
        return text
    entry = lines.pop(line)
    rest = _join(lines, text)
    return insert(rest, stage, pos, entry)


def add(text: str, stage: str, name: str, mode: str) -> str:
    return insert(text, stage, 10**6, f"- {name}: {mode}")


@lru_cache(maxsize=256)
def _info(path: str, mtime: float) -> dict:
    d = yaml.safe_load(Path(path).read_text())["module"]
    deps = d.get("dependencies") or {}
    readme = Path(path).with_name("README.md")
    return {
        "name": d["name"],
        "display": d.get("display_name") or "",
        "desc": " ".join(str(d.get("description", "")).split()),
        "params": list(deps.get("parameters") or []),
        "props": list(deps.get("properties") or []),
        "modes": list(d.get("supported_processing_modes") or []),
        "readme": readme.read_text() if readme.is_file() else "",
        "utility": bool(d.get("is_utility")),
    }


def library(model_dir: Path) -> dict[str, dict]:
    """Every module a package has, by name."""
    out = {}
    for f in sorted(Path(model_dir).glob("modules/*/module_info.yaml")):
        if f.parent.name.startswith("_"):
            continue  # MIMIC's own test fixtures, not physics
        try:
            info = _info(str(f), f.stat().st_mtime)
        except (OSError, KeyError, TypeError, yaml.YAMLError):
            continue
        out[info["name"]] = info
    return out


def check(text: str, lib: dict[str, dict]) -> list[str]:
    """What ViSAGE can see is wrong before MIMIC runs; MIMIC checks the
    rest (properties each module needs) when it starts."""
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return [f"The run file isn't valid YAML: {exc}"]
    problems = []
    for st in stages(text):
        on = [it for it in st["items"] if it["on"]]
        if st["key"] not in STAGE_TITLES and not on:
            problems.append(f"{st['title']} has no modules switched on")
        for it in on:
            info = lib.get(it["name"])
            if info is None:
                problems.append(f"{it['name']} isn't in this package")
            elif info["modes"] and it["mode"] not in info["modes"]:
                problems.append(
                    f"{it['name']} can't run {MODES.get(it['mode'], it['mode'])}"
                )
    return problems


def changes(base: str, text: str, params) -> list[str]:
    """What a run file changes from `base`, in words. `params(text)` gives
    {key: value} for a run file's parameters."""
    out = []

    def mods(t):
        return {
            st["key"]: [
                (it["name"], it["mode"], it["on"]) for it in st["items"]
            ]
            for st in stages(t)
        }

    a, b = mods(base), mods(text)
    for key in list(a) + [k for k in b if k not in a]:
        old, new = a.get(key, []), b.get(key, [])
        old_on = {(n, m): on for n, m, on in old}
        new_on = {(n, m): on for n, m, on in new}
        for nm, on in new_on.items():
            label = nm[0]
            if nm not in old_on:
                out.append(f"{label} added")
            elif old_on[nm] != on:
                out.append(f"{label} {'on' if on else 'off'}")
        for nm in old_on:
            if nm not in new_on:
                out.append(f"{nm[0]} removed")
        same = [nm for nm, _o in new_on.items() if nm in old_on]
        if same != [nm for nm in old_on if nm in new_on]:
            out.append(f"{_stage_title(key)[0]}: order changed")
    pa, pb = params(base), params(text)
    for k, v in pb.items():
        if k in pa and str(pa[k]) != str(v):
            out.append(f"{k} {pa[k]} → {v}")
    return out
