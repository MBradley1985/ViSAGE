"""Where a run or a lightcone came from, and whether its stages agree.

Most of it is already in the files: SAGE26's output records its git
commit, version and every parameter (Header/Misc, Header/Runtime,
Header/Simulation) with the snapshot redshifts; a LightSAGE cone keeps a
copy of that header (SageOutputHeader) and its own cone and photometry
settings.  What the files don't hold (the ViSAGE version, the LightSAGE
commit and tag, the tree files, how the run was started) ViSAGE writes to
a sidecar, ``visage_manifest.json``, beside what it launches.  Nothing in
the tools themselves changes.

check() compares the stages (the .par, the trees where they say, SAGE26's
output, a cone and the box it is shown with) and returns what disagrees;
ViSAGE shows that as a warning and carries on.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np

SIDECAR = "visage_manifest.json"
# Relative tolerance for numbers that should agree (cosmology, box, mass).
RTOL = 1.0e-4
# Absolute tolerance for snapshot redshifts.
ZTOL = 1.0e-4


def _clean(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _attrs(grp) -> dict:
    return (
        {k: _clean(v) for k, v in grp.attrs.items()} if grp is not None else {}
    )


# ── Reading ──────────────────────────────────────────────────────────


def sidecar_path(output: str | Path) -> Path:
    """The sidecar for a SAGE26 run (its output folder or first rank file)
    or a cone file (``<cone>.visage_manifest.json`` beside it)."""
    p = Path(output)
    if p.is_dir():
        return p / SIDECAR
    if p.suffix in (".h5", ".hdf5") and not p.stem.endswith("_0"):
        return p.with_name(f"{p.stem}.{SIDECAR}")
    return p.parent / SIDECAR


def read(path: str | Path) -> dict:
    """Everything known about the run or cone at `path` (a SAGE26 rank file
    or a cone file): {"kind", "sage", "cone", "photometry", "sidecar"}."""
    path = Path(path)
    out: dict = {"kind": "box", "path": str(path)}
    try:
        with h5py.File(path, "r") as f:
            head = "Header"
            if "SageOutputHeader" in f or "LightconeOutputHeader" in f:
                out["kind"] = "cone"
                head = "SageOutputHeader"
                out["cone"] = _attrs(f.get("LightconeOutputHeader"))
                out["photometry"] = _attrs(f.get("PhotometryHeader"))
                out["shells"] = _cone_shells(f)
            sage = {}
            for part in ("Misc", "Runtime", "Simulation"):
                sage[part] = _attrs(f.get(f"{head}/{part}"))
            if f"{head}/snapshot_redshifts" in f:
                sage["snapshot_redshifts"] = np.asarray(
                    f[f"{head}/snapshot_redshifts"]
                ).tolist()
            out["sage"] = sage
    except OSError:
        out["sage"] = {}
    side = sidecar_path(path)
    if side.is_file():
        try:
            out["sidecar"] = json.loads(side.read_text())
        except (OSError, ValueError):
            pass
    return out


def _cone_shells(f) -> dict:
    """Which snapshots a cone's galaxies came from, against those its run
    has in the cone's redshift range, and the largest |z - z_snapshot| (a
    run that wrote only some snapshots fills wider shells).  Read in
    blocks, so a big cone stays within memory."""
    names = {k.lower(): k for k in f.keys()}
    snap_k, z_k = names.get("snapnum"), names.get("redshift_cosmological")
    zs = f.get("SageOutputHeader/snapshot_redshifts")
    if snap_k is None or z_k is None or zs is None:
        return {}
    zs = np.asarray(zs, float)
    snap_ds, z_ds = f[snap_k], f[z_k]
    used: set[int] = set()
    zlo, zhi, worst = np.inf, -np.inf, 0.0
    step = 1_000_000
    for a in range(0, len(snap_ds), step):
        sn = np.asarray(snap_ds[a : a + step]).astype(int)
        z = np.asarray(z_ds[a : a + step], float)
        if not len(z):
            continue
        used.update(np.unique(sn).tolist())
        zlo, zhi = min(zlo, float(z.min())), max(zhi, float(z.max()))
        ok = (sn >= 0) & (sn < len(zs))
        if ok.any():
            worst = max(worst, float(np.max(np.abs(z[ok] - zs[sn[ok]]))))
    if not used:
        return {}
    in_range = int(np.count_nonzero((zs >= zlo) & (zs <= zhi))) + 1
    return dict(
        used=len(used),
        in_range=min(in_range, len(zs)),
        max_dz=round(worst, 4),
        z_range=[round(zlo, 4), round(zhi, 4)],
    )


def cone_warnings(prov: dict) -> list[str]:
    """A cone from a run that wrote only some snapshots: each fills a wider
    shell, so galaxies sit further from their snapshot's redshift."""
    sh = prov.get("shells") or {}
    if not sh or sh["used"] >= sh["in_range"]:
        return []
    return [
        f"Snapshots: the run wrote only some of them, so this cone's "
        f"galaxies come from {sh['used']} snapshots where its redshift "
        f"range has {sh['in_range']}; each fills a wider shell (up to "
        f"Delta z = {sh['max_dz']:g} between a galaxy and its snapshot)."
    ]


def summary(prov: dict) -> list[str]:
    """Plain lines naming what made this run or cone."""
    lines = []
    sage = prov.get("sage", {})
    misc, sim = sage.get("Misc", {}), sage.get("Simulation", {})
    if misc:
        # sage26_version (from SAGE26's CITATION.cff) since 2026-12; older
        # runs only have the output format's version.
        version = misc.get("sage26_version") or misc.get("sage_version", "?")
        sha = str(misc.get("git_SHA_reference", "")).strip()
        dirty = sha.endswith("-dirty")
        sha = sha.removesuffix("-dirty")
        lines.append(
            f"SAGE26 {version} (commit {sha[:10] or '?'}"
            + (", with uncommitted changes" if dirty else "")
            + f"), {misc.get('num_cores', '?')} MPI ranks"
        )
    if sim:
        lines.append(
            f"Cosmology h={_fmt(sim.get('hubble_h'))}, "
            f"Omega_m={_fmt(sim.get('omega_matter'))}, "
            f"Omega_L={_fmt(sim.get('omega_lambda'))}; box "
            f"{_fmt(sim.get('box_size'))} Mpc/h; particle mass "
            f"{_fmt(sim.get('particle_mass'))} 1e10 Msun/h"
        )
    run = sage.get("Runtime", {})
    modes = [
        f"{k} {run[k]}"
        for k in ("DarkSAGEMode", "DustySAGEMode", "CompressOutputOn")
        if k in run
    ]
    if modes:
        lines.append(", ".join(modes))
    if prov.get("kind") == "cone":
        cone = prov.get("cone", {})
        if cone:
            lines.append(
                f"Lightcone z {_fmt(cone.get('zmin'))}-{_fmt(cone.get('zmax'))},"
                f" RA {_fmt(cone.get('ramin'))}-{_fmt(cone.get('ramax'))}, "
                f"Dec {_fmt(cone.get('decmin'))}-{_fmt(cone.get('decmax'))}"
            )
        phot = prov.get("photometry", {})
        if phot:
            keys = ("SSPLibraries", "IMF", "Dust", "IGM", "Noise")
            lines.append(
                "Photometry: "
                + "; ".join(f"{k} {phot[k]}" for k in keys if k in phot)
            )
    for stage in prov.get("sidecar", {}).get("stages", []):
        tag = stage.get("tag") or ""
        commit = str(stage.get("commit") or "")[:10]
        lines.append(
            f"{stage.get('tool', '?')} {tag or commit or ''}".strip()
            + f", run by ViSAGE {stage.get('visage', '?')}"
            + (
                f" on {stage['finished'][:10]}"
                if stage.get("finished")
                else ""
            )
        )
    return lines


def _fmt(v) -> str:
    if v is None:
        return "?"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


# ── Writing ──────────────────────────────────────────────────────────


def git_info(repo: str | Path | None) -> dict:
    """{"repo", "commit", "tag", "dirty"} of a checkout (best effort)."""
    out: dict = {}
    if repo is None or not (Path(repo) / ".git").exists():
        return out

    def git(*args):
        try:
            p = subprocess.run(
                ["git", *args],
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return p.stdout.strip() if p.returncode == 0 else ""

    out["repo"] = git("remote", "get-url", "origin")
    out["commit"] = git("rev-parse", "HEAD")
    out["tag"] = git("describe", "--tags", "--always")
    out["dirty"] = bool(git("status", "--porcelain", "--untracked-files=no"))
    return out


def file_entry(path: str | Path) -> dict:
    p = Path(path)
    try:
        st = p.stat()
        return {
            "name": p.name,
            "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
    except OSError:
        return {"name": p.name}


def write_stage(output: str | Path, stage: dict) -> Path:
    """Add `stage` (what ran: tool, settings, inputs) to the sidecar of
    `output`, with the ViSAGE version and the time; returns its path."""
    from visage import _version

    side = sidecar_path(output)
    data: dict = {"stages": []}
    if side.is_file():
        try:
            data = json.loads(side.read_text())
        except (OSError, ValueError):
            data = {"stages": []}
    entry = {
        "visage": _version.__version__,
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        **stage,
    }
    par = stage.get("par_path")
    if par and Path(par).is_file():
        text = Path(par).read_bytes()
        entry["par_sha256"] = hashlib.sha256(text).hexdigest()
        entry["par_text"] = text.decode("utf-8", errors="replace")
    data.setdefault("stages", []).append(entry)
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps(data, indent=1))
    return side


# ── Checking ─────────────────────────────────────────────────────────


def _differs(a, b, rtol=RTOL) -> bool:
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) > rtol * max(abs(a), abs(b), 1e-30)


def check(
    cfg=None,
    box: dict | None = None,
    cone: dict | None = None,
    a_list: np.ndarray | None = None,
    trees=None,
) -> list[str]:
    """What disagrees between the stages, as plain sentences (empty when
    all agree).  `cfg` is the parsed .par, `box`/`cone` from read(),
    `a_list` the .par's snapshot scale factors, `trees` the tree files."""
    out: list[str] = []
    sim = (box or {}).get("sage", {}).get("Simulation", {})
    if cfg is not None and sim:
        for label, par_v, key in (
            ("h", getattr(cfg, "hubble_h", None), "hubble_h"),
            ("Omega_m", getattr(cfg, "omega", None), "omega_matter"),
            ("Omega_L", getattr(cfg, "omega_lambda", None), "omega_lambda"),
            ("box size", getattr(cfg, "box_size", None), "box_size"),
            (
                "particle mass",
                getattr(cfg, "part_mass", None),
                "particle_mass",
            ),
        ):
            if key in sim and par_v is not None and _differs(par_v, sim[key]):
                out.append(
                    f"{label}: the .par says {_fmt(par_v)}, SAGE26's output "
                    f"says {_fmt(sim[key])}"
                )
    z = (box or {}).get("sage", {}).get("snapshot_redshifts")
    if a_list is not None and z is not None:
        a = np.asarray(a_list, float)
        zz = np.asarray(z, float)
        n = min(len(a), len(zz))
        if n and np.max(np.abs(1.0 / a[:n] - 1.0 - zz[:n])) > ZTOL:
            out.append(
                "Snapshot redshifts: SAGE26's output doesn't match the "
                ".par's snapshot list"
            )
    if trees:
        # Every tree file of a simulation carries its parameters: the first
        # is enough (miniUchuu's 512 took 36 s to open on Lustre).
        out += _tree_checks(Path(list(trees)[0]), sim)
    if cone is not None and box is not None:
        out += _cone_vs_box(cone, box)
    return out


def _tree_checks(path: Path, sim: dict) -> list[str]:
    """Gadget4 trees carry their cosmology (Parameters); compare it."""
    out = []
    try:
        if not h5py.is_hdf5(path):
            return out
        with h5py.File(path, "r") as f:
            par = _attrs(f.get("Parameters"))
    except OSError:
        return out
    for label, key, skey in (
        ("h", "HubbleParam", "hubble_h"),
        ("Omega_m", "Omega0", "omega_matter"),
        ("Omega_L", "OmegaLambda", "omega_lambda"),
        ("box size", "BoxSize", "box_size"),
    ):
        if key in par and skey in sim and _differs(par[key], sim[skey]):
            out.append(
                f"{label}: the trees ({path.name}) say {_fmt(par[key])}, "
                f"SAGE26's output says {_fmt(sim[skey])}"
            )
    return out


# Paths, and values that differ from one rank file to the next by nature.
_NOT_COMPARED = frozenset(
    {
        "SimulationDir",
        "OutputDir",
        "FileNameGalaxies",
        "FileWithSnapList",
        "num_trees_this_file",
        "frac_volume_processed",
        "ThisTask",
        "NTasks",
    }
)


def _cone_vs_box(cone: dict, box: dict) -> list[str]:
    out = []
    c, b = cone.get("sage", {}), box.get("sage", {})
    sha_c = str(c.get("Misc", {}).get("git_SHA_reference", "")).strip()
    sha_b = str(b.get("Misc", {}).get("git_SHA_reference", "")).strip()
    if sha_c and sha_b and sha_c != sha_b:
        out.append(
            f"The cone was made from SAGE26 commit {sha_c[:10]}, the box is "
            f"commit {sha_b[:10]}"
        )
    for part in ("Simulation", "Runtime"):
        pc, pb = c.get(part, {}), b.get(part, {})
        diff = sorted(
            k
            for k in set(pc) & set(pb)
            if k not in _NOT_COMPARED
            and (
                _differs(pc[k], pb[k])
                if isinstance(pc[k], (int, float))
                else str(pc[k]) != str(pb[k])
            )
        )
        if diff:
            shown = ", ".join(diff[:6]) + (" ..." if len(diff) > 6 else "")
            out.append(
                f"The cone's SAGE26 {part.lower()} differs from the box: {shown}"
            )
    return out
