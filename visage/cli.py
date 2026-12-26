from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from visage import system
from visage._version import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="visage",
        description="Interactive 3D viewer for SAGE galaxy formation outputs.",
    )
    p.add_argument(
        "--par",
        default=None,
        metavar="FILE",
        help=(
            "Path to SAGE .par file (e.g. input/millennium.par). "
            "Omit to start in Launch Mode (interactive setup wizard)."
        ),
    )
    p.add_argument(
        "--side-by-side",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Open this model beside the first, as the Launch menu's +SBS "
            "does (Multi-box). Repeat for more; names as the menu lists them."
        ),
    )
    p.add_argument(
        "--par-dir",
        metavar="DIR",
        default=None,
        help=(
            "Directory to scan for additional .par files (default: parent dir "
            "of --par). The menu lists all .par files found here so you can "
            "switch between or overlay multiple models."
        ),
    )
    p.add_argument(
        "--lightcone",
        default=None,
        metavar="FILE",
        help=(
            "Path to a cli_lightcone HDF5 output file. Opens the full Explore "
            "UI on the lightcone (a flat galaxy cone) instead of a SAGE box; "
            "the snapshot slider highlights redshift/time shells."
        ),
    )
    p.add_argument(
        "--snap",
        type=int,
        default=None,
        metavar="N",
        help="Initial snapshot number (default: last snapshot)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the Trame web server (default: 8080)",
    )
    p.add_argument(
        "--n-jobs",
        type=int,
        default=system.default_workers(),
        metavar="N",
        help=(
            "Worker threads for parallel halo loading (default: the CPUs "
            "this process may use, minus one)"
        ),
    )
    p.add_argument(
        "--min-particles",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Resolved haloes have at least N particles: haloes are cut at "
            "N particle masses and galaxies at the stellar mass where "
            "their haloes are resolved, per snapshot (default: the setup "
            "screens' choice, 20)"
        ),
    )
    p.add_argument(
        "--min-halo-mass",
        type=float,
        default=None,
        metavar="MSUN",
        help="Fixed minimum halo mass in Msun, instead of --min-particles",
    )
    p.add_argument(
        "--min-stellar-mass",
        type=float,
        default=None,
        metavar="MSUN",
        help=(
            "Fixed minimum stellar mass in Msun, instead of --min-particles"
        ),
    )
    p.add_argument(
        "--memory-gb",
        type=float,
        default=None,
        metavar="GB",
        help=(
            "The most memory ViSAGE may use in all, in GB, whatever the box "
            "size (default 4; also settable via VISAGE_MEMORY_GB)"
        ),
    )
    p.add_argument(
        "--hpc",
        action="store_true",
        help=(
            "HPC mode: inside a Slurm job (where it is on by itself) the "
            "memory cap is 85%% of the job's memory; elsewhere 20 GB, "
            "within 85%% of the RAM."
        ),
    )
    p.add_argument(
        "--cache-gb",
        type=float,
        default=None,
        metavar="GB",
        help=(
            "Memory for cached snapshots in GB, at most the --memory-gb "
            "budget's share for them (also settable via VISAGE_CACHE_GB)"
        ),
    )
    p.add_argument(
        "--max-halos",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Optional downsample ceiling for haloes per snapshot "
            "(default: no limit — every halo is loaded)"
        ),
    )
    p.add_argument(
        "--gpu",
        choices=("auto", "high", "low", "system"),
        default=os.environ.get("VISAGE_GPU", "auto"),
        help=(
            "Which GPU renders. auto (default): on a Windows laptop with "
            "integrated + discrete graphics, prefer the discrete GPU. "
            "high / low: force the discrete / integrated GPU. system: leave "
            "the OS default alone. Also settable via VISAGE_GPU."
        ),
    )
    p.add_argument(
        "--perf",
        action="store_true",
        default=bool(os.environ.get("VISAGE_PERF")),
        help=(
            "Print frame-delivery timing (fps, render / encode ms, frame "
            "size) every few seconds — for diagnosing a sluggish view. "
            "Also settable via VISAGE_PERF=1."
        ),
    )
    p.add_argument(
        "--diagnose",
        action="store_true",
        help=(
            "Run a performance check (GPU in use, frame render / readback / "
            "encode times, HD, and with --par your model) and write it to "
            "visage_diagnostics.txt in the current folder, then exit."
        ),
    )
    p.add_argument(
        "--prepare",
        action="store_true",
        help=(
            "With --par: the run's heavy work done once, for an HPC batch "
            "job: the halo index, the galaxy cache and every snapshot's glow "
            "crowding (kept in visage_index/), one snapshot to a core.  "
            "Viewing it after only reads, so it can run on a small "
            "allocation."
        ),
    )
    p.add_argument(
        "--index",
        action="store_true",
        help=(
            "With --par: build the run's halo index (visage_index/ in the "
            "run's output folder) and exit. Opening the run builds it too; "
            "this is for doing it beforehand, e.g. as an HPC batch job."
        ),
    )
    p.add_argument(
        "--bench",
        action="store_true",
        help=(
            "With --par: time how the model loads and renders, stage by "
            "stage (reads, render, the whole app), with no browser or "
            "screen, and write it to visage_bench_<run>.json, then exit. "
            "Made for comparing box sizes, e.g. as an HPC batch job."
        ),
    )
    p.add_argument(
        "--bench-out",
        metavar="FILE",
        default=None,
        help="With --bench: where to write the JSON.",
    )
    p.add_argument(
        "--bench-parts",
        default="reads,preload,render,app",
        metavar="LIST",
        help="With --bench: which parts to run (default reads,preload,render,app).",
    )
    p.add_argument(
        "--mcp",
        action="store_true",
        help=(
            "Let an AI assistant drive ViSAGE (MCP over stdio): add "
            "'visage --mcp' to your AI app as an MCP server.  Needs "
            'pip install "sage-viewer[ai]".'
        ),
    )
    p.add_argument(
        "--render",
        metavar="STORY",
        default=None,
        help=(
            "With --par: play a story (its JSON file, or the title of one "
            "in sage_stories/) frame by frame into an MP4, with its text "
            "drawn in, then exit.  No browser needed."
        ),
    )
    p.add_argument(
        "--render-out",
        metavar="FILE",
        default=None,
        help=(
            "With --render: the movie (default <story>.mp4 here), or with "
            "--render-stills the folder (default <story>_stills here)."
        ),
    )
    p.add_argument(
        "--render-stills",
        action="store_true",
        help=(
            "With --render: one PNG of each scene (as it stands once "
            "staged, with its text) instead of a movie."
        ),
    )
    p.add_argument(
        "--render-size",
        metavar="WxH",
        default="1920x1080",
        help="With --render: the frame size (default 1920x1080).",
    )
    p.add_argument(
        "--render-fps",
        type=int,
        default=30,
        metavar="N",
        help="With --render: frames a second (default 30).",
    )
    p.add_argument(
        "--render-quality",
        choices=["draft", "standard", "high", "max"],
        default="high",
        help="With --render: the Record tab's quality presets (default high).",
    )
    p.add_argument(
        "--validate",
        action="store_true",
        help=(
            "Compare the run (--par) and/or a lightcone (--validate-cone) "
            "with survey data, check by check, and write a report (PDF, "
            "with the numbers as JSON beside it), then exit."
        ),
    )
    p.add_argument(
        "--validate-cone",
        metavar="FILE",
        default=None,
        help="With --validate: the lightcone to check.",
    )
    p.add_argument(
        "--validate-out",
        metavar="FILE",
        default=None,
        help="With --validate: where to write the report (PDF).",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        help=(
            "Open no browser (ViSAGE on a remote machine or in a job); "
            "with --diagnose, skip the test in your browser."
        ),
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"visage {__version__}",
    )
    return p


# Options that describe the session rather than the model being opened, and
# so must survive a relaunch into another model.
_SESSION_OPTIONS = (
    "n_jobs",
    "min_halo_mass",
    "min_stellar_mass",
    "max_halos",
    "cache_gb",
    "memory_gb",
    "gpu",
)


def session_args(args, parser: argparse.ArgumentParser) -> list[str]:
    """The session options the user set, as command-line arguments."""
    out: list[str] = []
    for dest in _SESSION_OPTIONS:
        value = getattr(args, dest)
        if value != parser.get_default(dest):
            out += [f"--{dest.replace('_', '-')}", str(value)]
    if args.perf and not parser.get_default("perf"):
        out.append("--perf")
    return out


def main(argv: list[str] | None = None) -> None:
    if system.IS_WINDOWS:
        # Status lines use characters (—, →) a redirected cp1252 console
        # can't encode; never crash over one.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(errors="replace")
            except (AttributeError, ValueError):
                pass

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mcp:
        # Its stdout is the MCP channel: nothing else may print there.
        from visage.ai.mcp_server import main as mcp_main

        mcp_main()
        return
    if args.hpc:
        # Worker processes and relaunches read it from the environment.
        os.environ["VISAGE_HPC"] = "1"
    if args.memory_gb is not None:
        from visage.utils import budget

        budget.set_cap_gb(args.memory_gb)
        # Worker processes and relaunches read it from the environment.
        os.environ["VISAGE_MEMORY_GB"] = str(budget.cap_gb())
    system.SESSION_ARGS[:] = session_args(args, parser)
    # A headless GPU node draws on its GPU (EGL), not in software; worker
    # processes and the bench's parts inherit it from the environment.
    system.use_gpu_when_headless()
    # On the CPU, draw with every core.
    system.software_render_threads()
    tuned = system.tune_for_interactivity()
    if tuned:
        print(f"Tuning   : {', '.join(tuned)}")

    from visage import procs

    # Whatever ViSAGE starts stops with it (close, Ctrl+C, SIGTERM/HUP).
    procs.install()
    try:
        if args.diagnose:
            from visage.diagnose import run

            run(par=args.par, browser=not args.no_browser, port=args.port)
            return
        if args.prepare:
            if not args.par:
                parser.error("--prepare needs --par")
            from visage.prepare import main as prepare_main

            prepare_main(args.par)
            return
        if args.index:
            if not args.par:
                parser.error("--index needs --par")
            _build_index(args.par)
            return
        if args.render:
            if not args.par:
                parser.error("--render needs --par")
            _render_mode(args, parser)
            return
        if args.validate:
            if not (args.par or args.validate_cone):
                parser.error("--validate needs --par and/or --validate-cone")
            from visage.validate.report import write

            pdf, js = write(args.par, args.validate_cone, args.validate_out)
            print(f"Validation report: {pdf}\nNumbers: {js}")
            return
        if args.bench:
            if not args.par:
                parser.error("--bench needs --par")
            from visage.bench import PARTS, run as bench

            parts = [p.strip() for p in args.bench_parts.split(",")]
            unknown = [p for p in parts if p not in PARTS]
            if unknown:
                parser.error(f"unknown --bench-parts: {', '.join(unknown)}")
            bench(args.par, args.bench_out, parts, args.n_jobs)
            return
        if args.lightcone is not None:
            _lightcone_mode(args)
        elif args.par is None:
            _launch_mode(args)
        else:
            _explore_mode(args)
    finally:
        procs.cleanup()
        procs.exit_after(5.0)


def _say_where_to_open(port: int) -> None:
    """The address to open, and on a cluster how to reach it."""
    from visage.hpc.cluster import how_to_open

    print(f"\n  --> Open http://localhost:{port} in your browser")
    for line in how_to_open(port):
        print(line)
    print()


def _build_index(par: str) -> None:
    """Build (or confirm) the halo index and the galaxy snapshot cache of
    the run in `par`."""

    from visage.io import halo_index, halo_reader
    from visage.io.par_reader import parse_par

    cfg = parse_par(par)
    files = halo_reader._resolve_tree_files(
        Path(cfg.tree_dir),
        cfg.tree_name,
        cfg.first_file,
        cfg.last_file,
        getattr(cfg, "tree_type", ""),
    )
    if not files:
        print(f"No readable tree files for {cfg.tree_dir / cfg.tree_name}")
        sys.exit(1)
    path = halo_index.index_path(cfg.output_dir)
    if halo_index.is_current(path, files, getattr(cfg, "tree_type", "")):
        print(f"Halo index is up to date: {path}")
    else:
        _build_halo_index(cfg, files, path)
    _build_galaxy_cache(cfg)


def _build_galaxy_cache(cfg) -> None:
    """The galaxy cache: a lean copy of each rank file (the columns ViSAGE
    reads to load a snapshot), one worker per rank file."""
    import os
    import time

    from visage import system
    from visage.io import galaxy_cache

    t, c0 = time.perf_counter(), os.times()

    def progress(done, total, name, built):
        print(
            f"  galaxy cache: {name} ({done}/{total}, "
            f"{time.perf_counter() - t:.0f} s)",
            flush=True,
        )

    built = galaxy_cache.build(cfg.hdf5_path, progress=progress)
    where = galaxy_cache.cache_dir(cfg.hdf5_path)
    if built:
        wall = time.perf_counter() - t
        c1 = os.times()
        cpu = sum(
            getattr(c1, k) - getattr(c0, k)
            for k in ("user", "system", "children_user", "children_system")
        )
        print(
            f"Galaxy cache written: {where} ({built} rank files, {wall:.0f} s, "
            f"{cpu / max(wall, 1e-9):.1f} of {system.workers()} cores busy)"
        )
    else:
        print(f"Galaxy cache is up to date: {where}")


def _build_halo_index(cfg, files, path) -> None:
    import time

    from visage.io import halo_index, halo_reader

    t = time.perf_counter()

    def progress(done, total):
        print(f"  tree file {done}/{total}  ({time.perf_counter() - t:.0f} s)")

    halo_reader.VERBOSE = False
    built = halo_index.build_once(
        path,
        files,
        getattr(cfg, "tree_type", ""),
        cfg.box_size,
        progress,
        on_wait=lambda m: print(f"  {m[0].upper()}{m[1:]} ...", flush=True),
    )
    size = path.stat().st_size / 1024**2
    print(
        f"Halo index {'written' if built else 'ready (built by another job)'}: "
        f"{path} ({size:.0f} MB, {time.perf_counter() - t:.0f} s)"
    )


def _launch_mode(args) -> None:
    from visage._version import __version__ as _ver

    print(f"\nViSAGE {_ver}  —  Launch Mode")
    print(f"System   : {system.system_summary()}")
    print(f"Port     : {args.port}")
    _say_where_to_open(args.port)

    from visage.wizard.launch import create_launch_app

    server = create_launch_app(port=args.port)
    server.start(port=args.port, open_browser=False)


def _print_system(args) -> None:
    """Report the machine and what this session will use of it, and steer
    rendering onto the right GPU before VTK creates its OpenGL context."""
    from visage.parallel.loader import default_cache_bytes
    from visage.utils import budget

    cache = (
        min(int(args.cache_gb * 1024**3), budget.cache_bytes())
        if args.cache_gb is not None
        else default_cache_bytes()
    )
    print(f"System   : {system.system_summary(args.n_jobs, cache)}")
    print(f"Memory   : {budget.describe()}")
    note = system.apply_gpu_preference(args.gpu)
    if note:
        print(f"GPU      : {note}")


def _mass_cuts(args, kind: str) -> dict:
    """The loaders' cuts: by resolution (particles) unless fixed masses
    are given."""
    from visage.utils import resolution

    fixed = args.min_stellar_mass is not None or args.min_halo_mass is not None
    n = args.min_particles
    if n is None and not fixed:
        n = resolution.particles(kind)
    return dict(
        min_particles=n,
        min_halo_mass=(
            args.min_halo_mass if args.min_halo_mass is not None else 1.0e10
        ),
        min_stellar_mass=(
            args.min_stellar_mass
            if args.min_stellar_mass is not None
            else (0.0 if n else 1.0e8)
        ),
    )


def _explore_mode(args) -> None:
    par_path = Path(args.par)
    if not par_path.exists():
        print(f"Error: par file not found: {par_path}", file=sys.stderr)
        sys.exit(1)

    from visage._version import __version__ as _ver

    print(f"\nViSAGE {_ver}  —  Explore Mode")
    print(f"Par file : {par_path.resolve()}")
    _print_system(args)
    print("\n[1/4] Parsing par file and snapshot table...")

    from visage.app import create_app

    print("[2/4] Loading initial snapshot (haloes + galaxies)...")
    server, scene = create_app(
        par_path=par_path,
        par_dir=args.par_dir,
        initial_snap=args.snap,
        n_jobs=args.n_jobs,
        **_mass_cuts(args, "box"),
        max_halos=args.max_halos,
        cache_gb=args.cache_gb,
        port=args.port,
        perf=args.perf,
        side_by_side=args.side_by_side,
    )
    print("[3/4] Building scene and Trame UI...")
    print(f"Snapshot : {scene.snap_label}")
    print(f"[4/4] Starting server on port {args.port}...")
    print(
        f"         Background: preloading all {scene.snap_count} snapshots into memory..."
    )
    _say_where_to_open(args.port)

    server.start(port=args.port, open_browser=False)


def _render_mode(args, parser) -> None:
    import asyncio

    from visage.story.render import (
        RenderError,
        even_size,
        render_stills,
        render_story,
    )

    try:
        size = even_size(args.render_size)
    except ValueError as exc:
        parser.error(str(exc))
    if args.render_fps < 1 or args.render_fps > 120:
        parser.error("--render-fps: 1 to 120")
    from visage.story.io import find_story

    story = find_story(args.render)
    if story is None:
        print(f"Error: no story {args.render!r} (a JSON file, or the title "
              "of one in sage_stories/)", file=sys.stderr)  # fmt: skip
        sys.exit(1)
    name = Path(story.source_path).stem if story.source_path else "story"
    default = f"{name}_stills" if args.render_stills else f"{name}.mp4"
    out = Path(args.render_out or default)

    from visage.app import create_app
    from visage.story.engine import StoryPlayer

    print(f"Rendering {story.title or name!r} ({len(story.scenes)} scenes) "
          f"at {size[0]}x{size[1]}, {args.render_fps} frames/s")  # fmt: skip
    server, scene = create_app(
        par_path=Path(args.par),
        par_dir=args.par_dir,
        initial_snap=args.snap,
        n_jobs=args.n_jobs,
        **_mass_cuts(args, "box"),
        max_halos=args.max_halos,
        cache_gb=args.cache_gb,
    )
    player = StoryPlayer(server, scene)

    said = [-1]

    def progress(i, n, frames, fps):
        if i == said[0]:
            return  # once a scene
        said[0] = i
        at = f"scene {i + 1} of {n}" if i < n else "done"
        if args.render_stills:
            print(f"   {at}", flush=True)
        else:
            print(
                f"   {at}: {frames} frames ({frames / fps:.1f} s)", flush=True
            )

    async def main():
        server.start(
            port=0,
            open_browser=False,
            exec_mode="task",
            timeout=0,
            show_connection_info=False,
            disable_logging=True,
        )
        if args.render_stills:
            return await render_stills(
                player, story, out, size=size, progress=progress
            )
        return await render_story(
            player,
            story,
            out,
            size=size,
            fps=args.render_fps,
            quality=args.render_quality,
            progress=progress,
        )

    try:
        made = asyncio.run(main())
    except RenderError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        scene.active_model.loader.shutdown()
    if isinstance(made, list):
        print(f"Stills ({len(made)}): {out.resolve()}")
    else:
        print(f"Movie: {made}")


def _lightcone_mode(args) -> None:
    lc_path = Path(args.lightcone)
    if not lc_path.exists():
        print(f"Error: lightcone file not found: {lc_path}", file=sys.stderr)
        sys.exit(1)

    from visage._version import __version__ as _ver

    print(f"\nViSAGE {_ver}  —  Lightcone Mode")
    print(f"Lightcone : {lc_path.resolve()}")
    _print_system(args)
    print("\n[1/3] Reading lightcone galaxies + host haloes...")

    from visage.app import create_app

    server, scene = create_app(
        par_path="",
        initial_snap=args.snap,
        n_jobs=args.n_jobs,
        **_mass_cuts(args, "cone"),
        max_halos=args.max_halos,
        cache_gb=args.cache_gb,
        port=args.port,
        lightcone_path=lc_path,
        perf=args.perf,
    )
    print("[2/3] Building scene and Trame UI...")
    print(f"[3/3] Starting server on port {args.port}...")
    _say_where_to_open(args.port)

    server.start(port=args.port, open_browser=False)


if __name__ == "__main__":
    main()
