"""``visage --bench --par run.par``: how ViSAGE's load and render costs
grow with the size of a model, measured stage by stage.

It needs no browser and no screen, so it runs the same on a laptop and in
an HPC batch job.  Three parts, each in its own Python process so each
part's peak memory is its own:

``reads``   reads every snapshot as the preload does, timing the galaxies,
            the haloes and the derived data (glow crowding)
            separately, then the environments at the last snapshot.
``render``  times off-screen frames (render, read back, JPEG encode at the
            live view's quality) of the model's last-snapshot galaxies,
            then of random clouds of 10^5 to 10^8 points.
``app``     starts the real app headless and times the first frame, the
            preload of every snapshot, dragging the view, and changing the
            colouring and the snapshot.

Everything goes into one JSON file (``visage_bench_<run>.json``).
"""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PARTS = ("reads", "preload", "render", "app")
QUALITY = 95  # the live view's JPEG quality
WINDOW = (1600, 900)
SYNTHETIC_N = (100_000, 1_000_000, 10_000_000, 100_000_000)
# Bytes a synthetic point's own arrays take (positions, radius, colour, and
# PyVista's copies); drawing it adds budget.draw_bytes_per_point().  A
# cloud is skipped when it wouldn't fit in the memory cap.
_BYTES_PER_POINT = 56


def _peak_rss_gb() -> float:
    """This process's peak resident memory so far, GB."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024**3 if sys.platform == "darwin" else 1024**2)


class _PeakSampler:
    """Samples this process and every process it started, in the
    background: memory (visage.utils.budget.used_bytes; `peak` is the
    highest seen) every `every` seconds, and once a second how many cores
    were busy and how fast files were read, kept as a series (`usage`)."""

    def __init__(self, every: float = 0.2) -> None:
        import threading

        self.peak = 0
        self.child_peak = 0  # the most any one worker process held
        self.series: list = []  # [t, cores busy, memory GB, read MB/s]
        self._stop = threading.Event()
        self._every = every
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from visage.utils import budget

        t0 = last = time.perf_counter()
        seen: dict = {}  # pid -> (cpu seconds, bytes read) at last look
        while not self._stop.is_set():
            mem = budget.used_bytes()
            self.peak = max(self.peak, mem)
            self.child_peak = max(self.child_peak, self._largest_child())
            now = time.perf_counter()
            if now - last >= 1.0:
                cpu, read = self._tree_deltas(seen)
                dt = now - last
                self.series.append(
                    [
                        round(now - t0, 1),
                        round(cpu / dt, 2),
                        round(mem / 1024**3, 2),
                        round(read / dt / 1024**2, 1),
                    ]
                )
                last = now
            self._stop.wait(self._every)

    @staticmethod
    def _largest_child() -> int:
        try:
            import psutil

            from visage.utils import budget

            return max(
                (budget.process_bytes(c) for c in psutil.Process().children()),
                default=0,
            )
        except Exception:
            return 0

    @staticmethod
    def _tree_deltas(seen: dict) -> tuple[float, int]:
        """CPU seconds and bytes read by the process tree since the last
        call (processes that ended in between lose their last second)."""
        try:
            import psutil
        except ImportError:
            return 0.0, 0
        cpu = 0.0
        read = 0
        me = psutil.Process()
        alive = {}
        first = not seen  # the first look only sets the starting point
        for proc in [me, *me.children(recursive=True)]:
            try:
                with proc.oneshot():
                    t = proc.cpu_times()
                    c = t.user + t.system
                    try:
                        r = proc.io_counters().read_chars  # Linux
                    except (AttributeError, psutil.Error, NotImplementedError):
                        r = 0
            except (psutil.Error, OSError):
                continue
            # A process started since the last look counts from zero.
            c0, r0 = (c, r) if first else seen.get(proc.pid, (0.0, 0))
            cpu += max(0.0, c - c0)
            read += max(0, r - r0)
            alive[proc.pid] = (c, r)
        seen.clear()
        seen.update(alive)
        return cpu, read

    def stop(self) -> float:
        from visage.utils import budget

        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, budget.used_bytes())
        return self.peak / 1024**3

    def usage(self) -> dict:
        """Averages over the part, and the series."""
        from visage import system

        s = self.series
        cores = system.cpu_count()
        busy = [x[1] for x in s]
        reads = [x[3] for x in s]
        return dict(
            worker_peak_gb=round(self.child_peak / 1024**3, 2),
            cores=cores,
            cores_busy_mean=round(sum(busy) / len(busy), 2) if s else 0.0,
            cores_busy_median=round(_median(busy), 2) if s else 0.0,
            read_mb_s_mean=round(sum(reads) / len(reads), 1) if s else 0.0,
            series=s,
        )


def _median(values) -> float:
    v = sorted(values)
    return float(v[len(v) // 2]) if v else float("nan")


def _cuts() -> dict:
    """The viewer's default cuts for a box: resolution from particles."""
    from visage.utils import resolution

    return dict(
        min_particles=resolution.particles("box"),
        min_halo_mass=1.0e10,
        min_stellar_mass=0.0,
    )


def _loader(par: str, n_jobs: int | None = None):
    from visage.io.par_reader import parse_par
    from visage.io.snapshot_table import SnapshotTable
    from visage.parallel.loader import SnapshotLoader

    cfg = parse_par(par)
    table = SnapshotTable(cfg.snap_list_path)
    loader = SnapshotLoader(
        config=cfg, snap_table=table, n_jobs=n_jobs, **_cuts()
    )
    return cfg, table, loader


# ── Part 1: reads ────────────────────────────────────────────────────


def _files(cfg) -> dict:
    """Sizes on disk of the galaxy rank files and tree files, and the
    compression filter of the galaxy datasets."""
    import h5py

    from visage.io import halo_reader, sage_files

    gal = sage_files.galaxy_files(cfg.hdf5_path)
    trees = halo_reader._resolve_tree_files(
        Path(cfg.tree_dir),
        cfg.tree_name,
        cfg.first_file,
        cfg.last_file,
        getattr(cfg, "tree_type", ""),
    )
    compression = None
    with h5py.File(gal[0], "r") as f:
        snaps = sorted(k for k in f if k.startswith("Snap"))
        for key in f[snaps[-1]] if snaps else ():
            obj = f[snaps[-1]][key]
            if isinstance(obj, h5py.Dataset):
                compression = obj.compression
                if obj.shuffle:
                    compression = f"{compression}+shuffle"
                break
    return dict(
        galaxy_files=len(gal),
        galaxy_bytes=sum(p.stat().st_size for p in gal),
        tree_files=len(trees),
        tree_bytes=sum(Path(p).stat().st_size for p in trees),
        compression=compression or "none",
    )


# Snapshots the reads part times, spread through the run: enough for the
# trends, few enough that a big box takes minutes, not hours.
SAMPLED_SNAPSHOTS = 8


def _sampled(count: int, written: list[int] | None = None) -> list[int]:
    """SAMPLED_SNAPSHOTS snapshots spread evenly, the last first: of those
    the run wrote (`written`), or of all `count`."""
    pool = sorted(written) if written else list(range(count))
    if len(pool) <= SAMPLED_SNAPSHOTS:
        return pool[::-1]
    picks = np.linspace(len(pool) - 1, 0, SAMPLED_SNAPSHOTS).round()
    return sorted({pool[int(p)] for p in picks}, reverse=True)


def _preload(par: str, n_jobs: int | None) -> dict:
    """Throughput: every written snapshot loaded the way a viewer preloads
    them (the last one in-process, then the rest by the reader processes,
    as many at once as cores and memory allow), timed as a whole."""
    from visage.io import galaxy_reader, halo_reader
    from visage.parallel import loader as ld

    galaxy_reader.VERBOSE = False
    halo_reader.VERBOSE = False
    cfg, table, loader = _loader(par, n_jobs)
    try:
        t0 = time.perf_counter()
        loader.get(table.count - 1)  # what the view shows first
        t1 = time.perf_counter()
        futures = loader.preload_all()
        with ld.background_needed():  # nothing on screen to wait for
            for f in futures:
                f.result()
        t2 = time.perf_counter()
        return dict(
            snapshots=len(futures),
            first_s=t1 - t0,
            rest_s=t2 - t1,
            held=len(loader._cached_load._items),
            evictions=loader._cached_load.evictions,
        )
    finally:
        loader.shutdown()


def _reads(par: str, n_jobs: int | None) -> dict:
    from visage.io import galaxy_reader, halo_reader
    from visage.parallel.loader import snapshot_bytes
    from visage.utils.environment import Environment

    galaxy_reader.VERBOSE = False
    halo_reader.VERBOSE = False

    t = time.perf_counter()
    cfg, table, loader = _loader(par, n_jobs)
    out = dict(open_s=time.perf_counter() - t)
    out.update(_files(cfg))

    snaps = []
    last = table.count - 1
    z0 = None
    from visage.io.sage_files import written_snapshots

    written = written_snapshots(cfg.hdf5_path)
    for snap in _sampled(table.count, written):  # the last snapshot first
        t0 = time.perf_counter()
        gals = loader.load_galaxies(snap)
        t1 = time.perf_counter()
        halos = loader.load_halos(snap)
        t2 = time.perf_counter()
        loader.derive(snap, halos, gals)
        t3 = time.perf_counter()
        snaps.append(
            dict(
                snap=snap,
                z=float(table.snap_to_z(snap)),
                galaxies=int(gals.count),
                halos=int(halos.count),
                galaxies_s=t1 - t0,
                halos_s=t2 - t1,
                derive_s=t3 - t2,
                held_bytes=snapshot_bytes((halos, gals)),
            )
        )
        print(
            f"   snap {snap:3d}: {gals.count:>11,} galaxies "
            f"{t1 - t0:6.2f} s, {halos.count:>11,} haloes {t2 - t1:6.2f} s, "
            f"derived {t3 - t2:5.2f} s",
            flush=True,
        )
        if snap == last:
            z0 = gals
        del gals, halos
    out["snapshots"] = snaps
    # The totals over every snapshot, interpolated between the sampled ones
    # (both change smoothly from snapshot to snapshot).
    order = sorted(snaps, key=lambda s: s["snap"])
    at = [s["snap"] for s in order]
    # Every snapshot the run wrote (only those hold galaxies).
    every = np.array(written) if written else np.arange(table.count)
    out["sampled_snapshots"] = len(snaps)
    out["snapshot_count"] = table.count
    out["written_snapshots"] = len(written) if written else table.count

    t = time.perf_counter()
    Environment(z0)
    out["environment_s"] = time.perf_counter() - t
    out["galaxies_z0"] = int(z0.count)
    out["galaxies_all"] = int(
        round(np.interp(every, at, [s["galaxies"] for s in order]).sum())
    )
    out["held_bytes_all"] = int(
        round(np.interp(every, at, [s["held_bytes"] for s in order]).sum())
    )
    out["peak_rss_gb"] = _peak_rss_gb()
    loader.shutdown()
    return out


# ── Part 2: render ───────────────────────────────────────────────────


def _renderer() -> dict:
    import pyvista as pv

    from visage import system

    pl = pv.Plotter(off_screen=True, window_size=[64, 64])
    pl.add_mesh(pv.Sphere())
    pl.ren_win.Render()
    info = system.parse_capabilities(pl.ren_win.ReportCapabilities())
    pl.close()
    if info is None:
        return dict(renderer="unknown", software=None)
    return dict(
        renderer=info.renderer, version=info.version, software=info.software
    )


def _time_frames(positions, radii, colours, max_frames=20, max_s=60.0):
    """Draw the points as the live view draws galaxies (Gaussian splats)
    and time render, read-back and JPEG encode per frame while orbiting."""
    import io

    import numpy as np
    import pyvista as pv
    from PIL import Image
    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

    pl = pv.Plotter(off_screen=True, window_size=list(WINDOW))
    pl.set_background("black")
    cloud = pv.PolyData(np.ascontiguousarray(positions, np.float32))
    cloud["rgb"] = colours
    cloud["radius"] = radii
    actor = pl.add_mesh(
        cloud,
        scalars="rgb",
        rgb=True,
        style="points_gaussian",
        emissive=True,
        show_scalar_bar=False,
        render=False,
    )
    actor.mapper.SetScaleArray("radius")
    pl.reset_camera()
    win = pl.ren_win
    t = time.perf_counter()
    win.Render()  # first frame: buffers uploaded, shaders compiled
    first = time.perf_counter() - t
    w2i = vtkWindowToImageFilter()
    w2i.SetInput(win)
    w2i.ReadFrontBufferOff()
    w2i.ShouldRerenderOff()
    w2i.SetInputBufferTypeToRGB()
    render, read, enc, kb = [], [], [], []
    start = time.perf_counter()
    for k in range(max_frames):
        pl.camera.azimuth = 2.0 * k
        t0 = time.perf_counter()
        win.Render()
        try:
            win.WaitForCompletion()
        except AttributeError:
            pass
        t1 = time.perf_counter()
        w2i.Modified()
        w2i.Update()
        img = w2i.GetOutput()
        w, h, _ = img.GetDimensions()
        px = memoryview(img.GetPointData().GetScalars())
        t2 = time.perf_counter()
        buf = io.BytesIO()
        Image.frombuffer("RGB", (w, h), px, "raw", "RGB", 0, -1).save(
            buf, "JPEG", quality=QUALITY
        )
        t3 = time.perf_counter()
        render.append(t1 - t0)
        read.append(t2 - t1)
        enc.append(t3 - t2)
        kb.append(len(buf.getvalue()) / 1024)
        if t3 - start > max_s:
            break
    pl.close()
    frame = _median(
        [a + b + c for a, b, c in zip(render, read, enc, strict=True)]
    )
    return dict(
        first_frame_s=first,
        frames=len(render),
        render_ms=1000 * _median(render),
        readback_ms=1000 * _median(read),
        encode_ms=1000 * _median(enc),
        frame_ms=1000 * frame,
        fps=1.0 / frame if frame > 0 else None,
        frame_kb=_median(kb),
    )


def _render(par: str, n_jobs: int | None) -> dict:
    import numpy as np

    from visage.io import galaxy_reader
    from visage.utils.sizing import galaxy_world_radii_rvir

    galaxy_reader.VERBOSE = False
    out = dict(window=list(WINDOW), quality=QUALITY, **_renderer())
    cfg, table, loader = _loader(par, n_jobs)
    rng = np.random.default_rng(0)

    gals = loader.load_galaxies(table.count - 1)
    n = int(gals.count)
    radii = galaxy_world_radii_rvir(gals.rvir, gals.mvir).astype(np.float32)
    colours = rng.uniform(0.3, 1.0, (n, 3)).astype(np.float32)
    print(f"   the model's last snapshot: {n:,} galaxies", flush=True)
    out["model"] = dict(
        points=n, **_time_frames(gals.positions, radii, colours)
    )
    del gals, radii, colours

    from visage.utils import budget

    # What the cap leaves after the program's own cost (not the machine's
    # RAM: a big node would otherwise run sizes the cap can't hold).
    room = budget.cap_bytes() - budget.OVERHEAD_BYTES
    box = float(cfg.box_size)
    out["synthetic"] = []
    for n in SYNTHETIC_N:
        if n * (_BYTES_PER_POINT + budget.draw_bytes_per_point()) > room:
            print(f"   {n:,} random points: skipped (memory)", flush=True)
            out["synthetic"].append(dict(points=n, skipped="memory"))
            continue
        print(f"   {n:,} random points", flush=True)
        pos = rng.uniform(0.0, box, (n, 3)).astype(np.float32)
        rad = rng.uniform(0.02, 0.3, n).astype(np.float32)
        col = rng.uniform(0.3, 1.0, (n, 3)).astype(np.float32)
        out["synthetic"].append(dict(points=n, **_time_frames(pos, rad, col)))
        del pos, rad, col
    out["peak_rss_gb"] = _peak_rss_gb()
    loader.shutdown()
    return out


# ── Part 3: the whole app ────────────────────────────────────────────


def _too_big(par: str, n_jobs: int | None) -> dict | None:
    """What ViSAGE says when the model is too big for the cap (it refuses
    to open it, saying what it needs), as a result; None if it fits."""
    from visage.io.par_reader import parse_par
    from visage.io.snapshot_table import SnapshotTable
    from visage.parallel.loader import SnapshotLoader, biggest_snapshot_points
    from visage.utils import budget

    cfg = parse_par(par)
    loader = SnapshotLoader(cfg, SnapshotTable(cfg.snap_list_path), **_cuts())
    try:
        points = biggest_snapshot_points(loader)
    finally:
        loader.shutdown()
    need = budget.need_bytes(points)
    if need <= budget.cap_bytes():
        return None
    return dict(
        refused=True,
        need_gb=need / budget.GB,
        biggest_snapshot_points=points,
        message=str(budget.TooBig(Path(par).stem, need, points)),
    )


def _app(par: str, n_jobs: int | None) -> dict:
    import asyncio

    from visage.app import create_app
    from visage.io import galaxy_reader, halo_reader
    from visage.parallel.loader import background_needed
    from visage.utils import frame_delivery

    galaxy_reader.VERBOSE = False
    halo_reader.VERBOSE = False
    out: dict = {}
    refused = _too_big(par, n_jobs)
    if refused:
        print(f"   not opened: {refused['message']}", flush=True)
        return refused
    t = time.perf_counter()
    server, scene = create_app(
        par_path=par, n_jobs=n_jobs if n_jobs else -1, **_cuts()
    )
    out["create_app_s"] = time.perf_counter() - t
    state = server.state
    win = scene.plotter.ren_win
    win.SetSize(*WINDOW)
    grabbers: dict = {}
    t1 = time.perf_counter()
    frame_delivery.render_jpeg(win, QUALITY, grabbers)
    out["first_frame_s"] = time.perf_counter() - t1
    out["time_to_first_frame_s"] = time.perf_counter() - t
    print(
        f"   first frame {out['time_to_first_frame_s']:.1f} s after start",
        flush=True,
    )

    lag: list[float] = []

    async def _watch():
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(0.05)
            lag.append(max(0.0, time.perf_counter() - t0 - 0.05))

    async def _action(name, fn, settle=2.0):
        lag.clear()
        t0 = time.perf_counter()
        fn()
        state.flush()
        took = time.perf_counter() - t0
        frame_delivery.render_jpeg(win, QUALITY, grabbers)
        shown = time.perf_counter() - t0
        await asyncio.sleep(settle)
        out[name] = dict(
            action_ms=1000 * took,
            to_frame_ms=1000 * shown,
            lag_worst_ms=1000 * max(lag or [0.0]),
        )
        print(f"   {name}: {1000 * shown:.0f} ms to the new frame", flush=True)

    def _set(**kw):
        def f():
            for k, v in kw.items():
                state[k] = v

        return f

    async def main():
        server.start(
            port=0,
            open_browser=False,
            exec_mode="task",
            timeout=0,
            show_connection_info=False,
            disable_logging=True,
        )
        watcher = asyncio.get_running_loop().create_task(_watch())
        m = scene.active_model

        # Every snapshot, as behind the start-up loading card.
        loader = m.loader
        t0 = time.perf_counter()
        futures = loader.preload_all()
        with background_needed():
            while not all(f.done() for f in futures):
                await asyncio.sleep(0.1)
        out["preload_s"] = time.perf_counter() - t0
        out["snapshots"] = len(futures)
        out["cache_bytes"] = int(loader.cache_nbytes)
        out["cache_budget_bytes"] = int(loader._cache_bytes)
        out["evictions"] = int(loader._cached_load.evictions)
        out["peak_rss_after_preload_gb"] = _peak_rss_gb()
        print(
            f"   preload of {len(futures)} snapshots: {out['preload_s']:.1f} s",
            flush=True,
        )

        # A drag: the camera turns and frames are made as fast as they can.
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < 5.0:
            scene.plotter.camera.azimuth = 1.0
            frame_delivery.render_jpeg(win, QUALITY, grabbers)
            n += 1
            await asyncio.sleep(0)
        out["drag_fps"] = n / (time.perf_counter() - t0)
        print(f"   drag: {out['drag_fps']:.1f} frames/s", flush=True)

        await _action("colour_by_ssfr", _set(galaxy_color_mode="ssfr"))
        if m.snap_count > 1:
            await _action("change_snapshot", _set(snap_num=m.current_snap - 1))

        # HD of the most massive galaxy (its group), within the memory cap.
        if state.has("hd_available") and state.hd_available:
            import numpy as np

            from visage.hd import settings as hd_settings
            from visage.utils import budget

            _, gal = m.loader.get(m.current_snap)
            state.nav_gal_idx = int(np.argmax(gal.stellar_mass))
            state.flush()
            await asyncio.sleep(1.0)
            t0 = time.perf_counter()
            server.controller.toggle_hd()
            state.flush()
            await asyncio.sleep(0.2)
            while state.hd_building and time.perf_counter() - t0 < 300:
                await asyncio.sleep(0.2)
            out["hd"] = dict(
                build_s=time.perf_counter() - t0,
                active=bool(state.hd_active),
                hd_mb=hd_settings.effective_mb(hd_settings.load()),
                preset_mb=hd_settings.load()["memory_mb"],
                held_while_open_bytes=int(loader.cache_nbytes),
                cap_gb=budget.cap_gb(),
            )
            frame_delivery.render_jpeg(win, QUALITY, grabbers)
            out["peak_rss_with_hd_gb"] = _peak_rss_gb()
            print(
                f"   HD: built in {out['hd']['build_s']:.1f} s "
                f"(active {out['hd']['active']}) with "
                f"{out['hd']['hd_mb']} MB of {out['hd']['preset_mb']} MB",
                flush=True,
            )
            server.controller.toggle_hd()
            state.flush()
            await asyncio.sleep(1.0)

            # HD's frame rate while dragging, for the most massive single,
            # pair and triplet (its halo's galaxies), Gas off and on.
            ids, size = np.unique(gal.central_id, return_counts=True)
            members = size[np.searchsorted(ids, gal.central_id)]
            out["hd_drag_fps"] = {}
            for n_gal, kind in ((1, "single"), (2, "pair"), (3, "triplet")):
                pick = np.flatnonzero(members == n_gal)
                if not len(pick):
                    continue
                state.nav_gal_idx = int(
                    pick[np.argmax(gal.stellar_mass[pick])]
                )
                state.flush()
                await asyncio.sleep(0.5)
                server.controller.toggle_hd()
                state.flush()
                for gas in (False, True):
                    state.hd_gas = gas
                    state.flush()
                    await asyncio.sleep(1.0)
                    t0 = time.perf_counter()
                    while (
                        state.hd_building or not state.hd_active
                    ) and time.perf_counter() - t0 < 300:
                        await asyncio.sleep(0.2)
                    for _ in range(10):  # warm up (shaders, textures)
                        frame_delivery.render_jpeg(win, QUALITY, grabbers)
                        await asyncio.sleep(0)
                    n, t0 = 0, time.perf_counter()
                    while time.perf_counter() - t0 < 5.0:
                        scene.plotter.camera.azimuth = 1.0
                        frame_delivery.render_jpeg(win, QUALITY, grabbers)
                        n += 1
                        await asyncio.sleep(0)
                    fps = n / (time.perf_counter() - t0)
                    out["hd_drag_fps"][
                        f"{kind}_gas_{'on' if gas else 'off'}"
                    ] = fps
                    print(
                        f"   HD drag, {kind}, Gas {'on' if gas else 'off'}: "
                        f"{fps:.1f} frames/s",
                        flush=True,
                    )
                server.controller.toggle_hd()
                state.flush()
                await asyncio.sleep(1.0)
        watcher.cancel()

    asyncio.run(main())
    out["peak_rss_gb"] = _peak_rss_gb()
    scene.active_model.loader.shutdown()
    from visage import procs

    procs.cleanup()  # as the app closes: HD's pool and the rest
    return out


# ── Running it ───────────────────────────────────────────────────────


def _child(part: str, par: str, result: str, n_jobs: int | None) -> None:
    from visage.utils import budget

    fn = dict(reads=_reads, preload=_preload, render=_render, app=_app)[part]
    sampler = _PeakSampler()
    data = fn(par, n_jobs)
    data["peak_tree_gb"] = sampler.stop()
    data["usage"] = sampler.usage()
    data["memory_cap_gb"] = budget.cap_gb()
    data["within_cap"] = data["peak_tree_gb"] <= budget.cap_gb()
    Path(result).write_text(json.dumps(data))


def _run_part(part: str, par: str, n_jobs: int | None) -> dict:
    from visage import procs

    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / f"{part}.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "visage.bench",
            part,
            par,
            str(result),
            str(n_jobs or 0),
        ]
        t = time.perf_counter()
        # Benchmark runs stay out of the user's recent-models list.
        env = {**os.environ, "VISAGE_NO_RECENT": "1"}
        with subprocess.Popen(
            cmd, start_new_session=not procs.IS_WINDOWS, env=env
        ) as proc:
            procs.track(proc)
            proc.wait()
        procs.untrack(proc)
        if proc.returncode or not result.exists():
            return dict(error=f"exited with code {proc.returncode}")
        data = json.loads(result.read_text())
    data["wall_s"] = time.perf_counter() - t
    return data


def run(
    par: str,
    out: str | Path | None = None,
    parts=PARTS,
    n_jobs: int | None = None,
) -> Path:
    """Run the chosen parts on ``par``; return the JSON file's path."""
    from visage import _version, system

    par = str(Path(par).resolve())
    name = Path(par).stem
    path = Path(out) if out else Path(f"visage_bench_{name}.json")
    data = dict(
        run=name,
        par=par,
        visage=_version.__version__,
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        host=platform.node(),
        system=system.system_summary(n_jobs),
        cpus=system.cpu_count(),
        ram_bytes=system.total_memory_bytes(),
        python=platform.python_version(),
    )
    print(f"ViSAGE bench: {name}\n{data['system']}", flush=True)
    for part in parts:
        print(f"\n== {part}", flush=True)
        data[part] = _run_part(part, par, n_jobs)
        path.write_text(json.dumps(data, indent=1))
        got = data[part]
        if "peak_tree_gb" in got:
            print(
                f"   peak memory {got['peak_tree_gb']:.2f} GB of a "
                f"{got['memory_cap_gb']:g} GB cap: "
                f"{'within' if got['within_cap'] else 'OVER'}",
                flush=True,
            )
        if part == "preload" and "snapshots" in got:
            print(
                f"   {got['snapshots']} snapshots: the first in "
                f"{got['first_s']:.1f} s, the other "
                f"{got['snapshots'] - 1} in {got['rest_s']:.1f} s; "
                f"{got['held']} held, "
                f"{got['evictions']} evicted",
                flush=True,
            )
        use = got.get("usage")
        if use and use["series"]:
            print(
                f"   used: {use['cores_busy_mean']:.1f} of {use['cores']} cores "
                f"on average ({100 * use['cores_busy_mean'] / use['cores']:.0f}%, "
                f"median {use['cores_busy_median']:.1f}), reads "
                f"{use['read_mb_s_mean']:.0f} MB/s on average; one worker "
                f"held at most {use['worker_peak_gb']:.2f} GB",
                flush=True,
            )
    print(f"\nWritten: {path.resolve()}", flush=True)
    return path


if __name__ == "__main__":  # one part, run by _run_part
    import traceback

    _part, _par, _result, _jobs = sys.argv[1:5]
    _code = 0
    try:
        _child(_part, _par, _result, int(_jobs) or None)
    except Exception:
        traceback.print_exc()
        _code = 1
    # Every worker process it started (readers, rank readers) ended first.
    from visage import procs

    procs.cleanup()
    sys.stdout.flush()
    sys.stderr.flush()
    # The loaders' thread pools would otherwise hold the exit.
    os._exit(_code)
