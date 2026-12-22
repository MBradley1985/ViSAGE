"""Platform / hardware detection (visage.system)."""

from __future__ import annotations

from pathlib import Path

import pytest

from visage import system
from visage.parallel import loader

# ── Windows <-> WSL paths ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "win, wsl",
    [
        (r"C:\Users\me\SAGE26", "/mnt/c/Users/me/SAGE26"),
        (r"D:/data/model_0.hdf5", "/mnt/d/data/model_0.hdf5"),
        (r"C:\Users\John Smith\SAGE26", "/mnt/c/Users/John Smith/SAGE26"),
        ("C:\\", "/mnt/c"),
        ("C:", "/mnt/c"),
        (r"\\wsl.localhost\Ubuntu\home\me\x", "/home/me/x"),
        (r"\\wsl$\Ubuntu-24.04\home\me", "/home/me"),
        (r"input\millennium.par", "input/millennium.par"),
        ("/already/linux", "/already/linux"),
    ],
)
def test_to_wsl_path(win, wsl):
    assert system.to_wsl_path(win) == wsl


@pytest.mark.parametrize(
    "wsl, distro, win",
    [
        ("/mnt/c/Users/me/SAGE26", None, r"C:\Users\me\SAGE26"),
        ("/mnt/d", None, "D:\\"),
        ("/home/me/x.h5", "Ubuntu", r"\\wsl.localhost\Ubuntu\home\me\x.h5"),
        ("/home/me/x.h5", None, "/home/me/x.h5"),
        ("./millennium_pso", "Ubuntu", "./millennium_pso"),
    ],
)
def test_from_wsl_path(wsl, distro, win):
    assert system.from_wsl_path(wsl, distro) == win


def test_wsl_path_round_trip():
    p = r"C:\Users\me\sage_outputs\lightcone\lightcone.h5"
    assert system.from_wsl_path(system.to_wsl_path(p)) == p


def test_native_path_translates_only_on_windows():
    assert str(system.native_path("/mnt/c/x/y", windows=True)) == "C:\\x\\y"
    assert system.native_path("/mnt/c/x/y", windows=False) == Path(
        "/mnt/c/x/y"
    )


@pytest.mark.skipif(not system.IS_WINDOWS, reason="Windows paths")
def test_par_reader_reads_wsl_paths_on_windows(tmp_path):
    """A .par written for SAGE running in WSL opens natively on Windows."""
    from visage.io.par_reader import parse_par

    par = tmp_path / "input" / "m.par"
    par.parent.mkdir()
    par.write_text(
        "OutputDir   /mnt/c/sage/output/m\n"
        "SimulationDir   /mnt/d/trees\n"
        "FileWithSnapList  trees/m.a_list\n"
    )
    cfg = parse_par(par)
    assert cfg.output_dir == Path("C:/sage/output/m")
    assert cfg.simulation_dir == Path("D:/trees")
    assert cfg.snap_list_path == tmp_path / "trees" / "m.a_list"


# ── memory / CPUs ─────────────────────────────────────────────────────────


def test_memory_and_cpus_detected():
    mem = system.total_memory_bytes()
    assert mem is not None and mem > 256 * 1024**2
    assert system.cpu_count() >= 1
    assert 1 <= system.default_workers() <= system.cpu_count()


def _laptop(monkeypatch):
    from visage.utils import budget

    budget.set_cap_gb(None)
    for k in (
        "VISAGE_CACHE_GB",
        "VISAGE_MEMORY_GB",
        "VISAGE_HPC",
        "SLURM_JOB_ID",
    ):
        monkeypatch.delenv(k, raising=False)
    return budget


def test_default_cache_is_the_budgets_share(monkeypatch):
    # The memory cap (visage.utils.budget), not the machine's RAM, sizes it.
    budget = _laptop(monkeypatch)
    for ram in (32 * 1024**3, None):
        monkeypatch.setattr(system, "total_memory_bytes", lambda r=ram: r)
        assert loader.default_cache_bytes() == budget.cache_bytes()
    assert budget.cache_bytes() == (
        4 * 1024**3 - budget.OVERHEAD_BYTES - budget.DRAW_RESERVE_BYTES
    )


def test_default_cache_env_override_stays_within_the_budget(monkeypatch):
    budget = _laptop(monkeypatch)
    monkeypatch.setenv("VISAGE_CACHE_GB", "1")
    assert loader.default_cache_bytes() == 1 * 1024**3
    monkeypatch.setenv("VISAGE_CACHE_GB", "64")
    assert loader.default_cache_bytes() == budget.cache_bytes()


def test_system_summary_mentions_cpus_and_ram():
    line = system.system_summary(3, 2 * 1024**3)
    assert "CPUs (3 workers)" in line
    assert "cache 2.0 GB" in line


# ── rendering / GPU ───────────────────────────────────────────────────────

_CAPS = """
OpenGL vendor string:  NVIDIA Corporation
OpenGL renderer string:  NVIDIA GeForce RTX 4060 Laptop GPU/PCIe/SSE2
OpenGL version string:  4.6.0 NVIDIA 560.94
OpenGL extensions:
"""


def test_parse_capabilities():
    info = system.parse_capabilities(_CAPS)
    assert info.vendor == "NVIDIA Corporation"
    assert info.renderer.startswith("NVIDIA GeForce RTX 4060")
    assert not info.software
    assert "OpenGL 4.6.0" in info.describe()


@pytest.mark.parametrize(
    "renderer",
    [
        "llvmpipe (LLVM 17.0.6, 256 bits)",
        "GDI Generic",
        "Microsoft Basic Render Driver",
    ],
)
def test_software_renderers_flagged(renderer):
    info = system.parse_capabilities(f"OpenGL renderer string: {renderer}")
    assert info.software


def test_parse_capabilities_without_context():
    assert system.parse_capabilities("") is None


class _FakeRenWin:
    def __init__(self):
        self.observers = {}

    def AddObserver(self, event, cb):
        self.observers[len(self.observers) + 1] = cb
        return len(self.observers)

    def RemoveObserver(self, tag):
        self.observers.pop(tag)

    def ReportCapabilities(self):
        return _CAPS

    def render(self):
        for cb in list(self.observers.values()):
            cb(self, "EndEvent")


def test_report_renderer_once_fires_once():
    win = _FakeRenWin()
    seen = []
    system.report_renderer_once(win, seen.append)
    win.render()
    win.render()
    assert len(seen) == 1
    assert seen[0].renderer.startswith("NVIDIA")


def test_report_renderer_on_real_vtk_window():
    pv = pytest.importorskip("pyvista")
    pl = pv.Plotter(off_screen=True, window_size=[64, 64])
    seen = []
    system.report_renderer_once(pl.ren_win, seen.append)
    pl.add_mesh(pv.Sphere())
    pl.ren_win.Render()
    pl.close()
    assert len(seen) == 1 and seen[0].renderer


@pytest.mark.parametrize(
    "name, discrete",
    [
        ("NVIDIA GeForce RTX 4060 Laptop GPU", True),
        ("NVIDIA RTX A2000", True),
        ("AMD Radeon RX 7600", True),
        ("AMD Radeon Pro W6600", True),
        ("AMD Radeon(TM) Graphics", False),
        ("AMD Radeon 780M Graphics", False),
        ("AMD Radeon RX Vega 11 Graphics", False),
        ("Intel(R) UHD Graphics 620", False),
        ("Intel(R) Iris(R) Xe Graphics", False),
        ("Intel(R) Arc(TM) Graphics", False),
        ("Intel(R) Arc(TM) A770 Graphics", True),
    ],
)
def test_is_discrete_gpu(name, discrete):
    assert system.is_discrete_gpu(name) is discrete


def test_gpu_preference_system_mode_does_nothing():
    assert system.apply_gpu_preference("system") is None


@pytest.mark.skipif(system.IS_WINDOWS, reason="non-Windows behaviour")
def test_gpu_preference_auto_is_a_noop_off_windows(monkeypatch):
    before = dict(__import__("os").environ)
    assert system.apply_gpu_preference("auto") is None
    assert dict(__import__("os").environ) == before


def test_offscreen_choice(monkeypatch):
    monkeypatch.setattr(system, "IS_WINDOWS", True)
    monkeypatch.setattr(system, "IS_LINUX", False)
    assert system.prefer_offscreen_rendering()

    monkeypatch.setattr(system, "IS_WINDOWS", False)
    monkeypatch.setattr(system, "IS_LINUX", True)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert system.prefer_offscreen_rendering()  # headless HPC node
    monkeypatch.setenv("DISPLAY", ":0")
    assert not system.prefer_offscreen_rendering()

    monkeypatch.setattr(system, "IS_LINUX", False)
    assert not system.prefer_offscreen_rendering()  # macOS


# ── responsiveness / --perf ───────────────────────────────────────────────


def test_tune_for_interactivity():
    notes = system.tune_for_interactivity()
    if system.IS_WINDOWS:
        assert "1 ms timer resolution" in notes
    else:
        assert notes == []


def test_perf_describe():
    from visage.utils import perf

    st = perf._Stats()
    assert perf.describe(st, 5.0) is None  # idle: say nothing
    st.frames, st.frame_s, st.bytes = 50, 0.5, 50 * 400 * 1024
    st.renders, st.render_s, st.size = 50, 0.25, (1600, 900)
    line = perf.describe(st, 5.0)
    assert line == (
        "perf: 10.0 fps · 1600x900 · render 5.0 ms · frame 10.0 ms · "
        "between 90 ms · 400 KB (3.9 MB/s)"
    )


def test_perf_install_times_real_frames(monkeypatch):
    pv = pytest.importorskip("pyvista")
    from trame_vtk.modules.vtk.protocols import vtkWebPublishImageDelivery

    from visage.utils import perf

    monkeypatch.setattr(
        vtkWebPublishImageDelivery,
        "still_render",
        lambda self, options: {"memsize": 1000, "size": [64, 48]},
    )
    pl = pv.Plotter(off_screen=True, window_size=[64, 48])
    lines = []
    perf.install(pl.ren_win, interval=0.05, out=lines.append)

    async def go():
        for _ in range(5):
            pl.ren_win.Render()
            vtkWebPublishImageDelivery.still_render(None, {})
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)

    import asyncio

    asyncio.run(go())
    pl.close()
    assert lines and lines[0].startswith("perf: ") and "64x48" in lines[0]
    assert "render " in lines[0]


def test_session_options_survive_relaunch(monkeypatch):
    """Opening a model from the wizard restarts ViSAGE; options the user
    started with (e.g. --perf) must come along."""
    from visage import cli

    monkeypatch.delenv("VISAGE_PERF", raising=False)
    monkeypatch.delenv("VISAGE_GPU", raising=False)
    parser = cli.build_parser()
    # Any worker count other than this machine's default.
    jobs = str(system.default_workers() + 5)
    args = parser.parse_args(
        ["--perf", "--gpu", "high", "--n-jobs", jobs, "--port", "9000"]
    )
    assert cli.session_args(args, parser) == [
        "--n-jobs",
        jobs,
        "--gpu",
        "high",
        "--perf",
    ]
    assert cli.session_args(parser.parse_args([]), parser) == []

    launched = []
    monkeypatch.setattr(system, "SESSION_ARGS", ["--perf"])
    monkeypatch.setattr(system, "IS_WINDOWS", False)
    monkeypatch.setattr(
        system.os, "execve", lambda exe, a, env: launched.append((a, env))
    )
    system.relaunch_visage(["--par", "m.par", "--port", "8080"])
    argv, env = launched[0]
    assert argv[-5:] == ["--par", "m.par", "--port", "8080", "--perf"]
    # The same copy of ViSAGE, not whichever `visage` is on the PATH.
    assert argv[1:3] == ["-m", "visage.cli"]
    here = str(system.Path(system.__file__).resolve().parent.parent)
    assert env["PYTHONPATH"].split(system.os.pathsep)[0] == here


def test_headless_gpu_node_draws_with_egl(monkeypatch, tmp_path):
    """No display but an NVIDIA device: VTK is pointed at EGL (the GPU)
    rather than falling back to software rendering; a display, or a choice
    already made, is left alone."""
    from pathlib import Path as P

    from visage import system

    monkeypatch.setattr(system, "IS_LINUX", True)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("VTK_DEFAULT_OPENGL_WINDOW", raising=False)
    real_exists = P.exists
    monkeypatch.setattr(
        system.Path,
        "exists",
        lambda self: str(self) == "/dev/nvidia0" or real_exists(self),
    )
    # A compute-only driver (no NVIDIA EGL, as OzSTAR's): the CPU draws.
    monkeypatch.setattr(system, "_nvidia_egl", lambda: False)
    assert system.use_gpu_when_headless() is None
    monkeypatch.setattr(system, "_nvidia_egl", lambda: True)
    assert system.use_gpu_when_headless() == "vtkEGLRenderWindow"
    assert system.os.environ["VTK_DEFAULT_OPENGL_WINDOW"] == (
        "vtkEGLRenderWindow"
    )
    monkeypatch.setenv("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")
    assert system.use_gpu_when_headless() is None  # their choice stays
    monkeypatch.delenv("VTK_DEFAULT_OPENGL_WINDOW")
    monkeypatch.setenv("DISPLAY", ":0")
    assert system.use_gpu_when_headless() is None
