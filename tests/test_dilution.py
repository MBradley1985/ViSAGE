"""Point dilution: off changes nothing; on, the sample is fixed (no galaxy
pops in or out as snapshots or filters change), its size is chosen once,
and full detail is drawn for saved images then put back."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from visage.scene import dilution as dl
from visage.utils import budget


@pytest.fixture
def d():
    return dl.Dilution()


def _draws(monkeypatch, bytes_per_point):
    """Drawing costs as on Linux (64) or on a Mac (640, graphics memory
    counted)."""
    monkeypatch.setattr(
        budget, "draw_bytes_per_point", lambda: bytes_per_point
    )


def _snap(ids):
    return SimpleNamespace(count=len(ids), galaxy_id=np.asarray(ids))


def test_off_draws_exactly_what_the_other_masks_show(d):
    snap = _snap(np.arange(10_000))
    base = np.random.default_rng(0).random(10_000) > 0.3
    mask, frac = d.thin({}, snap, base, snap.galaxy_id)
    assert mask is base and frac == 1.0
    assert d.thin({}, snap, None, snap.galaxy_id) == (None, 1.0)


def test_small_layers_are_never_thinned(d):
    d.target = 1000
    d.enabled = True
    snap = _snap(np.arange(800))
    assert d.thin({}, snap, None, snap.galaxy_id) == (None, 1.0)


def test_same_galaxies_drawn_in_every_snapshot(d):
    d.switch_on(drawn=0)
    d.target = 2_000
    owner = {}
    ids = np.arange(20_000) * 7 + 3
    a, f = d.thin(owner, _snap(ids), None, ids)
    assert 0.05 < f <= 0.1 and abs(a.mean() - f) < 0.01
    # The next snapshot: some galaxies gone, some new, a different count.
    later = np.concatenate([ids[5_000:], np.arange(5_000) * 7 + 10**7])
    b, f2 = d.thin(owner, _snap(later), None, later)
    assert f2 == f  # the fraction is fixed once
    drawn_a = set(ids[a])
    drawn_b = set(later[b])
    both = set(ids) & set(later)
    assert drawn_a & both == drawn_b & both  # nobody popped in or out


def test_a_filter_only_removes(d):
    d.switch_on(drawn=0)
    d.target = 2_000
    owner = {}
    ids = np.arange(20_000)
    snap = _snap(ids)
    full, _ = d.thin(owner, snap, None, ids)
    keep = ids % 3 == 0
    filtered, _ = d.thin(owner, snap, keep, ids)
    assert np.array_equal(filtered, full & keep)


def test_size_is_chosen_once_from_frame_times(d, monkeypatch):
    _draws(monkeypatch, 64)
    for _ in range(10):
        d.note_frame(0.066)  # 66 ms with 4M drawn: half of that fits 33 ms
    d.switch_on(drawn=4_000_000)
    assert d.target == pytest.approx(2_000_000, rel=0.01)
    target = d.target
    for _ in range(30):
        d.note_frame(0.010)  # faster frames later change nothing
    assert d.target == target


def test_full_detail_draws_everything_then_puts_the_sample_back(monkeypatch):
    calls = []

    class Layer:
        _snapshot = object()

        def _redraw(self):
            calls.append(dl.DILUTION.active)

    scene = SimpleNamespace(
        _models={
            "m": SimpleNamespace(galaxy_layer=Layer(), halo_layer=Layer())
        }
    )
    monkeypatch.setattr(dl.DILUTION, "enabled", True)
    with dl.full_detail(scene):
        assert not dl.DILUTION.active
    assert dl.DILUTION.active
    # Galaxies and haloes drawn in full, then the sample again.
    assert calls == [False, False, True, True]


def test_full_frames_fall_back_to_the_shown_frame():
    dl.FULL_FRAMES.clear()
    assert dl.full_frame("shown") == "shown"
    dl.FULL_FRAMES["shown"] = "full"
    assert dl.full_frame("shown") == "full"
    dl.FULL_FRAMES.clear()


def test_the_app_wiring_runs(mini_par_path, monkeypatch):
    """The panel's dilution callbacks run in the real app (a numpy name
    clash once made every frame callback raise)."""
    monkeypatch.setenv("VISAGE_NO_RECENT", "1")
    monkeypatch.setenv("VISAGE_DILUTE_TARGET", "5")
    from visage.app import create_app
    from visage.utils import frame_delivery as fd

    n_before = len(fd.on_frame)
    server, scene = create_app(
        par_path=str(mini_par_path), min_particles=20, min_stellar_mass=0.0
    )
    try:
        callbacks = fd.on_frame[n_before:]
        assert callbacks
        state = server.state
        state.ready()  # (as when served: changes reach their handlers)
        for fn in callbacks:
            fn()
        state.dilute_ok = True
        state.dilute = True
        state.flush()
        assert dl.DILUTION.enabled and dl.DILUTION.target == 5
        # The sample follows the real camera, haloes as well as galaxies.
        assert dl.DILUTION.camera is not None
        m = scene.active_model
        for layer in (m.galaxy_layer, m.halo_layer):
            assert isinstance(layer._thin.get("p"), np.ndarray)
        for fn in callbacks:
            fn()

        # Switched on before the event loop ran: the first frame drawn in
        # it starts following the camera.
        async def first_frame():
            for fn in callbacks:
                fn()
            return [t.get_coro().__name__ for t in asyncio.all_tasks()]

        assert "_lod_loop" in asyncio.run(first_frame())
        state.snap_num = scene.active_model.current_snap - 1
        state.flush()
        state.dilute = False
        state.flush()
        assert not dl.DILUTION.enabled
    finally:
        del fd.on_frame[n_before:]
        dl.DILUTION.switch_off()
        for m in scene._models.values():
            m.loader.shutdown()


def _cloud(n=200_000, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 100, (n, 3)).astype(np.float32)


def test_the_sample_follows_the_camera(d):
    """Seen from inside the box: near galaxies all drawn, far ones thinned,
    the budget kept, and fewer drawn behind the camera than ahead."""
    pos = _cloud()
    snap = SimpleNamespace(count=len(pos))
    d.switch_on(1)
    d.target = 20_000
    d.look_from((50, 50, 50), (50, 50, 100), 30)
    keep, p = d.thin({}, snap, None, np.arange(len(pos)) + 1, positions=pos)
    assert isinstance(p, np.ndarray) and len(p) == len(pos)
    assert abs(keep.sum() - 20_000) < 0.05 * 20_000
    dist = np.linalg.norm(pos - 50, axis=1)
    in_view = (pos[:, 2] - 50) / np.maximum(dist, 1e-6) > np.cos(
        np.radians(20)
    )
    near = (dist < 10) & in_view
    assert near.any() and np.all(p[near] == 1) and np.all(keep[near])
    far = (dist > 40) & in_view
    assert p[far].max() < 0.5  # thinned: everything within ~20 drawn
    behind = (dist > 20) & (pos[:, 2] < 40)
    assert keep[behind].mean() < keep[far & (dist < 45)].mean() * 2


def test_moving_closer_only_adds_galaxies(d):
    pos = _cloud()
    snap = SimpleNamespace(count=len(pos))
    ids = np.arange(len(pos)) + 1
    d.switch_on(1)
    d.target = 20_000
    owner: dict = {}
    d.look_from((50, 50, -50), (50, 50, 50), 30)
    far, p_far = d.thin(owner, snap, None, ids, positions=pos)
    d.look_from((50, 50, -10), (50, 50, 50), 30)
    near, p_near = d.thin(owner, snap, None, ids, positions=pos)
    # The same draw for every galaxy: one with a higher chance stays drawn.
    up = p_near >= p_far
    assert np.all(near[up] | ~far[up])


def test_each_drawn_galaxy_stands_for_one_over_its_chance(d):
    pos = _cloud(50_000)
    snap = SimpleNamespace(count=len(pos))
    d.switch_on(1)
    d.target = 5_000
    d.look_from((50, 50, 0), (50, 50, 50), 30)
    keep, p = d.thin({}, snap, None, np.arange(len(pos)) + 1, positions=pos)
    # Light kept: the drawn galaxies, each brightened by 1/p, total about
    # as many as there are.
    assert abs(float(np.sum(1 / p[keep])) / len(pos) - 1) < 0.1


def test_a_sample_worked_out_ahead_is_the_one_drawn(
    mini_par_path, monkeypatch
):
    """prepare_sample (off the server's thread) leaves the drawn galaxies
    ready, and the redraw draws exactly those."""
    monkeypatch.setenv("VISAGE_NO_RECENT", "1")
    from visage.app import create_app

    server, scene = create_app(
        par_path=str(mini_par_path), min_particles=20, min_stellar_mass=0.0
    )
    try:
        layer = scene.active_model.galaxy_layer
        dl.DILUTION.switch_on(1)
        dl.DILUTION.target = max(layer._snapshot.count // 5, 10)
        c = scene.plotter.camera
        dl.DILUTION.look_from(c.position, c.focal_point, c.view_angle)
        dl.prepare_all(scene)
        ready = layer._prepared[1]
        seen = []
        orig = layer._render_composition
        monkeypatch.setattr(
            layer,
            "_render_composition",
            lambda snap, *a: (seen.append(snap), orig(snap, *a)),
        )
        layer._redraw()
        assert seen and seen[0] is ready and layer._prepared is None
        assert ready.count < layer._snapshot.count
    finally:
        dl.DILUTION.switch_off()
        for m in scene._models.values():
            m.loader.shutdown()


def test_big_boxes_open_with_the_sample_on(d, monkeypatch):
    _draws(monkeypatch, 64)
    monkeypatch.delenv("VISAGE_DILUTE_TARGET", raising=False)
    assert not d.auto_on(dl.AUTO_POINTS, software=False)  # not big
    assert not d.enabled
    assert d.auto_on(dl.AUTO_POINTS + 1, software=False)
    assert d.enabled and d.target == dl.START_TARGET
    d.switch_off()
    assert d.auto_on(40_000_000, software=True)  # drawn on the CPU
    assert d.target == dl.SOFTWARE_TARGET
    # Already on (the user's choice of size kept): left alone.
    d.target = 123
    assert not d.auto_on(40_000_000, software=True) and d.target == 123


def test_software_rendering_is_expected_on_a_headless_cpu_node(monkeypatch):
    from visage import system

    monkeypatch.setattr(system, "IS_LINUX", True)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("VTK_DEFAULT_OPENGL_WINDOW", raising=False)
    assert system.software_rendering_likely()
    monkeypatch.setenv("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    assert not system.software_rendering_likely()  # a GPU node, via EGL
    monkeypatch.setenv("DISPLAY", ":0")
    assert not system.software_rendering_likely()


def test_a_mac_draws_no_more_than_the_cap_holds(d, monkeypatch):
    """On a Mac the drawn points' graphics memory counts towards the cap: a
    box with more points than 30% of the cap draws opens with a sample
    that fits, and a saved image draws the largest sample that fits, not
    everything."""
    _draws(monkeypatch, 640)
    monkeypatch.delenv("VISAGE_DILUTE_TARGET", raising=False)
    most = budget.drawable_points()
    assert most == int(0.3 * budget.cap_bytes()) // 640
    assert not d.auto_on(most, software=False)
    assert d.auto_on(most + 1, software=False)  # under AUTO_POINTS
    assert d.target == dl.most_drawn() == most // 2  # galaxies, haloes each
    calls = []

    class Layer:
        _snapshot = object()

        def _redraw(self):
            calls.append((dl.DILUTION.active, dl.DILUTION.target))

    scene = SimpleNamespace(
        _models={
            "m": SimpleNamespace(galaxy_layer=Layer(), halo_layer=Layer())
        }
    )
    monkeypatch.setattr(dl.DILUTION, "enabled", True)
    monkeypatch.setattr(dl.DILUTION, "points", 40_000_000)
    monkeypatch.setattr(dl.DILUTION, "target", 300_000)
    with dl.full_detail(scene):
        assert dl.DILUTION.active
    assert calls == [(True, most // 2)] * 2 + [(True, 300_000)] * 2


def test_a_box_too_big_is_told_a_cap_it_fits(monkeypatch):
    for per_point in (64, 640):
        _draws(monkeypatch, per_point)
        err = budget.TooBig("box", budget.need_bytes(46_879_749), 46_879_749)
        cap = int(str(err).split("--memory-gb ")[1].split()[0])
        assert (
            budget.need_bytes(46_879_749, cap * budget.GB) <= cap * budget.GB
        )
        assert budget.need_bytes(46_879_749, (cap - 1) * budget.GB) > (
            (cap - 1) * budget.GB
        )
