"""Point dilution: off changes nothing; on, the sample is fixed (no galaxy
pops in or out as snapshots or filters change), its size is chosen once,
and full detail is drawn for saved images then put back."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from visage.scene import dilution as dl


@pytest.fixture
def d():
    return dl.Dilution()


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


def test_size_is_chosen_once_from_frame_times(d):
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
        _models={"m": SimpleNamespace(galaxy_layer=Layer(), halo_layer=None)}
    )
    monkeypatch.setattr(dl.DILUTION, "enabled", True)
    with dl.full_detail(scene):
        assert not dl.DILUTION.active
    assert dl.DILUTION.active
    assert calls == [False, True]  # drawn in full, then the sample again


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
        for fn in callbacks:
            fn()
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
