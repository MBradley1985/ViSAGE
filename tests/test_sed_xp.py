"""The photometry's arrays on numpy or on a GPU (CuPy): the same results.

CUDA can't run here, so a stand-in 'cupy' (numpy underneath, arrays that
look like GPU arrays) drives the GPU code path: every move to the device
and back, and GPU-style indexing."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest


def _on_device(f, dev):
    return lambda *a, **k: dev(f(*a, **k))


def _fake_cupy():
    cp = types.ModuleType("cupy")

    class ndarray(np.ndarray):
        def get(self):
            return np.asarray(self).copy()

    ndarray.__module__ = "cupy"
    dev = lambda a: np.asarray(a).view(ndarray)  # noqa: E731
    cp.ndarray = ndarray
    cp.asarray = lambda a, dtype=None: dev(
        np.asarray(a.get() if isinstance(a, ndarray) else a, dtype=dtype)
    )
    cp.zeros = lambda *a, **k: dev(np.zeros(*a, **k))
    cp.zeros_like = lambda a, **k: dev(np.zeros_like(np.asarray(a), **k))
    for name in (
        "exp",
        "log",
        "outer",
        "maximum",
        "minimum",
        "clip",
        "searchsorted",
    ):
        setattr(cp, name, _on_device(getattr(np, name), dev))
    return cp


@pytest.fixture
def cupy(monkeypatch):
    cp = _fake_cupy()
    monkeypatch.setitem(sys.modules, "cupy", cp)
    return cp


def test_numpy_unless_asked(monkeypatch):
    from visage.sed import xp

    monkeypatch.delenv("VISAGE_GPU", raising=False)
    assert xp.gpu() is None
    a = np.arange(3.0)
    assert xp.module(a) is np and xp.host(a) is a


def test_dust_and_star_light_the_same_on_the_gpu_path(cupy):
    from visage.sed import dust as dm
    from visage.sed import photometry as ph
    from visage.sed import xp

    rng = np.random.default_rng(5)
    wave = np.geomspace(1000, 30000, 400)
    tau, eta = rng.uniform(0, 2, 50), rng.uniform(-1.3, -0.7, 50)
    for f, args in (
        (dm.ism_transmission, (wave, tau, eta)),
        (dm.bc_transmission, (wave, tau)),
    ):
        cpu = f(*args)
        gpu = f(args[0], *(cupy.asarray(a) for a in args[1:]))
        assert xp.module(gpu) is cupy
        np.testing.assert_array_equal(cpu, xp.host(gpu))
    lum, m = rng.lognormal(20, 1, 50), rng.lognormal(7, 1, 50)
    np.testing.assert_array_equal(
        dm.umin_from_luminosity(lum, m),
        xp.host(dm.umin_from_luminosity(cupy.asarray(lum), cupy.asarray(m))),
    )
    spec = dict(
        bins=rng.random((6, 400)),
        bc=rng.random(400),
        after_bc=rng.random(400),
        rest=rng.random(400),
        bc_frac=0.3,
    )
    wts, sfr = rng.random((50, 6)), rng.random(50)
    cpu = ph._stars(wts, sfr, spec, 5, 0.01)
    gpu = ph._stars(
        cupy.asarray(wts),
        cupy.asarray(sfr),
        {k: cupy.asarray(v) for k, v in spec.items()},
        5,
        0.01,
    )
    for a, b in zip(cpu, gpu, strict=True):
        np.testing.assert_array_equal(a, xp.host(b))
