"""A run that wrote only some snapshots (SAGE26's NumOutputs): the viewer
offers only those."""

from __future__ import annotations

from types import SimpleNamespace

from visage.scene.model import Model


def _model(written):
    m = Model.__new__(Model)  # just the snapshot logic
    m._written = list(written)
    m.snap_table = SimpleNamespace(count=64)
    return m


def test_nearest_written():
    m = _model([16, 18, 20, 23, 27, 32, 37, 63])  # Millennium, NumOutputs 8
    assert (m.snap_min, m.snap_max) == (16, 63)
    assert m.nearest_written(37) == 37
    assert m.nearest_written(52) == 63  # nearer 63 than 37
    assert m.nearest_written(50) == 63  # halfway: the later one
    assert m.nearest_written(40) == 37
    assert m.nearest_written(0) == 16 and m.nearest_written(99) == 63
    assert m.nearest_written(37, +1) == 63  # the next one written
    assert m.nearest_written(37, -1) == 32
    assert m.nearest_written(63, +1) == 63 and m.nearest_written(16, -1) == 16
    assert m.nearest_written(30, +1) == 32 and m.nearest_written(30, -1) == 27


def test_scene_shows_only_written_snapshots(mini_par_path):
    import pyvista as pv

    from visage.io.sage_files import written_snapshots
    from visage.scene.scene import Scene

    sc = Scene(mini_par_path, off_screen=True, min_particles=20)
    try:
        written = written_snapshots(sc.primary.cfg.hdf5_path)
        assert sc.primary.written == written and len(written) < 64
        sc.set_snapshot(0)  # not written: the nearest one that was
        assert sc.current_snap == written[0]
        sc.set_snapshot(written[-1])
        assert sc.current_snap == written[-1]
    finally:
        sc.primary.loader.shutdown()
        sc.plotter.close()
        del pv
