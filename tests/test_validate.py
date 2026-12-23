"""The validation suite: its numbers, a check against GAMA, the report."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from visage.validate import checks, report
from visage.validate.compare import quantify


def test_quantify_numbers():
    x = np.linspace(0, 1, 11)
    got = quantify(x, 2.0 * (1 + x), x, 1 + x, obs_err=0.1 * (1 + x))
    assert got["points"] == 11
    assert got["median_ratio"] == pytest.approx(2.0)
    assert got["median_dex"] == pytest.approx(np.log10(2.0))
    assert got["chi2_dof"] == pytest.approx(100.0)  # 10 sigma each
    # Points outside the model's range are not compared.
    assert quantify(x[:5], (1 + x)[:5], x, 1 + x)["points"] == 5
    assert quantify([], [], x, x)["median_ratio"] is None


def _cone(path, n=20000, area_deg=5.0, seed=1):
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        f["ra"] = rng.uniform(0, area_deg, n)
        f["dec"] = rng.uniform(0, area_deg, n)
        f["redshift_observed"] = rng.uniform(0, 0.5, n)
        f["redshift_cosmological"] = f["redshift_observed"][:]
        f["mag_obs_kids_r"] = rng.uniform(15, 21, n)
    return path


def test_gama_nz_check(tmp_path):
    run = report.cone_run(_cone(tmp_path / "cone.h5"))
    assert run.cone_area_deg2 == pytest.approx(25.0, rel=0.01)
    got = checks.gama_nz(run)
    n = got.numbers
    assert n["points"] > 10 and n["median_ratio"] > 0
    # Every galaxy brighter than the limit, per deg^2.
    with h5py.File(tmp_path / "cone.h5") as f:
        want = np.sum(f["mag_obs_kids_r"][:] < 19.65) / run.cone_area_deg2
    assert n["per_deg2_model"] == pytest.approx(want, rel=1e-6)


def test_a_cone_without_kids_r_is_skipped(tmp_path):
    path = _cone(tmp_path / "cone.h5")
    with h5py.File(path, "a") as f:
        del f["mag_obs_kids_r"]
    run = report.cone_run(path)
    assert checks.gama_nz(run) is None
    assert "KiDS" in run.skipped["gama_nz"]


def test_report_writes_pdf_and_numbers(tmp_path):
    pdf, js = report.write(
        cone=str(_cone(tmp_path / "cone.h5")), out=tmp_path / "r.pdf"
    )
    assert pdf.read_bytes()[:4] == b"%PDF"
    got = json.loads(js.read_text())
    assert "gama_nz" in got["checks"]
    assert got["checks"]["gama_nz"]["numbers"]["points"] > 0


def test_numbers_read_back_from_a_plot():
    """Observations pair with the model line of their colour, or with the
    named line when none matches; log axes compare in log."""
    from visage.plots import style
    from visage.validate.compare import figure_numbers

    fig, ax = style.new_figure(False)
    x = np.geomspace(1e8, 1e11, 10)
    ax.plot(x, 2.0 * x**-0.5, color="C0", label="Stellar disk")
    ax.plot(x, 9.0 * x**-0.5, color="C1", label="Gas disk")
    style.observed(ax, x, x**-0.5, "Data A", yerr=0.1 * x**-0.5, colour="C0")
    style.observed(ax, x, 3.0 * x**-0.5, "Data B")  # grey: no colour match
    ax.set(xscale="log", yscale="log")
    got = figure_numbers(fig)
    assert got["Data A"]["median_ratio"] == pytest.approx(2.0)
    assert got["Data A"]["chi2_dof"] == pytest.approx(100.0)
    assert "Data B" not in got  # two lines, none of its colour
    got = figure_numbers(fig, model_label="Stellar disk")
    assert got["Data B"]["median_ratio"] == pytest.approx(2.0 / 3.0)
    assert got["Data B"]["model"] == "Stellar disk"


def test_box_note_counts_the_massive_end(tmp_path):
    """The note says what the box holds at its massive end, counted from
    the run itself; nothing without its snapshots."""
    import numpy as np

    from visage.plots.catalogue import Sample

    run = report.cone_run(_cone(tmp_path / "cone.h5"))
    run.box_size = 62.5
    assert not checks.box_note(run)  # no snapshots read
    mass = np.array([1e9, 2e11, 5e11, 1e12]) / 1e10 * 0.7  # SAGE26 units
    run.snapshots[0.0] = Sample(lambda name: mass, np.arange(4), 0.7, 0.0, 1e6)
    note = checks.box_note(run)[0]
    assert "62.5 Mpc/h" in note and "3 galaxies above 10^11" in note
    assert "2 above 10^11.5" in note


def test_box_run_in_processes_matches_one(mini_par_path):
    """The snapshots cut side by side give the same samples as in one."""
    import numpy as np

    from visage.validate.report import box_run

    one = box_run(mini_par_path, workers=1).snapshots
    two = box_run(mini_par_path, workers=2).snapshots
    assert one.keys() == two.keys() and one
    for z in one:
        np.testing.assert_array_equal(one[z].rows, two[z].rows)
