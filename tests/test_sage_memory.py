"""Launch Mode's SAGE26 memory estimate: read from the trees' headers,
close to the measured runs, and only ever advice."""

from __future__ import annotations

import pytest

from visage.wizard import sage_memory as sm

# (total haloes, largest forest), ranks -> measured GB in all (2026-12 runs).
MEASURED = [
    ((1_533_122, 14_869), 1, 1.66),
    ((1_533_122, 14_869), 4, 4.79),
    ((2_137_819, 341_968), 4, 8.33),
    ((22_580_924, 350_075), 4, 8.50),
]


@pytest.mark.parametrize("stats,ranks,gb", MEASURED)
def test_estimates_are_near_the_measured_runs(stats, ranks, gb):
    total, busiest = sm.estimate(stats, ranks)
    assert 0.7 * gb < total < 1.5 * gb
    assert busiest <= total


def test_more_ranks_more_memory_and_histories_cost():
    stats = (1_533_122, 14_869)
    one, four = sm.estimate(stats, 1)[0], sm.estimate(stats, 4)[0]
    assert four > one
    assert sm.estimate(stats, 4, histories=False)[0] < four


def test_reads_the_forests_from_the_tree_headers(mini_tree_path):
    stats = sm._forests((str(mini_tree_path),))
    assert stats[0] > 0 and 0 < stats[1] <= stats[0]


def test_wording():
    assert sm.describe_gb(0.04) == "about 0.1 GB"
    assert sm.describe_gb(4.74) == "about 4.5 GB"
    assert sm.describe_gb(8.3) == "about 8.5 GB"


def test_setup_screen_shows_it_and_never_blocks(mini_par_path, monkeypatch):
    from pathlib import Path

    from test_wizard_screens import _Server

    from visage import system
    from visage.wizard.controller import WizardController

    w = WizardController(_Server(), 8799, auto_start=False)
    w._setup_mode = "sage26"
    w._par_path = Path(mini_par_path)
    w._st.wiz_par_text = w._read_text(w._par_path)
    w._mpi = {"ok": True, "max": 4, "openmpi": True, "why": ""}
    w._mpi_np = 4
    w._status = {"sage26": {"ready": True}}
    w._render_setup()
    run_on = next(
        g for g in w._st.wiz_setup["groups"] if g["title"] == "Run on"
    )
    assert all("about" in i["label"] for i in run_on["items"])
    assert not w._st.wiz_setup["note"]  # it fits: nothing to say
    monkeypatch.setattr(system, "total_memory_bytes", lambda: 64 * 1024**2)
    w._render_setup()
    note = w._st.wiz_setup["note"]
    assert "this machine has" in note and "still" in note
    assert w._st.wiz_setup["run_label"] == "Run SAGE26"  # still runnable


def test_default_processes_fast_cores_that_fit(mini_par_path, monkeypatch):
    """Unless chosen, SAGE26 runs on the most processes offered that the
    full-speed cores take and the memory estimate fits; 1 without MPI."""
    from pathlib import Path

    from test_wizard_screens import _Server

    from visage import system
    from visage.wizard.controller import WizardController

    w = WizardController(_Server(), 8799, auto_start=False)
    w._par_path = Path(mini_par_path)
    w._st.wiz_par_text = w._read_text(w._par_path)
    vals = w._cfg_values("sage26")
    monkeypatch.setattr(system, "fast_cores", lambda: 4)
    w._mpi = {"ok": True, "max": 10, "openmpi": True, "why": ""}
    assert w._np_counts() == [1, 2, 4, 8, 10]
    assert w._default_np(vals) == 4
    monkeypatch.setattr(system, "fast_cores", lambda: 6)
    assert w._default_np(vals) == 4  # of the counts offered
    # Too little memory for any: one process.
    monkeypatch.setattr(system, "total_memory_bytes", lambda: 64 * 1024**2)
    assert w._default_np(vals) == 1
    w._mpi = {"ok": False, "max": 1, "why": "mpirun not found"}
    assert w._default_np(vals) == 1


def test_fast_cores_never_more_than_the_cpus():
    from visage import system

    assert 1 <= system.fast_cores() <= system.cpu_count()
