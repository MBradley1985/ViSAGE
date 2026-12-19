"""HPC mode, end to end, against a stand-in Slurm (tests/fake_slurm.py).

1. Inside a Slurm job ViSAGE sees the job: its memory cap is 85% of the
   job's memory and it knows it is on a compute node.
2. The HPC start page: ViSAGE's start page, opened where Slurm is, shows
   the HPC page first (the cluster's partitions and account read from
   Slurm); preparing a run there submits the job, a valid script that
   runs ViSAGE, and the page leads on to the normal start page.  Driven
   in Chromium (Playwright), on port 8799.

Opt-in (starts ViSAGE and a browser):

    VISAGE_E2E=1 pytest tests/test_mode_hpc.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import fake_slurm

REPO = Path(__file__).resolve().parents[1]
PORT = 8799

pytestmark = pytest.mark.skipif(
    not os.environ.get("VISAGE_E2E"),
    reason="opt-in: set VISAGE_E2E=1 (starts ViSAGE and a browser)",
)


def _py(code: str, env: dict) -> str:
    p = subprocess.run(
        [sys.executable, "-c", code],
        env={**env, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def test_inside_a_job_visage_sizes_itself_to_it(tmp_path):
    slurm = fake_slurm.install(tmp_path / "slurm")
    env = fake_slurm.env(
        slurm,
        SLURM_JOB_ID="1001",
        SLURM_MEM_PER_NODE="8192",
        SLURM_CPUS_PER_TASK="4",
    )
    out = _py(
        "from visage.utils import budget; from visage.hpc import cluster;"
        "c = cluster.detect();"
        "print(budget.in_slurm_job(), round(budget.cap_gb(), 2),"
        " c.slurm, c.compute_node, c.accounts)",
        env,
    )
    assert out == "True 6.8 True True ['oz004']", out


def test_outside_a_job_the_cap_is_the_default(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env.pop("VISAGE_HPC", None)
    out = _py(
        "from visage.utils import budget; print(budget.in_slurm_job(),"
        " round(budget.cap_gb(), 2))",
        env,
    )
    assert out == "False 4.0", out


@pytest.fixture()
def hpc_server(tmp_path, mini_par_path):
    slurm = fake_slurm.install(tmp_path / "slurm")
    conf = tmp_path / "config"
    (conf / "visage").mkdir(parents=True)
    (conf / "visage" / "hpc.json").write_text(
        json.dumps(
            dict(
                visage_dir=str(REPO),
                sage26_dir=str(tmp_path / "SAGE26"),
                lightsage_dir=str(tmp_path / "LightSAGE"),
                jobs_dir=str(tmp_path / "jobs"),
                runs=[str(mini_par_path)],
            )
        )
    )
    env = fake_slurm.env(
        slurm,
        XDG_CONFIG_HOME=conf,
        PYTHONPATH=REPO,
        MPLBACKEND="Agg",
    )
    env.pop("VISAGE_HPC_PAGE", None)  # found from Slurm, not forced
    log = open(tmp_path / "server.log", "w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "visage",
            "--port",
            str(PORT),
            "--no-browser",
        ],
        env=env,
        cwd=tmp_path,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    t0 = time.time()
    while "App running at" not in (tmp_path / "server.log").read_text():
        assert proc.poll() is None, (tmp_path / "server.log").read_text()
        assert time.time() - t0 < 120, "ViSAGE didn't start"
        time.sleep(0.5)
    yield tmp_path, slurm
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    log.close()
    left = subprocess.run(
        ["pgrep", "-f", f"visage --port {PORT}"], capture_output=True
    )
    assert left.returncode != 0, "processes left behind"


def test_hpc_start_page_submits_a_job(hpc_server):
    from playwright.sync_api import sync_playwright

    work, slurm = hpc_server

    def button(pg, text):
        return pg.locator("button:visible", has_text=text).first

    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1600, "height": 950})
        pg.goto(f"http://localhost:{PORT}/")
        # The HPC page comes first, with what Slurm said.
        pg.get_by_text("ViSAGE on HPC").wait_for(timeout=60000)
        pg.get_by_text("skylake*").wait_for(timeout=60000)
        pg.get_by_text("oz004").first.wait_for()
        button(pg, "Prepare a run").click()
        button(pg, "test.par").click(timeout=20000)
        button(pg, "OK").click(timeout=20000)  # cores: the default
        button(pg, "submit").click(timeout=20000)
        pg.get_by_text("Submitted: 1001").wait_for(timeout=20000)
        pg.screenshot(path=str(work / "hpc_page.png"))
        # On to the normal start page, and back.
        button(pg, "Normal start page").click()
        button(pg, "HPC tasks").wait_for(timeout=10000)
        browser.close()

    calls = fake_slurm.submissions(slurm)
    # The index and galaxy cache, then the crowding after it.
    assert len(calls) == 2 and all(c[0] == "--parsable" for c in calls)
    assert any(a.startswith("--dependency=afterok:") for a in calls[1])
    first, second = (Path(c[-1]).read_text() for c in calls)
    for c in calls:
        assert subprocess.run(["bash", "-n", c[-1]]).returncode == 0
    assert "python -m visage --index --par" in first
    assert "python -m visage --prepare --par" in second
    text = first + second
    assert "--account" not in text and "--partition" not in text
