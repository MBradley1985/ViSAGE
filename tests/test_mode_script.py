"""Script mode, end to end: visage-hpc.sh as a person uses it on a login
node, against a stand-in Slurm (tests/fake_slurm.py).

It installs ViSAGE into a new environment (`visage-hpc.sh install`), then
answers the script's questions to prepare a run and to make a lightcone,
submitting both; then `visage-hpc.sh watch`.  Checked: every job script it
writes is valid shell and runs ViSAGE from that environment, sbatch gets
them in order with each stage after the one before, and watch lists them.

Opt-in (it makes an environment, a minute or two):

    VISAGE_E2E=1 pytest tests/test_mode_script.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import fake_slurm

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not os.environ.get("VISAGE_E2E"),
    reason="opt-in: set VISAGE_E2E=1 (makes a Python environment)",
)


@pytest.fixture(scope="module")
def setup(tmp_path_factory, mini_par_path):
    work = tmp_path_factory.mktemp("script_mode")
    slurm = fake_slurm.install(work / "slurm")
    conf = work / "config"
    venv = work / "venv"
    # An environment that sees this machine's packages, so installing
    # ViSAGE into it needs only ViSAGE itself.
    subprocess.run(
        [sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
        check=True,
    )
    env = fake_slurm.env(
        slurm, XDG_CONFIG_HOME=conf, PYTHON=sys.executable, HOME=work
    )
    p = subprocess.run(
        [str(REPO / "visage-hpc.sh"), "install", str(venv)],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert p.returncode == 0, p.stdout + p.stderr
    assert "Done." in p.stdout
    sage26 = work / "SAGE26"
    (sage26 / "input").mkdir(parents=True)
    # What the first-time questions would have kept.
    (conf / "visage").mkdir(parents=True)
    (conf / "visage" / "hpc.json").write_text(
        json.dumps(
            dict(
                venv=str(venv),
                visage_dir=str(REPO),
                sage26_dir=str(sage26),
                lightsage_dir=str(work / "LightSAGE"),
                jobs_dir=str(work / "jobs"),
                runs=[str(mini_par_path)],
            )
        )
    )
    return work, slurm, env, venv


def _script(env, answers: list[str], *args):
    return subprocess.run(
        [str(REPO / "visage-hpc.sh"), *args],
        env=env,
        input="\n".join(answers) + "\n",
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_install_makes_a_working_environment(setup):
    work, slurm, env, venv = setup
    p = subprocess.run(
        [
            str(venv / "bin" / "python"),
            "-c",
            "import visage; print(visage.__file__)",
        ],
        capture_output=True,
        text=True,
    )
    assert p.returncode == 0, p.stderr
    assert str(REPO) in p.stdout  # editable: git pull updates it


def test_prepare_and_lightcone_are_submitted(setup):
    work, slurm, env, venv = setup
    answers = [
        "5",  # Prepare a run
        "",  # the run: the first (the .par used before)
        "",  # cores: the default
        "s",  # submit
        "2",  # Make a lightcone
        "",  # the run
        "",  # preset: GAMA
        *[""] * 6,  # RA, Dec, z ranges
        "",  # bands
        "",  # cores
        str(work / "cone"),  # where the cone goes
        "",  # files of 3.5 GB by redshift
        "",  # MPI
        "",  # compress
        "",  # leave out the disc columns
        "",  # photometry
        "",  # report
        "s",  # submit
        "q",
    ]
    p = _script(env, answers)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "Submitted: 1001" in p.stdout, p.stdout[-3000:]

    calls = fake_slurm.submissions(slurm)
    assert len(calls) >= 4  # index, prepare, then the cone's stages
    assert calls[0][-1].endswith("1_index.sh")
    assert not any(a.startswith("--dependency") for a in calls[0])
    assert calls[1][-1].endswith("2_prepare.sh")
    assert "--dependency=afterok:1001" in calls[1]
    # The cone's stages: each after the one before.
    for i, call in enumerate(calls[3:], start=3):
        assert f"--dependency=afterok:{1001 + i - 1}" in call, call

    for call in calls:
        script = Path(call[-1])
        text = script.read_text()
        assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
        if "python " in text:  # ViSAGE's own stages run in its environment
            assert f"source {venv}/bin/activate" in text
        assert "--account" not in text and "--partition" not in text


def test_watch_lists_what_was_submitted(setup):
    work, slurm, env, venv = setup
    p = _script(env, [], "watch")
    assert p.returncode == 0, p.stderr
    assert "prepare PENDING" in p.stdout, p.stdout
    assert "logs:" in p.stdout
