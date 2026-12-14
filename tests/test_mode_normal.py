"""Normal mode, end to end: ViSAGE opened on a run, used in a browser.

ViSAGE is started on a small real run (micro-Uchuu, only read; VISAGE_E2E_PAR to choose), and
Chromium (Playwright) opens it on port 8799.  Checked: the run loads and
a frame of it is shown; a typed command changes the snapshot; colouring
galaxies by sSFR changes the picture; a screenshot is saved with its
provenance note; ViSAGE quits leaving no processes behind.

Opt-in (starts ViSAGE and a browser):

    VISAGE_E2E=1 pytest tests/test_mode_normal.py
"""

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
PORT = 8799

pytestmark = pytest.mark.skipif(
    not os.environ.get("VISAGE_E2E"),
    reason="opt-in: set VISAGE_E2E=1 (starts ViSAGE and a browser)",
)


# A small real SAGE26 run (only read): micro-Uchuu beside this checkout,
# or VISAGE_E2E_PAR.  The test suite's synthetic run is too sparse to
# show a picture.
PAR = Path(
    os.environ.get(
        "VISAGE_E2E_PAR", REPO.parent / "SAGE26/input/bench_microuchuu_gz.par"
    )
)


@pytest.fixture()
def server(tmp_path):
    if not PAR.is_file():
        pytest.skip(f"no run to open ({PAR}; set VISAGE_E2E_PAR)")
    mini_par_path = PAR
    env = {**os.environ, "PYTHONPATH": str(REPO), "MPLBACKEND": "Agg"}
    log_path = tmp_path / "server.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "visage",
            "--par",
            str(mini_par_path),
            "--port",
            str(PORT),
            "--no-browser",
        ],
        env=env,
        cwd=tmp_path,  # screenshots go to ./sage_outputs
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    t0 = time.time()
    while "App running at" not in log_path.read_text():
        assert proc.poll() is None, log_path.read_text()[-3000:]
        assert time.time() - t0 < 180, "ViSAGE didn't start"
        time.sleep(0.5)
    yield tmp_path, proc
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    log.close()


def _state(pg, key):
    return pg.evaluate(f"window.trame.state.get({key!r})")


def _set(pg, key, value):
    pg.evaluate(f"window.trame.state.set({key!r}, {value!r})")


def _view(pg) -> np.ndarray:
    """The 3D view as pixels (the largest image on the page: the frame)."""
    from PIL import Image

    box = pg.evaluate(
        """() => {
        let best = null, area = 0;
        for (const el of document.querySelectorAll('img, canvas')) {
          const r = el.getBoundingClientRect();
          if (r.width * r.height > area) { area = r.width * r.height;
            best = {x: r.x, y: r.y, width: r.width, height: r.height}; }
        }
        return best; }"""
    )
    assert box and box["width"] > 300, "no 3D view on the page"
    # Leave out the icon rail on the right, over the view.
    box["width"] = box["width"] * 0.9
    png = pg.screenshot(clip=box)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), np.int16)


def _changed(a, b) -> int:
    """Pixels that changed visibly between two frames."""
    return int((np.abs(a - b).max(axis=2) > 24).sum())


def _save(path, img) -> None:
    from PIL import Image

    Image.fromarray(img.astype(np.uint8)).save(path)
    if os.environ.get("VISAGE_E2E_KEEP"):  # to look at them
        Image.fromarray(img.astype(np.uint8)).save(
            Path(os.environ["VISAGE_E2E_KEEP"]) / path.name
        )


def _until(pg, js, timeout=60000):
    pg.wait_for_function(js, timeout=timeout)


def test_normal_mode(server):
    from playwright.sync_api import sync_playwright

    work, proc = server
    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1600, "height": 950})
        pg.goto(f"http://localhost:{PORT}/")
        _until(
            pg,
            "window.trame && window.trame.state "
            "&& window.trame.state.get('load_card_show') === false",
            180000,
        )
        pg.wait_for_timeout(3000)

        # A frame of the run is shown: lit galaxies on the background.
        first = _view(pg)
        _save(work / "1_first.png", first)
        lit = (first.max(axis=2) > 60).mean()
        assert lit > 0.001, f"the view looks empty ({lit:.4%} lit)"

        # Moving the snapshot slider changes the snapshot.
        snap = int(_state(pg, "snap_num"))
        lo = int(_state(pg, "snap_min"))
        target = max(lo, snap - 3)
        assert target != snap
        _set(pg, "snap_num", target)
        _until(
            pg,
            f"(window.trame.state.get('snap_label') || '') !== {_state(pg, 'snap_label')!r}",
        )
        pg.wait_for_timeout(3000)
        moved = _view(pg)
        _save(work / "2_snapshot.png", moved)
        assert _changed(moved, first) > 200, "the picture didn't change"

        # Colouring galaxies by sSFR changes the picture.
        _set(pg, "galaxy_color_mode", "ssfr")
        pg.wait_for_timeout(3000)
        coloured = _view(pg)
        _save(work / "3_ssfr.png", coloured)
        assert _changed(coloured, moved) > 200, "colour didn't change"

        # A screenshot is saved, with its provenance note.
        pg.get_by_text("Record", exact=True).first.click()
        pg.locator("#btn-take-screenshot").click(timeout=20000)
        _until(
            pg,
            "(window.trame.state.get('last_screenshot') || '').length > 0",
        )
        saved = Path(_state(pg, "last_screenshot"))
        assert not str(saved).startswith("ERROR"), saved
        pg.screenshot(path=str(work / "normal_mode.png"))
        browser.close()

    assert saved.is_file() and saved.stat().st_size > 10_000
    assert work in saved.parents  # in the folder ViSAGE was started from
    assert saved.with_suffix(
        saved.suffix + ".provenance.txt"
    ).is_file() or any(saved.parent.glob(saved.stem + "*.provenance.txt"))

    # Quitting leaves nothing behind.
    os.killpg(proc.pid, signal.SIGINT)
    proc.wait(timeout=30)
    time.sleep(2)
    left = subprocess.run(
        ["pgrep", "-f", f"--port {PORT}"], capture_output=True, text=True
    )
    assert left.returncode != 0, f"left behind: {left.stdout}"
