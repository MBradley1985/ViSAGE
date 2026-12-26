"""Rendering a story to a movie: time moves one frame at a time, scenes
last what the story says, endless motions stop at their dwell time, the
story's text is drawn where Story Mode puts it, and a render makes the
same frames from the command line as from the app."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from visage.scene import camera_motion
from visage.story.model import Scene
from visage.story import render as rn


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


def test_the_frame_clock_makes_every_frame_once():
    made = []
    clock = rn.FrameClock(30, lambda: made.append(clock.now()))
    _run(clock.sleep(1.0))
    _run(clock.sleep(0.5))
    assert len(made) == 45 and clock.now() == pytest.approx(1.5)
    _run(clock.sleep(1 / 30))  # one frame's slot is one frame
    assert clock.frames == 46


def test_a_pacer_on_the_frame_clock_draws_one_frame_a_slot():
    clock = rn.FrameClock(30, lambda: None)
    camera_motion.set_clock(clock)
    try:
        pacer = camera_motion.FramePacer(30)

        async def go():
            for _ in range(60):
                await pacer.wait()

        _run(go())
        assert clock.frames == 60 and pacer.elapsed() == pytest.approx(2.0)
    finally:
        camera_motion.set_clock(None)
    assert not camera_motion.rendering()


def test_a_deadline_cuts_an_endless_motion_off():
    stopped = []
    clock = rn.FrameClock(10, lambda: None)
    clock.deadline = 2.0
    clock.on_deadline = lambda: stopped.append(clock.now())

    async def forever():
        while not stopped:
            await clock.sleep(0.3)

    _run(forever())
    assert clock.frames == 20 and stopped == [2.0]


def test_which_motions_never_end():
    def sc(**motion):
        return Scene(id="s", motion=motion or {"kind": "still"})

    assert rn.endless(sc(kind="flythrough"))
    assert rn.endless(sc(kind="snapshot_sweep", loop=True))
    assert not rn.endless(sc(kind="snapshot_sweep"))
    assert not rn.endless(sc(kind="orbit", degrees=360))
    assert not rn.endless(sc())


def test_sizes_are_made_even():
    assert rn.even_size("1921x1081") == (1920, 1080)
    assert rn.even_size(None) == rn.DEFAULT_SIZE
    with pytest.raises(ValueError):
        rn.even_size("big")


def test_the_text_sits_where_story_mode_puts_it():
    sc = Scene(
        id="s",
        title="A scene",
        caption="What it shows.",
        overlays=[
            {"kind": "title", "text": "Top", "anchor": "top-center", "y": 5},
            {
                "kind": "citation",
                "text": "Someone (2016)",
                "anchor": "bottom-left",
            },
            {
                "kind": "equation",
                "latex": r"\dot{M}_* = \alpha",
                "anchor": "center",
            },
            {"kind": "video", "src": "/sage_static/x.mp4"},  # left out
        ],
    )
    a = np.asarray(rn.text_layer(sc, (1280, 720)))[:, :, 3]
    h, w = a.shape
    assert a[: h // 5, w // 3 : 2 * w // 3].max() > 200  # title, top middle
    assert a[-h // 5 :, : w // 4].max() > 100  # citation, bottom left
    assert a[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3].max() > 200  # equation
    assert a[-h // 4 :, -w // 4 :].max() > 200  # the Story card
    bare = np.asarray(rn.text_layer(Scene(id="b"), (1280, 720)))[:, :, 3]
    assert bare.max() == 0


def _story(tmp_path):
    story = {
        "title": "Render test",
        "scenes": [
            {"id": "a", "title": "First", "snap_num": "last",
             "camera": "box", "dwell_secs": 1.0},
            {"id": "b", "snap_num": "last", "camera": "box", "dwell_secs": 0.5,
             "transition": {"duration_secs": 1.0},
             "motion": {"kind": "flythrough"}},
        ],
    }  # fmt: skip
    path = tmp_path / "render_test.json"
    path.write_text(json.dumps(story))
    return path


def _frames(path) -> int:
    from visage.system import find_ffmpeg

    probe = find_ffmpeg().replace("ffmpeg", "ffprobe")
    out = subprocess.run(
        [probe, "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames,width,height", "-of", "csv=p=0",
         str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    w, h, n = (int(v) for v in out.strip().split(","))
    assert (w, h) == (320, 180)
    return n


def _repo_env() -> dict:
    """This checkout's ViSAGE in a subprocess started elsewhere (cwd), not
    an installed copy."""
    import os

    repo = str(Path(__file__).resolve().parents[1])
    path = os.pathsep.join(
        x for x in (repo, os.environ.get("PYTHONPATH")) if x
    )
    return {**os.environ, "PYTHONPATH": path}


def test_a_story_renders_from_the_command_line(mini_par_path, tmp_path):
    import shutil
    import sys

    from visage.system import find_ffmpeg

    if find_ffmpeg() is None or not shutil.which(
        find_ffmpeg().replace("ffmpeg", "ffprobe")
    ):
        pytest.skip("no ffmpeg/ffprobe")
    out = tmp_path / "movie.mp4"
    done = subprocess.run(
        [sys.executable, "-m", "visage", "--par", str(mini_par_path),
         "--render", str(_story(tmp_path)), "--render-out", str(out),
         "--render-size", "320x180", "--render-fps", "10"],
        capture_output=True, text=True, timeout=300, cwd=tmp_path, env=_repo_env(),
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    # 1 s, then a 1 s flight and the fly-through cut at its 0.5 s dwell.
    assert _frames(out) == 25
    assert not list(tmp_path.glob("*.ffmpeg.log"))


def test_stills_of_a_story_from_the_command_line(mini_par_path, tmp_path):
    import sys

    from PIL import Image

    out = tmp_path / "stills"
    done = subprocess.run(
        [sys.executable, "-m", "visage", "--par", str(mini_par_path),
         "--render", str(_story(tmp_path)), "--render-stills",
         "--render-out", str(out), "--render-size", "320x180"],
        capture_output=True, text=True, timeout=300, cwd=tmp_path, env=_repo_env(),
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-2000:]
    files = sorted(out.glob("*.png"))
    assert [f.name for f in files] == [
        "render_test_01_a.png",
        "render_test_02_b.png",
    ]
    assert Image.open(files[0]).size == (320, 180)
