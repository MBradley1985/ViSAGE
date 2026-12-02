"""Movie recording: quality presets, the clear-view crop, ffmpeg frames."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from visage.utils import recording as rec


def test_presets_get_better_in_order():
    qs = [rec.QUALITY[k] for k in ("draft", "standard", "high", "max")]
    assert [q["bitrate"] for q in qs] == sorted(q["bitrate"] for q in qs)
    assert [q["jpeg"] for q in qs] == sorted(q["jpeg"] for q in qs)
    assert [q["crf"] for q in qs] == sorted(
        (q["crf"] for q in qs), reverse=True
    )
    assert rec.quality("nonsense") is rec.QUALITY[rec.DEFAULT_QUALITY]
    assert {i["value"] for i in rec.QUALITY_ITEMS} == set(rec.QUALITY)


def test_clear_view_centres_what_the_panel_leaves():
    # A box drawn centred in the clear part of a 1600 px view, as the
    # camera's window shift puts it with the 390 px panel open.
    w, h, cover = 1600, 900, 390
    a = np.zeros((h, w, 3), np.uint8)
    cx = (w - cover) // 2
    a[400:500, cx - 50 : cx + 50] = 255
    out = rec.clear_view(Image.fromarray(a), cover)
    assert out.size == (w - cover, h)
    cols = np.nonzero(np.asarray(out)[450, :, 0])[0]
    assert abs((cols.min() + cols.max()) / 2 - out.size[0] / 2) <= 1


def test_clear_view_leaves_a_closed_panel_alone():
    img = Image.new("RGB", (800, 600))
    assert rec.clear_view(img, 0) is img


def test_half_size():
    assert rec.half_size(Image.new("RGB", (1601, 900))).size == (800, 450)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_frames_from_a_recording(tmp_path):
    """A variable-rate browser video comes out as evenly timed frames of
    even size, numbered from zero for the encoders."""
    video = tmp_path / "window.webm"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i",
            "testsrc=size=321x241:rate=25:duration=2",
            "-c:v", "libvpx-vp9", "-b:v", "1M", str(video),
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    frames = tmp_path / "frames"
    frames.mkdir()
    cmd = rec.frames_command("ffmpeg", video, frames, 10, 1.0, 95)
    subprocess.run(cmd, check=True, capture_output=True)
    files = sorted(frames.glob("frame_*.jpg"))
    assert files[0].name == "frame_00000.jpg"
    assert 19 <= len(files) <= 21
    assert Image.open(files[0]).size == (320, 240)

    half = tmp_path / "half"
    half.mkdir()
    cmd = rec.frames_command("ffmpeg", video, half, 10, 0.5, 85)
    subprocess.run(cmd, check=True, capture_output=True)
    assert Image.open(half / "frame_00000.jpg").size == (160, 120)
