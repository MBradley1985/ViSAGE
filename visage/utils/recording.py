"""Movie recording: quality presets and the steps around them.

A movie is captured one of two ways (the Record tab's Capture setting):

* ``window`` — the browser records the ViSAGE tab itself, panels, top bar
  and cards exactly as they look, and uploads the video when it stops; the
  server turns it into frames with ffmpeg and encodes those like any other
  recording.
* ``view`` — the server reads frames from the 3D view, cropped to the part
  the side panel leaves clear so the picture sits where it does on screen.
"""

from __future__ import annotations

from pathlib import Path

CAPTURE_ITEMS = [
    {"title": "Whole window", "value": "window"},
    {"title": "View only", "value": "view"},
]

# Each preset sets: the bitrate the browser records the window at, the
# frame size (1 or 1/2), the JPEG quality of the frames in between, and
# the H.264 constant-quality level (CRF, lower is better) of a MOV.
QUALITY = {
    "draft": {
        "title": "Draft",
        "bitrate": 6_000_000,
        "scale": 0.5,
        "jpeg": 85,
        "crf": 28,
    },
    "standard": {
        "title": "Standard",
        "bitrate": 12_000_000,
        "scale": 1.0,
        "jpeg": 90,
        "crf": 23,
    },
    "high": {
        "title": "High",
        "bitrate": 25_000_000,
        "scale": 1.0,
        "jpeg": 95,
        "crf": 18,
    },
    "max": {
        "title": "Maximum",
        "bitrate": 50_000_000,
        "scale": 1.0,
        "jpeg": 100,
        "crf": 12,
    },
}
DEFAULT_QUALITY = "high"

QUALITY_ITEMS = [{"title": q["title"], "value": k} for k, q in QUALITY.items()]


def quality(name) -> dict:
    """The preset called ``name``, or the default one."""
    return QUALITY.get(str(name), QUALITY[DEFAULT_QUALITY])


def clear_view(img, cover_px: int):
    """``img`` without the ``cover_px`` columns on the right that the side
    panel covers: the camera centres the picture in what is left, so this
    is the view as it sits on screen."""
    w, h = img.size
    cover = int(round(cover_px))
    if cover <= 0 or cover >= w // 2:
        return img
    return img.crop((0, 0, w - cover, h))


def half_size(img):
    """``img`` at half its width and height (Draft)."""
    from PIL import Image

    w, h = img.size
    return img.resize((max(2, w // 2), max(2, h // 2)), Image.LANCZOS)


def frames_command(
    ffmpeg: str, video, frames_dir, fps: int, scale: float, jpeg: int
) -> list[str]:
    """ffmpeg arguments that turn a recorded window ``video`` into
    ``frame_00000.jpg``... at ``fps`` frames a second.

    The browser records at a varying frame rate; the fps filter evens it
    out.  Frames are scaled by ``scale`` and rounded to even sizes, which
    H.264 needs."""
    # ffmpeg's JPEG scale runs 2 (best) to 31; map quality 100..50 onto it.
    q = int(round(2 + (100 - max(50, min(100, jpeg))) * 29 / 50))
    vf = f"fps={int(fps)}"
    if scale != 1.0:
        vf += f",scale=trunc(iw*{scale}/2)*2:trunc(ih*{scale}/2)*2"
    else:
        vf += ",scale=trunc(iw/2)*2:trunc(ih/2)*2"
    return [
        ffmpeg,
        "-y",
        "-i",
        str(video),
        "-vf",
        vf,
        "-q:v",
        str(q),
        "-start_number",
        "0",
        str(Path(frames_dir) / "frame_%05d.jpg"),
    ]
