"""Point dilution: an option to draw a fixed random sample of the galaxies
when a box has too many to draw smoothly.

Off by default; with it off nothing here changes what is drawn.

Only galaxies are sampled.  The haloes are always all drawn: their glow is
a smooth haze made of many faint overlapping splats, which a sample turns
blotchy however it is brightened, so the cosmic web always looks as it
does at full detail.

When it is switched on, the sample's size is chosen once, from the frame
times measured just before (aiming at TARGET_MS per frame on this
machine), and from then on the view never changes by itself: the layer
keeps a fixed fraction of its galaxies, and a galaxy is drawn exactly when
the hash of its GalaxyIndex falls below that fraction.  So the same
galaxies stay drawn through snapshot changes, filters and camera moves;
galaxies appear or vanish only as they do in the run.  Each galaxy drawn
keeps its size and colour, brightened (up to where its colours saturate)
toward the light of the galaxies it stands for
(GalaxyLayer._crowd_dimming).

VISAGE_DILUTE_TARGET (a number of galaxies) fixes the sample's size
instead of measuring it.

Screenshots and recordings are rendered at full detail (full_detail()),
without the live view ever showing it.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np

START_TARGET = 2_000_000  # galaxies drawn when there's nothing to go on
MIN_TARGET = 100_000
TARGET_MS = 33.0  # ~30 frames per second


def _unit_hash(ids: np.ndarray) -> np.ndarray:
    """Each id -> a fixed number in [0, 1) (splitmix64)."""
    x = np.asarray(ids, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


class Dilution:
    def __init__(self) -> None:
        self.enabled = False
        self.target = START_TARGET
        # Bumped whenever the sample is chosen afresh (switched on, another
        # model): each layer then fixes its fraction once.
        self.generation = 0
        self._suspended = 0
        self._recent_ms: list[float] = []

    @property
    def active(self) -> bool:
        return self.enabled and self._suspended == 0

    def note_frame(self, render_s: float) -> None:
        """A frame of the live view took `render_s` to render."""
        self._recent_ms.append(render_s * 1000.0)
        del self._recent_ms[:-30]

    def switch_on(self, drawn: int) -> None:
        """Choose the sample size once, from the recent frame times with
        `drawn` galaxies drawn (the haloes' share of the frame time is
        counted against the galaxies, so this errs towards fewer)."""
        ms = float(np.median(self._recent_ms)) if self._recent_ms else 0.0
        fixed = os.environ.get("VISAGE_DILUTE_TARGET", "")
        if fixed.isdigit() and int(fixed) > 0:
            # A set number of galaxies (tests, or a known machine).
            self.target = int(fixed)
        elif ms > 0 and drawn > 0:
            self.target = int(max(MIN_TARGET, drawn * TARGET_MS / ms))
        else:
            self.target = START_TARGET
        self.enabled = True
        self.generation += 1

    def switch_off(self) -> None:
        self.enabled = False

    def renew(self) -> None:
        """Choose each layer's fraction again (another model is shown)."""
        self.generation += 1

    def thin(self, owner: dict, snap, base: np.ndarray | None, ids=None):
        """The full-length mask of what to draw (None: everything) and the
        fraction kept.  `base` is what the other masks show; `owner` is the
        layer's own cache, which fixes its fraction once per generation and
        makes each snapshot's random numbers once."""
        if not self.active:
            return base, 1.0
        n_all = int(snap.count)
        if owner.get("gen") != self.generation:
            owner["gen"] = self.generation
            owner["f"] = min(1.0, self.target / max(n_all, 1))
        f = float(owner["f"])
        if f >= 1.0:
            return base, 1.0
        u = owner.get("u")
        if owner.get("snap") is not snap or u is None or len(u) != n_all:
            if ids is not None and len(ids) == n_all and np.any(ids):
                u = _unit_hash(ids).astype(np.float32)
            else:
                u = np.random.default_rng(12345).random(n_all, np.float32)
            owner["snap"], owner["u"] = snap, u
        keep = u < np.float32(f)
        if base is not None:
            keep &= base
        return keep, f

    @contextmanager
    def suspended(self):
        """Every point drawn within the block."""
        self._suspended += 1
        try:
            yield
        finally:
            self._suspended -= 1


DILUTION = Dilution()

# Playback's pre-rendered frames are shown as they are drawn (the sample);
# with dilution on, each also gets a full-detail copy here, which
# recordings and screenshots use instead.  Keyed by the shown frame.
FULL_FRAMES: dict[str, str] = {}


def full_frame(shown: str) -> str:
    """The full-detail copy of a shown playback frame (itself if none)."""
    return FULL_FRAMES.get(shown, shown)


def redraw_all(scene) -> None:
    """Redraw every box's galaxies (after the sample changes)."""
    for model in list(getattr(scene, "_models", {}).values()):
        layer = getattr(model, "galaxy_layer", None)
        if layer is not None and layer._snapshot is not None:
            layer._redraw()


@contextmanager
def full_detail(scene):
    """Everything drawn within the block (for an image to be saved), then
    the sample put back, before any frame reaches the browser: all of
    this runs on the one server thread."""
    if not DILUTION.active:
        yield
        return
    with DILUTION.suspended():
        redraw_all(scene)
        yield
    redraw_all(scene)
