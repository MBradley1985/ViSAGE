"""Point dilution: an option to draw a fixed random sample of the galaxies
when a box has too many to draw smoothly.

Off by default; with it off nothing here changes what is drawn.

The haloes are sampled too.  Their glow is a smooth haze of many faint
overlapping splats, which a sample brightened would turn blotchy; each
halo kept is enlarged instead, to cover the ones it stands for, which
keeps the haze smooth.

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

Where the camera is known (`look_from`, set as the view comes to rest),
the sample follows it, as point-cloud viewers do (Potree; Gaia Sky): a
galaxy at distance d from the camera is drawn with probability
min(1, (d / d0)^-2), a quarter of that outside the field of view, with d0
chosen so that as many galaxies are drawn as the fixed fraction would
draw.  Galaxies near the camera are all drawn and far ones thinned, each
drawn galaxy brightened by 1 / its probability; the hash keeps each
galaxy's draw fixed, so moving closer only adds galaxies.  The sample is
chosen again only when the view rests, never while it moves, so every
frame stays within the budget.

VISAGE_DILUTE_TARGET (a number of galaxies) fixes the sample's size
instead of measuring it.

Screenshots and recordings are rendered at full detail (full_detail()),
without the live view ever showing it -- or, for a box with more points
than the memory cap lets be drawn at once (on a Mac the drawn points'
graphics memory counts towards it), the largest sample that fits.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np

START_TARGET = 2_000_000  # galaxies drawn when there's nothing to go on
# Drawing on the CPU (software OpenGL, an HPC CPU node): about 1.2 us a
# galaxy at full composition (OzSTAR, miniUchuu), so ~8 frames a second.
SOFTWARE_TARGET = 50_000
# Boxes with more galaxies and haloes than this in their biggest snapshot
# open with the sample on (a click shows everything).
AUTO_POINTS = 4_000_000
OFF_VIEW = 0.25  # outside the field of view, the chance of being drawn
_SAMPLE = 200_000  # galaxies the distance scale d0 is solved on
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
        # Where the sample is seen from: (camera position, view direction,
        # half the view angle in radians), world coordinates; None = the
        # same fraction everywhere.
        self.camera: tuple | None = None
        self.view = 0  # counts the views chosen (caches key on it)
        self.points = 0  # galaxies and haloes in the biggest snapshot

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
        self.target = min(self.target, most_drawn())
        self.enabled = True
        self.generation += 1

    def auto_on(self, points: int, software: bool) -> bool:
        """Switch on for a big model (more than AUTO_POINTS galaxies and
        haloes in its biggest snapshot, or more than the memory cap lets
        be drawn) before anything is drawn: drawing it all would take
        seconds to minutes a frame.  Whether it did."""
        from visage.utils import budget

        self.points = int(points)
        if (
            points <= min(AUTO_POINTS, budget.drawable_points())
            or self.enabled
        ):
            return False
        fixed = os.environ.get("VISAGE_DILUTE_TARGET", "")
        if fixed.isdigit() and int(fixed) > 0:
            self.target = int(fixed)
        else:
            self.target = SOFTWARE_TARGET if software else START_TARGET
        self.target = min(self.target, most_drawn())
        self.enabled = True
        self.generation += 1
        return True

    def switch_off(self) -> None:
        self.enabled = False
        self.camera = None

    def renew(self) -> None:
        """Choose each layer's fraction again (another model is shown)."""
        self.generation += 1

    def look_from(self, position, focal_point, view_angle_deg) -> None:
        """Choose the sample for this view (set as the view rests)."""
        pos = np.asarray(position, dtype=np.float64)
        axis = np.asarray(focal_point, dtype=np.float64) - pos
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 0 else np.array([0.0, 0.0, -1.0])
        self.camera = (pos, axis, np.radians(float(view_angle_deg)) / 2)
        self.view += 1

    def thin(
        self,
        owner: dict,
        snap,
        base: np.ndarray | None,
        ids=None,
        positions=None,
    ):
        """The full-length mask of what to draw (None: everything) and the
        chance each galaxy had of being drawn (one number, or one per
        galaxy when the sample follows the camera: `positions` given).
        `base` is what the other masks show; `owner` is the layer's own
        cache, which fixes its fraction once per generation and makes each
        snapshot's random numbers once."""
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
        if self.camera is not None and positions is not None:
            key = (
                self.view,
                self.generation,
                None if base is None else hash(np.packbits(base).tobytes()),
            )
            if owner.get("p_snap") is not snap or owner.get("p_key") != key:
                owner["p"] = self._by_distance(positions, f * n_all, base)
                owner["p_snap"], owner["p_key"] = snap, key
            p = owner["p"]
            keep = u < p
            if base is not None:
                keep &= base
            return keep, p
        keep = u < np.float32(f)
        if base is not None:
            keep &= base
        return keep, f

    def _by_distance(self, positions, target: float, base) -> np.ndarray:
        """Each galaxy's chance of being drawn, seen from `camera`, so that
        `target` of them are expected to be drawn."""
        pos, axis, half = self.camera
        rel = np.asarray(positions, dtype=np.float32) - pos.astype(np.float32)
        d = np.sqrt(np.einsum("ij,ij->i", rel, rel))
        d = np.maximum(d, 1e-6)
        ahead = np.einsum("ij,j->i", rel, axis.astype(np.float32)) / d
        # The view's cone, with room for its corners (the frame is wider
        # than the view angle, which is vertical).
        seen = np.where(
            ahead >= np.cos(min(2.0 * half, np.pi / 2)), 1.0, OFF_VIEW
        )
        weight = seen.astype(np.float32)
        if base is not None:
            weight = weight * base
        # d0 from a sample: the expected count sum(w min(1, (d/d0)^-2)).
        rng = np.random.default_rng(7)
        pick = rng.integers(0, len(d), min(len(d), _SAMPLE))
        ds, ws = d[pick].astype(np.float64), weight[pick].astype(np.float64)
        scale = len(d) / len(pick)
        lo, hi = 1e-6, float(d.max()) * 1e3
        for _ in range(60):
            d0 = np.sqrt(lo * hi)
            got = scale * float(np.sum(ws * np.minimum(1.0, (ds / d0) ** -2)))
            lo, hi = (d0, hi) if got < target else (lo, d0)
        d0 = np.float32(np.sqrt(lo * hi))
        return (weight * np.minimum(np.float32(1.0), (d / d0) ** -2)).astype(
            np.float32
        )

    @contextmanager
    def suspended(self):
        """Every point drawn within the block."""
        self._suspended += 1
        try:
            yield
        finally:
            self._suspended -= 1


def most_drawn() -> int:
    """The largest sample of each (galaxies, haloes) the memory cap lets be
    drawn (visage.utils.budget.drawable_points)."""
    from visage.utils import budget

    return max(MIN_TARGET, budget.drawable_points() // 2)


DILUTION = Dilution()

# Playback's pre-rendered frames are shown as they are drawn (the sample);
# with dilution on, each also gets a full-detail copy here, which
# recordings and screenshots use instead.  Keyed by the shown frame.
FULL_FRAMES: dict[str, str] = {}


def full_frame(shown: str) -> str:
    """The full-detail copy of a shown playback frame (itself if none)."""
    return FULL_FRAMES.get(shown, shown)


def prepare_all(scene) -> None:
    """Work out every layer's sample for the current view, without drawing
    (numpy only: run off the server's thread before redraw_all)."""
    for model in list(getattr(scene, "_models", {}).values()):
        for name in ("galaxy_layer", "halo_layer"):
            layer = getattr(model, name, None)
            if layer is not None and hasattr(layer, "prepare_sample"):
                layer.prepare_sample()


def redraw_all(scene) -> None:
    """Redraw every box's galaxies and haloes (after the sample changes)."""
    for model in list(getattr(scene, "_models", {}).values()):
        for name in ("galaxy_layer", "halo_layer"):
            layer = getattr(model, name, None)
            if layer is not None and layer._snapshot is not None:
                layer._redraw()


@contextmanager
def full_detail(scene):
    """Everything drawn within the block (for an image to be saved), then
    the sample put back, before any frame reaches the browser: all of
    this runs on the one server thread."""
    from visage.utils import budget

    if not DILUTION.active:
        yield
        return
    if DILUTION.points > budget.drawable_points():
        # Everything would not fit in the memory cap (a big box on a Mac,
        # where the drawn points' graphics memory counts): the largest
        # sample that does.
        target = DILUTION.target
        DILUTION.target = most_drawn()
        DILUTION.generation += 1
        try:
            redraw_all(scene)
            yield
        finally:
            DILUTION.target = target
            DILUTION.generation += 1
        redraw_all(scene)
        return
    with DILUTION.suspended():
        redraw_all(scene)
        yield
    redraw_all(scene)
