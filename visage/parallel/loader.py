from __future__ import annotations

import os
import sys
import time
import weakref
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import fields as dataclass_fields
from threading import BoundedSemaphore, Condition, Lock
from collections.abc import Callable
from typing import Optional

import h5py
import numpy as np

from visage import system
from visage.utils import budget
from visage.config import SimConfig
from visage.io.galaxy_reader import (
    GalaxySnapshot,
    LazyExtra,
    load_galaxy_snapshot,
)
from visage.utils.sizing import galaxy_world_radii_rvir, glow_crowding
from visage.io.halo_reader import HaloSnapshot, load_halo_snapshot
from visage.io.snapshot_table import SnapshotTable

# Background loads (preload / prefetch) hold off until this monotonic time.
# The view pushes it forward with every frame it sends while the camera
# moves, so snapshot reading does not compete with rendering for the CPU;
# it lapses by itself once the view is still.  Code that is waiting for the
# loads (playback waiting on the preload) overrides it via background_needed.
_quiet_until = [0.0]
_needed = [0]


def hold_background(seconds: float) -> None:
    """Keep background snapshot loads from starting for ``seconds``."""
    _quiet_until[0] = max(_quiet_until[0], time.monotonic() + seconds)


@contextmanager
def background_needed():
    """Let background loads run while something waits for them."""
    _needed[0] += 1
    try:
        yield
    finally:
        _needed[0] -= 1


def _wait_until_quiet() -> None:
    while not _needed[0] and (left := _quiet_until[0] - time.monotonic()) > 0:
        time.sleep(min(left, 0.1))


def _array_bytes(value) -> int:
    """Bytes held by an ndarray, by a dict of them, or by a lean
    snapshot's extra fields (only those read so far)."""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(_array_bytes(v) for v in value.values())
    if isinstance(value, LazyExtra):
        return value.nbytes
    return 0


def snapshot_bytes(entry: tuple) -> int:
    """Resident size of one cached (haloes, galaxies) pair: what each
    holds now (a lean snapshot's unread columns cost nothing, and reading
    them is counted as it happens, via _SnapshotCache.grow)."""
    total = 0
    for snap in entry:
        held = vars(snap)
        for fld in dataclass_fields(snap):
            total += _array_bytes(held.get(fld.name))
    return total


def default_cache_bytes() -> int:
    """How much memory snapshot caching may use: the memory budget's share
    for snapshots (visage.utils.budget), for every cache together.
    `VISAGE_CACHE_GB` may set it lower, never above the budget."""
    limit = budget.cache_bytes()
    env = os.environ.get("VISAGE_CACHE_GB")
    if env:
        try:
            return min(
                max(int(float(env) * 1024**3), budget.MIN_CACHE_BYTES), limit
            )
        except ValueError:
            pass
    return limit


# Every live snapshot cache: together they stay within the budget's share.
_CACHES: weakref.WeakSet[_SnapshotCache] = weakref.WeakSet()
_LOADERS: weakref.WeakSet = weakref.WeakSet()


def held_bytes() -> int:
    """What every snapshot cache holds now."""
    return sum(c.nbytes for c in list(_CACHES))


def trim_caches() -> None:
    """Drop snapshots until every cache is within the budget again (each
    keeps the one it served last).  While HD is open the loaders' reader
    processes stop too, so HD gets their memory (they start again at the
    next background load after it closes)."""
    if budget.hd_open():
        for loader in list(_LOADERS):
            loader._stop_pool()
    for cache in list(_CACHES):
        cache.trim()


class _SnapshotCache:
    """LRU snapshot cache bounded by memory, not by entry count.

    A count-based cache sized to the whole run keeps every snapshot of
    every loaded box resident; at ~200 bytes per galaxy plus haloes that
    reaches tens of gigabytes on a big box.  This evicts the
    least-recently-used snapshot once the byte budget is exceeded, and
    always keeps at least the snapshot just asked for.
    """

    def __init__(
        self,
        budget_bytes: int,
        load_fn: Callable[[int], tuple],
        on_evict: Callable[[int], None] | None = None,
        extra_bytes: Callable[[int], int] | None = None,
    ) -> None:
        self._budget = max(int(budget_bytes), 1)
        self._load = load_fn
        self._on_evict = on_evict
        # What else a held snapshot keeps alive, if anything.
        self._extra = extra_bytes
        self._items: OrderedDict[int, tuple] = OrderedDict()
        self._sizes: dict[int, int] = {}
        self._bytes = 0
        self._lock = Lock()
        self._key_locks: dict[int, Lock] = {}
        self.evictions = 0
        _CACHES.add(self)

    @property
    def nbytes(self) -> int:
        return self._bytes

    def __call__(self, snap_num: int) -> tuple:
        return self.get(snap_num)

    def peek(self, snap_num: int) -> tuple | None:
        with self._lock:
            return self._items.get(snap_num)

    def get(self, snap_num: int, load: Callable | None = None) -> tuple:
        with self._lock:
            hit = self._items.get(snap_num)
            if hit is not None:
                self._items.move_to_end(snap_num)
                return hit
            key_lock = self._key_locks.setdefault(snap_num, Lock())

        # One loader per snapshot: prefetch threads asking for the same
        # snapshot wait for it rather than reading the files twice.
        with key_lock:
            with self._lock:
                hit = self._items.get(snap_num)
                if hit is not None:
                    self._items.move_to_end(snap_num)
                    return hit
            value = (load or self._load)(snap_num)
            size = snapshot_bytes(value)
            if self._extra is not None:
                size += int(self._extra(snap_num))
            with self._lock:
                self._items[snap_num] = value
                self._items.move_to_end(snap_num)
                self._sizes[snap_num] = size
                self._bytes += size
                evicted = self._evict_locked(keep=snap_num)
            for snap in evicted:
                if self._on_evict is not None:
                    self._on_evict(snap)
            return value

    def grow(self, snap_num: int, nbytes: int) -> None:
        """A held snapshot read `nbytes` more (a column on first use):
        count it, and make room by dropping the oldest other snapshots."""
        with self._lock:
            if snap_num not in self._items:
                return
            self._sizes[snap_num] += nbytes
            self._bytes += nbytes
            evicted = self._evict_locked(keep=snap_num) if nbytes > 0 else []
        for snap in evicted:
            if self._on_evict is not None:
                self._on_evict(snap)

    def trim(self) -> None:
        """Drop the oldest snapshots while over budget (keeping the one
        used last)."""
        with self._lock:
            if not self._items:
                return
            keep = next(reversed(self._items))
            evicted = self._evict_locked(keep=keep)
        for snap in evicted:
            if self._on_evict is not None:
                self._on_evict(snap)

    def limit(self) -> int:
        """What this cache may hold now: its own budget, or less when the
        memory left for snapshots has shrunk since (readers measured to
        need more than first guessed)."""
        return min(self._budget, budget.cache_bytes())

    def _over(self) -> bool:
        return (
            self._bytes > self._budget
            or held_bytes() > budget.cache_bytes()
            # The safety valve: everything in use (as a Slurm job's limit
            # counts it) past the cap.
            or budget.used_bytes() > budget.cap_bytes()
        )

    def _evict_locked(self, keep: int) -> list[int]:
        evicted: list[int] = []
        while self._over() and len(self._items) > 1:
            victim = next(iter(self._items))
            if victim == keep:
                # Never drop what was just asked for — take the next oldest.
                keys = list(self._items.keys())
                if len(keys) < 2:
                    break
                victim = keys[1]
            self._items.pop(victim, None)
            self._bytes -= self._sizes.pop(victim, 0)
            self.evictions += 1
            evicted.append(victim)
        return evicted

    def cache_clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._sizes.clear()
            self._bytes = 0


# ── Background reads in processes ─────────────────────────────────────
#
# h5py holds one lock for every HDF5 call in a process, so background
# threads read one at a time however many cores there are.  Background
# loads (preload, prefetch) therefore run in a few worker processes, each
# returning a finished snapshot (with its crowding and the columns the
# view is using); the snapshot on screen is still read in-process.

# Snapshots this big load one at a time in this process, every core on the
# load (rank files read in parallel, crowding in worker processes), not side
# by side in reader processes: a reader on its own reads its 64 rank files
# in turn (142 s, miniUchuu on OzSTAR) and keeps the memory it peaked at
# (6-8 GB); one load at a time with every core took ~35 s and held only the
# cache and that one load.  Smaller snapshots load side by side in readers.
BIG_SNAPSHOT_BYTES = 256 * 1024**2
# A worker's own cost (the interpreter and its imports): a first guess,
# replaced by what the readers are measured to need.
READER_BASE_BYTES = 128 * 1024**2

_reader_loaders: dict = {}


def _read_in_worker(spec: tuple, snap_num: int, columns: tuple) -> tuple:
    """Worker process: one snapshot, as SnapshotLoader._load reads it;
    returns it, this process's peak memory and each stage's time."""
    from visage.io import galaxy_reader as gr, halo_reader as hr

    gr.VERBOSE = hr.VERBOSE = False
    key = repr(spec)
    loader = _reader_loaders.get(key)
    if loader is None:
        cfg, table, kw = spec
        _reader_loaders.clear()
        loader = _reader_loaders[key] = SnapshotLoader(
            cfg, table, n_jobs=1, processes=0, **kw
        )
    t0 = time.perf_counter()
    halos = loader.load_halos(snap_num)
    t1 = time.perf_counter()
    galaxies = loader.load_galaxies(snap_num)
    t2 = time.perf_counter()
    loader.derive(snap_num, halos, galaxies)
    t3 = time.perf_counter()
    loader._hot_columns = columns
    loader._warm(galaxies)
    t4 = time.perf_counter()
    times = dict(halos=t1 - t0, galaxies=t2 - t1, derive=t3 - t2, warm=t4 - t3)
    return halos, galaxies, _peak_rss(), times


def _peak_rss() -> int:
    """The most memory this reader has held, with what the workers it
    started hold now (still running, they aren't in its own peak) or held
    at their peak (those that have ended)."""
    import resource

    total = 0
    for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN):
        r = resource.getrusage(who).ru_maxrss
        total += r if sys.platform == "darwin" else r * 1024
    try:
        import psutil

        for child in psutil.Process().children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
    except ImportError:
        pass
    return total


def reader_need(snapshot_bytes_: int) -> int:
    """A first guess at what reading one snapshot of this size takes in a
    reader process (it peaks at LOAD_PEAK_FACTOR times the snapshot, and
    one more copy is handed over); replaced by what readers are measured
    to need once one has run."""
    return READER_BASE_BYTES + int(
        (budget.LOAD_PEAK_FACTOR + 1.0) * max(0, int(snapshot_bytes_))
    )


def reader_count(snapshot_bytes_: int) -> int:
    """Reader processes for snapshots of about this size: one per core
    (less one for the view on a desktop), as many as the memory left once
    drawing and loading the snapshot on screen are set aside could run at
    once.  How many actually run at once is decided as they start, from
    the memory in use then (SnapshotLoader._admit)."""
    room = (
        budget.cap_bytes()
        - budget.OVERHEAD_BYTES
        - budget.draw_reserve()
        - budget.load_reserve()
    ) // max(reader_need(snapshot_bytes_), 1)
    cores = system.cpu_count()
    most = cores if budget.hpc_mode() else cores - 1
    return max(0, min(most, int(room)))


def _note(halos, galaxies) -> None:
    """Tell the budget how big a loaded snapshot is."""
    budget.note_snapshot(
        snapshot_bytes((halos, galaxies)),
        int(halos.count) + int(galaxies.count),
    )


def biggest_snapshot_points(loader) -> int:
    """Galaxies plus haloes the view would draw in the run's biggest
    snapshot, counted without loading it: the last snapshot and two earlier
    ones (a big box peaks at intermediate redshift), from the columns the
    cut reads and the halo index."""
    from visage.io import halo_index
    from visage.io.sage_files import open_snapshot
    from visage.utils.resolution import resolved_stellar_mass

    from visage.io.sage_files import written_snapshots

    cfg, table = loader._cfg, loader._snap_table
    # Of the snapshots the run wrote (a run can write only some).
    pool = written_snapshots(cfg.hdf5_path) or list(range(table.count))
    k = len(pool)
    best = 0
    for snap in sorted(
        {pool[k - 1], pool[(3 * k) // 4 if k > 1 else 0], pool[k // 2]},
        reverse=True,
    ):
        gals = 0
        with open_snapshot(cfg.hdf5_path, snap) as grp:
            if grp is not None and "Mvir" in grp:
                mvir = np.asarray(grp["Mvir"])
                if "StellarMass" in grp:
                    mass = np.asarray(grp["StellarMass"]).astype(
                        np.float32
                    ) * (1.0e10 / cfg.hubble_h)
                    cut = loader._min_stellar_mass
                    if loader._min_particles and cfg.part_mass:
                        central = np.asarray(grp["Type"]) == 0
                        got = resolved_stellar_mass(
                            mass,
                            mvir / cfg.part_mass,
                            central,
                            loader._min_particles,
                        )
                        cut = got if got is not None else 0.0
                    gals = int(np.count_nonzero((mass > cut) & (mvir > 0)))
                else:
                    gals = len(mvir)
                del mvir
        halos = 0
        path = halo_index.index_path(cfg.output_dir)
        try:
            if path.exists():
                with h5py.File(path, "r") as f:
                    off = f["offsets"]
                    if snap + 1 < len(off):
                        a, b = int(off[snap]), int(off[snap + 1])
                        raw = f["mass"][a:b]
                        from visage.io import halo_reader

                        halos = int(
                            np.count_nonzero(
                                halo_reader.halo_keep(
                                    raw,
                                    raw * 1.0e10 / cfg.hubble_h,
                                    loader._min_halo_mass,
                                    (
                                        loader._min_particles * cfg.part_mass
                                        if loader._min_particles
                                        and cfg.part_mass
                                        else None
                                    ),
                                )
                            )
                        )
        except (OSError, KeyError):
            halos = 0
        best = max(best, gals + halos)
    return best


def _end_pool(pool, owner: int) -> None:
    """Stop a loader's reader processes and release their memory."""
    from visage import procs

    procs.stop_pool(pool)
    budget.set_reader_reserve(owner, 0)


class SnapshotLoader:
    """Prefetch and cache haloes + galaxies around the current snapshot.

    Uses a thread pool so the main render thread never blocks on disk I/O.
    Keeps an LRU in-memory cache of recently loaded snapshots.

    Parameters
    ----------
    config:          parsed SimConfig
    snap_table:      SnapshotTable for the simulation
    n_jobs:          worker threads for parallel halo file reads (default:
                     the CPUs this process may use, minus one)
    prefetch_radius: number of snapshots ahead/behind to prefetch
    cache_size:      max snapshots kept in memory
    min_halo_mass:   Msun halo mass floor
    min_stellar_mass: Msun stellar mass floor
    cache_bytes:     memory budget for cached snapshots (None = the
                     memory budget's share for snapshots; never above it)
    max_halos:       optional downsample ceiling (None = every halo)
    max_galaxies:    optional downsample ceiling (None = every galaxy)
    """

    def __init__(
        self,
        config: SimConfig,
        snap_table: SnapshotTable,
        n_jobs: int | None = None,
        prefetch_radius: int = 2,
        cache_size: int = 8,
        min_halo_mass: float = 1.0e10,
        min_stellar_mass: float = 1.0e8,
        max_halos: int | None = None,
        max_galaxies: int | None = None,
        cache_bytes: int | None = None,
        min_particles: int | None = None,
        processes: int | None = None,
    ) -> None:
        self._cfg = config
        # Background reader processes: None = as many as suit the cores and
        # the memory cap (chosen at the first background load), 0 = none
        # (background loads on threads, as in a worker itself).
        self._processes = processes
        self._pool = None
        self._pool_lock = Lock()
        self._spec = (
            config,
            snap_table,
            dict(
                min_halo_mass=min_halo_mass,
                min_stellar_mass=min_stellar_mass,
                max_halos=max_halos,
                max_galaxies=max_galaxies,
                min_particles=min_particles,
                cache_bytes=budget.MIN_CACHE_BYTES,
            ),
        )
        self._snap_table = snap_table
        self._n_jobs = (
            n_jobs if n_jobs is not None else system.default_workers()
        )
        self._prefetch_radius = prefetch_radius
        self._min_halo_mass = min_halo_mass
        self._min_stellar_mass = min_stellar_mass
        self._max_halos = max_halos
        self._max_galaxies = max_galaxies
        # Resolution (visage.utils.resolution): haloes of at least this
        # many particles, galaxies from the stellar mass that resolves
        # them in each snapshot; None keeps the fixed mass cuts.
        self._min_particles = min_particles
        if min_particles:
            self._min_halo_mass = (
                min_particles * config.part_mass * 1.0e10 / config.hubble_h
            )

        self._executor = ThreadPoolExecutor(
            max_workers=max(2, prefetch_radius * 2, system.cpu_count())
        )
        # Background loads at once: on threads as before; with reader
        # processes, one per reader (set when the pool starts).
        self._thread_slots = BoundedSemaphore(max(2, prefetch_radius * 2))
        self._bg_slots = None
        self._pool_sized = False
        # Background loads in flight, and what each reader needs (memory).
        self._one_slot = Lock()  # big snapshots: one background load
        self._admit_cv = Condition()
        self._in_flight = 0
        self._reader_need = 0
        self.stage_times: dict = {}  # stage -> seconds, per reader load
        self._stopper = None
        _LOADERS.add(self)
        self._futures: dict[int, Future] = {}
        self._lock = Lock()

        # Repeated requests for a snapshot skip disk entirely.  The cache
        # is bounded by memory rather than by a snapshot count, so a big
        # box fills it and then rolls, instead of holding every snapshot
        # of the run resident until the machine runs out of RAM.
        self._cache_bytes = (
            min(int(cache_bytes), budget.cache_bytes())
            if cache_bytes is not None
            else default_cache_bytes()
        )
        self._cached_load = _SnapshotCache(
            self._cache_bytes,
            self._load,
            on_evict=self._on_evict,
        )
        # The snapshot last handed to the view, and the extra columns it
        # read there (prefetched into neighbouring snapshots).
        self._last_served: tuple[int, GalaxySnapshot] | None = None
        self._hot_columns: tuple[str, ...] = ()

    def _load(self, snap_num: int) -> tuple[HaloSnapshot, GalaxySnapshot]:
        halos = self.load_halos(snap_num)
        galaxies = self.load_galaxies(snap_num)
        self.derive(snap_num, halos, galaxies)
        _note(halos, galaxies)
        return halos, galaxies

    def load_halos(self, snap_num: int) -> HaloSnapshot:
        """Read one snapshot's haloes from the trees (no caching here)."""
        return load_halo_snapshot(
            tree_dir=self._cfg.tree_dir,
            tree_name=self._cfg.tree_name,
            tree_type=getattr(self._cfg, "tree_type", ""),
            snap_num=snap_num,
            first_file=self._cfg.first_file,
            last_file=self._cfg.last_file,
            mass_cut=self._min_halo_mass,
            max_halos=self._max_halos,
            hubble_h=self._cfg.hubble_h,
            n_jobs=self._n_jobs,
            box_size=self._cfg.box_size,
            index_dir=self._cfg.output_dir,
            min_particles=self._min_particles,
            particle_mass=self._cfg.part_mass,
        )

    def load_galaxies(self, snap_num: int) -> GalaxySnapshot:
        """Read one snapshot's galaxies from the SAGE output (no caching).
        Columns it reads later are counted against the cache's budget."""
        galaxies = load_galaxy_snapshot(
            hdf5_path=self._cfg.hdf5_path,
            snap_num=snap_num,
            min_stellar_mass=self._min_stellar_mass,
            max_galaxies=self._max_galaxies,
            hubble_h=self._cfg.hubble_h,
            scale_factors=self._snap_table.scale_factors,
            omega_m=self._cfg.omega,
            omega_l=self._cfg.omega_lambda,
            min_particles=self._min_particles,
            particle_mass=self._cfg.part_mass,
        )
        galaxies.set_on_load(
            lambda nbytes, s=snap_num: self._cached_load.grow(s, nbytes)
        )
        return galaxies

    def derive(
        self, snap_num: int, halos: HaloSnapshot, galaxies: GalaxySnapshot
    ) -> None:
        """What the view needs beyond the files: the galaxies' glow
        crowding.  (A halo KD-tree is built only when something asks for
        the nearest halo: NearestHaloIndex.)  Worked out once by visage
        --prepare when the run has been prepared for these cuts."""
        from visage.io import galaxy_cache

        stored = galaxy_cache.read_crowding(
            self._cfg.hdf5_path,
            snap_num,
            self.cut_key(),
            galaxies.sage_indices,
        )
        if stored is not None:
            galaxies.crowding = stored
            return
        galaxies.crowding = glow_crowding(
            galaxies.positions,
            galaxy_world_radii_rvir(galaxies.rvir, galaxies.mvir),
        )

    def cut_key(self) -> str:
        """What decides which galaxies a snapshot keeps (and so its
        crowding)."""
        from visage.io import galaxy_cache

        return galaxy_cache.cut_key(
            min_stellar_mass=self._min_stellar_mass,
            max_galaxies=self._max_galaxies,
            min_particles=self._min_particles,
            particle_mass=self._cfg.part_mass,
        )

    def _on_evict(self, snap_num: int) -> None:
        """Hook for anything tied to an evicted snapshot (nothing now)."""

    def is_loaded(self, snap_num: int) -> bool:
        """Whether snap_num is held in memory now."""
        return self._cached_load.peek(snap_num) is not None

    @property
    def cache_nbytes(self) -> int:
        """Bytes currently held by cached snapshots."""
        return self._cached_load.nbytes

    def get(self, snap_num: int) -> tuple[HaloSnapshot, GalaxySnapshot]:
        """Return (HaloSnapshot, GalaxySnapshot) for snap_num.

        Blocks only on a cold-cache miss; otherwise returns from memory.
        Triggers background prefetch of neighbouring snapshots as a side-effect.
        """
        # The columns the view read from the snapshot it was showing are the
        # ones it will want next: neighbours get them in the background.
        last = self._last_served
        if last is not None and last[0] != snap_num:
            self._hot_columns = tuple(last[1].loaded_columns())
        result = self._cached_load(snap_num)
        self._last_served = (snap_num, result[1])
        # Background reads wait until the view has drawn this snapshot, so
        # they don't compete with it.
        hold_background(0.75)
        self._prefetch_neighbours(snap_num)
        return result

    def _warm(self, galaxies: GalaxySnapshot) -> None:
        """Read the view's usual columns into a prefetched snapshot."""
        for name in self._hot_columns:
            try:
                if name.startswith("extra["):
                    galaxies.extra[name[6:-1]]
                else:
                    getattr(galaxies, name)
            except (AttributeError, KeyError, OSError):
                pass

    def preload_all(self) -> list[Future]:
        """Kick off background loads of every snapshot. Returns the futures
        so a caller can track progress. Already-loaded / in-flight snapshots
        are not resubmitted."""
        # Silence per-snapshot load chatter so it doesn't bury the startup
        # browser URL in the terminal.
        from visage.io import halo_reader, galaxy_reader

        halo_reader.VERBOSE = False
        galaxy_reader.VERBOSE = False
        from visage.io.sage_files import written_snapshots

        n = self._snap_table.count
        try:  # only the snapshots the run wrote
            snaps = [
                s for s in written_snapshots(self._cfg.hdf5_path) if s < n
            ] or list(range(n))
        except Exception:
            snaps = list(range(n))
        snaps = self._what_fits(snaps)
        futures: list[Future] = []
        with self._lock:
            for snap in snaps:
                if snap not in self._futures:
                    self._futures[snap] = self._submit(snap, preload=True)
                futures.append(self._futures[snap])
        return futures

    def _what_fits(self, snaps: list[int]) -> list[int]:
        """The snapshots to preload: all of them when the cache can hold
        them, else as many as it can, nearest the one on screen first
        (later ones first on a tie).  Loading more would only evict what
        was just loaded: work for nothing.  Moving through time then
        loads around where you are (_prefetch_neighbours)."""
        cache = self._cached_load
        biggest = max(cache._sizes.values(), default=0)
        if biggest <= 0:
            return snaps  # nothing read yet to size them by
        fit = max(1, int(cache.limit() // biggest))
        if fit >= len(snaps):
            return snaps
        last = self._last_served
        centre = last[0] if last is not None else max(snaps)
        return sorted(snaps, key=lambda s: (abs(s - centre), -s))[:fit]

    def _submit(self, snap_num: int, preload: bool = False) -> Future:
        """Background load whose Future is released once it completes.

        A Future keeps its result alive, so holding finished ones would pin
        every snapshot in memory and make the cache budget meaningless.
        """
        future = self._executor.submit(
            self._background_load, snap_num, preload
        )
        future.add_done_callback(
            lambda _f, s=snap_num: self._futures.pop(s, None)
        )
        return future

    def _big(self) -> bool:
        return max(self._cached_load._sizes.values(), default=0) >= (
            BIG_SNAPSHOT_BYTES
        )

    def _still_fits(self, snap_num: int) -> bool:
        """Whether a preload of snap_num can still be kept without evicting
        another (the cache's room shrinks once readers are measured)."""
        cache = self._cached_load
        if cache.peek(snap_num) is not None:
            return True
        biggest = max(cache._sizes.values(), default=0)
        return cache.limit() - cache.nbytes >= biggest

    def _background_load(self, snap_num: int, preload: bool = False):
        _wait_until_quiet()
        if preload and not self._still_fits(snap_num):
            return None  # loading it would only evict another: skipped
        pool = self._reader_pool()
        if pool is None:
            # Big snapshots: one at a time, with every core on it.
            slots = self._one_slot if self._big() else self._thread_slots
            with slots:
                if preload and not self._still_fits(snap_num):
                    return None  # the room went while it waited
                result = self._cached_load(snap_num)
                if self._hot_columns:
                    _wait_until_quiet()
                    self._warm(result[1])
            return result
        with self._bg_slots, self._admit():
            if preload and not self._still_fits(snap_num):
                return None  # the room went while it waited
            return self._cached_load.get(
                snap_num, load=lambda s: self._load_in_reader(pool, s)
            )

    @contextmanager
    def _admit(self):
        """Start a background load when it can run without crowding out
        anything: the first always (the load reserve is kept for it), more
        while there is free memory for another reader's need and the cache
        has room to keep what they all bring back.  So while the cache
        fills, many load side by side; once it's full, one at a time (and
        nothing just loaded is evicted to make room for loading)."""
        with self._admit_cv:
            while self._in_flight and not self._room_for_another():
                self._admit_cv.wait(0.25)
            self._in_flight += 1
        try:
            yield
        finally:
            with self._admit_cv:
                self._in_flight -= 1
                self._admit_cv.notify_all()

    def _room_for_another(self) -> bool:
        cache = self._cached_load
        snap = max(cache._sizes.values(), default=0)
        if cache.limit() - cache.nbytes < (self._in_flight + 1) * snap:
            return False  # what they bring back wouldn't fit
        used = budget.used_bytes()
        if not used:  # can't be measured: as many as the pool has
            return True
        free = budget.cap_bytes() - used - budget.draw_reserve()
        return free >= self._reader_need + snap  # and its hand-back copy

    def _load_in_reader(self, pool, snap_num: int) -> tuple:
        """Read a snapshot in a reader process (in-process if it fails)."""
        try:
            halos, galaxies, peak, times = pool.submit(
                _read_in_worker, self._spec, snap_num, self._hot_columns
            ).result()
        except Exception:
            return self._load(snap_num)
        # What readers need, measured (each reader's peak so far), and how
        # long each stage took (the bench reports them).
        with self._admit_cv:
            self._reader_need = max(self._reader_need, int(peak))
            for k, v in times.items():
                self.stage_times.setdefault(k, []).append(v)
        budget.note_reader_need(self._reader_need)
        _note(halos, galaxies)
        galaxies.set_on_load(
            lambda nbytes, s=snap_num: self._cached_load.grow(s, nbytes)
        )
        return halos, galaxies

    def _reader_pool(self):
        """The reader processes, started at the first background load
        (sized from the snapshots read so far); None for none."""
        if self._processes == 0 or budget.hd_open():
            return None
        with self._pool_lock:
            if self._pool_sized:
                return self._pool
            self._pool_sized = True
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            from visage import procs

            sizes = self._cached_load._sizes.values()
            snap = max(sizes, default=0)
            if snap >= BIG_SNAPSHOT_BYTES:
                return None  # big: loaded here, one at a time
            n = self._processes
            if n is None and os.environ.get("VISAGE_READERS"):
                try:
                    n = max(0, int(os.environ["VISAGE_READERS"]))
                except ValueError:
                    n = None
            n = reader_count(snap) if n is None else n
            if n < 1:
                return None
            self._bg_slots = BoundedSemaphore(n)
            self._reader_need = max(self._reader_need, reader_need(snap))
            # Each reader process works (reads rank files, works out the
            # crowding) with its share of the cores, so together they use
            # all of them without crowding each other out.
            cores = system.cpu_count()
            share = max(1, (cores if budget.hpc_mode() else cores - 1) // n)
            self._pool = pool = ProcessPoolExecutor(
                max_workers=n,
                mp_context=mp.get_context("spawn"),
                initializer=_reader_init,
                initargs=(os.getpid(), share),
            )
            # Released however the loader ends: shutdown, ViSAGE closing,
            # or the loader simply dropped.
            owner = id(self)
            self._stopper = weakref.finalize(self, _end_pool, pool, owner)
            procs.add_cleanup(self._stopper)
            return self._pool

    def _stop_pool(self) -> None:
        from visage import procs

        with self._pool_lock:
            stopper, self._stopper = getattr(self, "_stopper", None), None
            self._pool = None
            self._pool_sized = False  # sized afresh if they start again
        if stopper is not None:
            stopper()  # once only (a finalizer)
            procs.remove_cleanup(stopper)

    def _prefetch_neighbours(self, current: int) -> None:
        n = self._snap_table.count
        with self._lock:
            for offset in range(1, self._prefetch_radius + 1):
                for snap in (current - offset, current + offset):
                    if 0 <= snap < n and snap not in self._futures:
                        self._futures[snap] = self._submit(snap)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._stop_pool()


def _reader_init(parent_pid: int, cores: int) -> None:
    """A reader process: ends with ViSAGE; works alone with its share of
    the cores (crowding on threads), starting no workers of its own: each
    Python worker costs ~100-150 MB before it reads anything, and pools
    within pools (16 in the main process, 3 in each of 5 readers on
    OzSTAR) ran a job out of memory.  Readers side by side are the
    parallelism, as SAGE's MPI ranks are."""
    from visage import procs

    os.environ["VISAGE_CPUS"] = str(max(1, cores))
    os.environ["VISAGE_RANK_READERS"] = "0"
    procs.watch_parent(parent_pid)
