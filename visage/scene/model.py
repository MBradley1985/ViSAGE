from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from visage.utils import labels
from visage.io.sage_files import open_snapshot, probe_snapshot
import pyvista as pv

from visage.config import SimConfig
from visage.io.par_reader import parse_par
from visage.io.snapshot_table import SnapshotTable
from visage.parallel.loader import SnapshotLoader
from visage.scene.galaxy_layer import GalaxyLayer
from visage.scene.halo_layer import HaloLayer

# HDF5 field names probed for availability, keyed by the filter UI state name
_OPTIONAL_FIELDS: dict[str, str] = {
    # Core for a SAGE model; a MIMIC package may not write them
    "stellar_mass": "StellarMass",
    "bulge_mass": "BulgeMass",
    "cold_gas": "ColdGas",
    "sfr_total": "StarFormationRate",
    # Already-handled optionals
    "bh_mass": "BlackHoleMass",
    "ics_mass": "IntraClusterStars",
    "ffb_regime": "FFBRegime",
    "cgm_regime": "Regime",
    "central_mvir": "CentralMvir",
    "h2_mass": "H2gas",
    "cgm_gas": "CGMgas",
    "hot_gas": "HotGas",
    "galaxy_id": "GalaxyIndex",
    "central_id": "CentralGalaxyIndex",
    "time_of_infall": "TimeOfInfall",
    # Halo structural (written per-galaxy by SAGE)
    "len_particles": "Len",
    "vmax": "Vmax",
    "concentration": "Concentration",
    "spin": "Spin",
    # Galaxy structural
    "disk_radius": "DiskRadius",
    "bulge_radius": "BulgeRadius",
    "merger_bulge_mass": "MergerBulgeMass",
    "merger_bulge_radius": "MergerBulgeRadius",
    "instability_bulge_mass": "InstabilityBulgeMass",
    "instability_bulge_radius": "InstabilityBulgeRadius",
    # Gas / outflows
    "h1_gas": "H1gas",
    "ejected_mass": "EjectedMass",
    "outflow_rate": "OutflowRate",
    "mass_loading": "MassLoading",
    "cooling": "Cooling",
    "heating": "Heating",
    # SFR components
    "sfr_bulge": "SfrBulge",
    "sfr_disk": "SfrDisk",
    "sfr_bulge_z": "SfrBulgeZ",
    "sfr_disk_z": "SfrDiskZ",
    # Metals
    "metals_cold_gas": "MetalsColdGas",
    "metals_stellar_mass": "MetalsStellarMass",
    "metals_bulge_mass": "MetalsBulgeMass",
    "metals_hot_gas": "MetalsHotGas",
    "metals_ejected_mass": "MetalsEjectedMass",
    "metals_ics": "MetalsIntraClusterStars",
    "metals_cgm_gas": "MetalsCGMgas",
}


def with_totals(fields: dict) -> dict:
    """`fields` with "sfr": the model writes a total star formation rate,
    as one dataset (MIMIC's SAGE16) or as disc and bulge rates (SAGE26)."""
    fields["sfr"] = bool(
        fields.get("sfr_total")
        or (fields.get("sfr_disk") and fields.get("sfr_bulge"))
    )
    return fields


class Model:
    """A single SAGE simulation, with its own loader, layers, and metadata.

    Multiple Models share a single PyVista plotter (each adds its own actors).
    Visibility is per-model; the Scene owns several of these and decides which
    are rendered.
    """

    def __init__(
        self,
        par_path: str | Path,
        plotter: pv.Plotter,
        loader_kwargs: dict,
    ) -> None:
        self.path: Path = Path(par_path)
        self.name: str = self.path.stem
        self.cfg: SimConfig = parse_par(par_path)
        self.snap_table: SnapshotTable = SnapshotTable(self.cfg.snap_list_path)
        self.loader: SnapshotLoader = SnapshotLoader(
            config=self.cfg,
            snap_table=self.snap_table,
            **loader_kwargs,
        )
        self._check_memory()
        self.halo_layer: HaloLayer = HaloLayer(plotter)
        self.galaxy_layer: GalaxyLayer = GalaxyLayer(plotter)
        self.fields_available: dict[str, bool] = self._detect_fields()
        # Per-galaxy datasets SAGE wrote that ViSAGE has no named field
        # for — discovered from the file so filters and Colour-by always
        # match the model's actual output.
        self.extra_fields: list[dict] = self._detect_extra_fields()
        self._current_snap: int = -1
        self._offset: np.ndarray = np.zeros(3, dtype=np.float64)

    def _check_memory(self) -> None:
        """Refuse a model too big for the memory cap, saying what it
        needs (it is never squeezed in or thinned to fit); otherwise tell
        the budget how big its snapshots are before the first loads."""
        from visage.parallel.loader import biggest_snapshot_points
        from visage.utils import budget

        try:
            points = biggest_snapshot_points(self.loader)
        except Exception:  # unreadable here: the first load will say
            return
        need = budget.need_bytes(points)
        if need > budget.cap_bytes():
            self.loader.shutdown()
            raise budget.TooBig(self.name, need, points)
        budget.note_snapshot(budget.BYTES_PER_OBJECT * points, points)
        # A big box opens with level of detail on (visage.scene.dilution),
        # before its first, otherwise very slow, draw.
        from visage import system
        from visage.scene.dilution import DILUTION

        if DILUTION.auto_on(points, system.software_rendering_likely()):
            print(
                f"Level of detail on: {points:,} galaxies and haloes in the "
                f"biggest snapshot; drawing {DILUTION.target:,} of each, "
                "everything near the camera",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Field availability detection
    # ------------------------------------------------------------------

    def _detect_fields(self) -> dict[str, bool]:
        """Probe the SAGE HDF5 to see which optional fields exist."""
        out = dict.fromkeys(_OPTIONAL_FIELDS, False)
        out["mean_age"] = False
        try:
            # Probe the last snapshot — most likely to contain all fields.
            snap = probe_snapshot(
                self.cfg.hdf5_path, self.snap_table.count - 1
            )
            if snap is None:
                return out
            with open_snapshot(self.cfg.hdf5_path, snap) as grp:
                for ui_key, hdf_field in _OPTIONAL_FIELDS.items():
                    out[ui_key] = hdf_field in grp
                # Stellar age is computed from the SFH pair, found by
                # shape so a renamed dataset doesn't grey the slider out.
                from visage.io.galaxy_reader import find_sfh_datasets

                sfh_disk, sfh_bulge = find_sfh_datasets(grp)
                out["mean_age"] = (
                    sfh_disk is not None and sfh_bulge is not None
                )
        except Exception:
            pass
        return with_totals(out)

    @staticmethod
    def _pretty_label(name: str) -> str:
        """ "MetalsColdGas" -> "Metals Cold Gas"; "sfr_new" -> "Sfr New"."""
        import re

        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name.replace("_", " "))
        words = [w if w.isupper() else w.lower() for w in spaced.split()]
        return " ".join(words)[:1].upper() + " ".join(words)[1:]

    def _detect_extra_fields(self) -> list[dict]:
        """Describe every per-galaxy dataset with no named field of its own.

        Each entry carries what the UI needs to build a filter and a
        Colour-by mode: the HDF5 name, a readable label, whether it wants
        a log scale, and the value range (in log10 units when log).
        """
        from visage.io.galaxy_reader import discover_extra_fields

        out: list[dict] = []
        try:
            snap = probe_snapshot(
                self.cfg.hdf5_path, self.snap_table.count - 1
            )
            if snap is None:
                return out
            # Ranges (0.5-99.5 percentiles) from the first rank file's
            # rows: a fair sample of the run, without reading every rank
            # file's columns (miniUchuu's 64: 36 s on Lustre).
            # (All of them when the first holds too few to be a sample.)
            from contextlib import ExitStack

            import h5py

            from visage.io.sage_files import galaxy_files

            first = galaxy_files(self.cfg.hdf5_path)[0]
            with ExitStack() as stack:
                f = stack.enter_context(h5py.File(first, "r"))
                grp = f[f"Snap_{snap}"]
                rows = grp["Mvir"].shape[0] if "Mvir" in grp else 0
                if rows < 10_000:
                    grp = stack.enter_context(
                        open_snapshot(self.cfg.hdf5_path, snap)
                    )
                for name in discover_extra_fields(grp):
                    v = np.asarray(grp[name], dtype=np.float64)
                    v = v[np.isfinite(v)]
                    if v.size == 0:
                        continue
                    pos = v[v > 0]
                    # Log scale when the field is non-negative and spans
                    # more than three decades — the usual mass/rate case.
                    log = bool(
                        v.min() >= 0.0
                        and pos.size > 0
                        and pos.max() / max(pos.min(), 1e-300) >= 1.0e3
                    )
                    if log:
                        lo, hi = np.percentile(np.log10(pos), [0.5, 99.5])
                        lo, hi = float(np.floor(lo)), float(np.ceil(hi))
                    else:
                        lo, hi = np.percentile(v, [0.5, 99.5])
                        lo, hi = float(lo), float(hi)
                        # Round out to a tidy slider extent rather than the
                        # raw percentile — whole decades would be far too
                        # coarse for a field that lives in, say, 0–0.2.
                        span = hi - lo
                        if span > 0:
                            import math

                            q = 10.0 ** math.floor(math.log10(span) - 1.0)
                            lo = math.floor(lo / q) * q
                            hi = math.ceil(hi / q) * q
                    if hi <= lo:
                        hi = lo + 1.0
                    known = labels.discovered(name, log)
                    plain = self._pretty_label(name)
                    out.append(
                        {
                            "key": name,
                            "label": known[0] if known else plain,
                            "slider": known[1] if known else None,
                            "log": log,
                            "min": lo,
                            "max": hi,
                        }
                    )
        except Exception:
            return []
        return out

    # ------------------------------------------------------------------
    # Snapshot loading
    # ------------------------------------------------------------------

    def set_snapshot(self, snap_num: int) -> None:
        snap_num = max(0, min(int(snap_num), self.snap_table.count - 1))
        if snap_num == self._current_snap:
            return
        halos, galaxies = self.loader.get(snap_num)
        self.halo_layer.update(halos)
        self.galaxy_layer.update(galaxies)
        self._current_snap = snap_num

    @property
    def current_snap(self) -> int:
        return self._current_snap

    @property
    def snap_count(self) -> int:
        return self.snap_table.count

    @property
    def written(self) -> list[int]:
        """The snapshots the run wrote, in order: a SAGE26 run can write
        only some (NumOutputs); the others hold no galaxies and aren't
        offered.  Every snapshot when the run wrote them all."""
        if getattr(self, "_written", None) is None:
            from visage.io.sage_files import written_snapshots

            try:
                got = written_snapshots(self.cfg.hdf5_path)
            except Exception:
                got = []
            n = self.snap_table.count
            self._written = [s for s in got if 0 <= s < n] or list(range(n))
        return self._written

    @property
    def snap_min(self) -> int:
        return self.written[0]

    @property
    def snap_max(self) -> int:
        return self.written[-1]

    def nearest_written(self, snap: int, direction: int = 0) -> int:
        """`snap` if the run wrote it; else the written snapshot nearest
        to it (direction 0), or the next one after it (+1) or before it
        (-1), staying within the run."""
        import bisect

        w = self.written
        snap = int(snap)
        i = bisect.bisect_left(w, snap)
        if i < len(w) and w[i] == snap and direction == 0:
            return snap
        if direction > 0:
            j = bisect.bisect_right(w, snap)
            return w[min(j, len(w) - 1)]
        if direction < 0:
            j = bisect.bisect_left(w, snap) - 1
            return w[max(j, 0)]
        if i == 0:
            return w[0]
        if i >= len(w):
            return w[-1]
        # A tie goes to the later snapshot (lower redshift).
        return w[i] if w[i] - snap <= snap - w[i - 1] else w[i - 1]

    @property
    def box_size(self) -> float:
        return self.cfg.box_size

    # ------------------------------------------------------------------
    # Visibility (toggles both layers together)
    # ------------------------------------------------------------------

    @property
    def visible(self) -> bool:
        return self.halo_layer.visible or self.galaxy_layer.visible

    @visible.setter
    def visible(self, v: bool) -> None:
        v = bool(v)
        self.halo_layer.visible = v
        self.galaxy_layer.visible = v

    @property
    def offset(self) -> np.ndarray:
        return self._offset.copy()

    @offset.setter
    def offset(self, v: np.ndarray) -> None:
        self._offset = np.asarray(v, dtype=np.float64)
        f32 = self._offset.astype(np.float32)
        self.halo_layer.set_offset(f32)
        self.galaxy_layer.set_offset(f32)

    def shutdown(self) -> None:
        self.loader.shutdown()
