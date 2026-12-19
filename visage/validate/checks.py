"""The checks: each one figure of model beside data, and its numbers.

A check is registered with @check and called with a Run (what the run and
its cone offer); it returns a Result, or None when the run can't make it
(the reason goes in `Run.skipped`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from visage.plots import style
from visage.plots.obs import DATA
from visage.validate.compare import quantify

CHECKS: dict = {}


def box_note(run) -> list[str]:
    """What the box holds at its massive end, counted from the run itself:
    where a mass function rests on few galaxies, the reader sees it."""
    if not run.box_size or not run.snapshots:
        return []
    s = run.snapshots[min(run.snapshots)]
    try:
        m = np.asarray(s("StellarMass"), float)  # Msun (the sample's)
    except KeyError:
        return []
    n11 = int((m > 1e11).sum())
    n115 = int((m > 10**11.5).sum())
    return [
        f"This box is {run.box_size:g} Mpc/h ({s.volume:.3g} Mpc^3): at "
        f"z = {s.z:.2f} it holds {n11:,} galaxies above 10^11 Msun and "
        f"{n115:,} above 10^11.5 Msun; mass functions and bright counts "
        "there rest on that many."
    ]


def check(key: str, title: str, needs: str, group: str):
    """Register a check. `needs`: "cone" or "box"; `group`: the report's
    section ("Survey-selected cone", "Box across redshift", ...)."""

    def add(fn):
        CHECKS[key] = dict(fn=fn, title=title, needs=needs, group=group)
        return fn

    return add


@dataclass
class Result:
    fig: object
    numbers: dict
    notes: list = field(default_factory=list)


@dataclass
class Run:
    """What a check reads: the cone's columns and area, the box's
    snapshots (each a visage.plots.catalogue.Sample)."""

    cone: object = None  # a column reader, or None
    cone_area_deg2: float = 0.0
    box_size: float = 0.0  # Mpc/h (from the files' headers; 0 unknown)
    h: float = 0.7  # the run's cosmology (from the files' headers)
    omega_m: float = 0.3
    omega_l: float = 0.7
    snapshots: dict = field(default_factory=dict)  # z -> Sample
    skipped: dict = field(default_factory=dict)  # check key -> reason

    def cone_has(self, name: str) -> bool:
        if self.cone is None:
            return False
        try:
            self.cone(name)
        except KeyError:
            return False
        return True


def _ecsv(name: str) -> dict:
    """An ECSV table from the bundled data, as {column: array}."""
    lines = (DATA / name).read_text().splitlines()
    body = [ln for ln in lines if ln and not ln.startswith("#")]
    head = body[0].split()
    rows = np.array([[float(v) for v in ln.split()] for ln in body[1:]])
    return {h: rows[:, i] for i, h in enumerate(head)}


# ── Survey-selected cone ───────────────────────────────────────────────

GAMA_LIMIT = 19.65  # r_KiDS, the GAMA III Main Survey (SC >= 7)


@check("gama_nz", "GAMA DR4 n(z), r < 19.65", "cone", "Survey-selected cone")
def gama_nz(run: Run):
    """Galaxies per deg^2 per unit z with r_KiDS < 19.65, against the GAMA
    III Main Survey (Driver et al. 2022) in G09, G12 and G15."""
    band = "mag_obs_kids_r"
    if not run.cone_has(band):
        run.skipped["gama_nz"] = (
            "the cone has no observed-frame KiDS r: run its photometry with "
            "the KiDS bands"
        )
        return None
    gama = _ecsv("gama_dr4_nz_r1965.ecsv")
    edges = np.append(gama["z_lo"], gama["z_hi"][-1])
    centres = 0.5 * (edges[1:] + edges[:-1])
    z = np.asarray(run.cone("redshift_observed"), float)
    mag = np.asarray(run.cone(band), float)
    sel = np.isfinite(mag) & (mag < GAMA_LIMIT)
    counts = np.histogram(z[sel], edges)[0]
    per = run.cone_area_deg2 * np.diff(edges)
    model = counts / per
    zmax = float(np.max(z)) if len(z) else 0.0
    # Bins the cone reaches (its last galaxy sits just short of its edge).
    covered = edges[1:] <= zmax + 0.25 * np.diff(edges)

    fig, ax = style.new_figure(False)
    ink = style.ink(False)
    ax.step(
        edges[:-1][covered],
        model[covered],
        where="post",
        color=ink,
        lw=2,
        label=f"SAGE26 cone ({run.cone_area_deg2:.1f} deg$^2$)",
    )
    style.observed(
        ax,
        centres,
        gama["n_z_complete"],
        "GAMA DR4 (Driver+22)",
        yerr=gama["n_z_complete_err"],
    )
    ax.set_xlabel(r"Redshift $z$")
    ax.set_ylabel(r"$dN/dz$ (deg$^{-2}$), $r_{\rm KiDS} < 19.65$")
    ax.set_xlim(0, min(0.6, max(zmax, 0.1)))
    style.legends(ax, "upper right", "lower center")
    numbers = quantify(
        centres[covered],
        model[covered],
        centres,
        gama["n_z_complete"],
        gama["n_z_complete_err"],
    )
    model_total = float(np.sum(counts[covered]) / run.cone_area_deg2)
    data_total = float(
        np.sum((gama["n_z_complete"] * np.diff(edges))[covered])
    )
    numbers |= dict(
        per_deg2_model=model_total,
        per_deg2_data=data_total,
        z_max_cone=zmax,
    )
    notes = [
        "Data: Poisson errors only; field-to-field variance in GAMA is "
        "larger (each field is ~60 deg^2).",
        "Selection: observed-frame r_KiDS (VST OmegaCAM r, filter + CCD) "
        "below 19.65, redshifts as observed (with peculiar velocities).",
    ]
    if zmax < edges[-1]:
        notes.append(
            f"The cone reaches z = {zmax:.2f}; bins beyond it left out."
        )
    return Result(fig, numbers, notes + box_note(run))


# Driver et al. (2016) number counts: our band -> (instrument, band) in
# their table (per deg^2 per 0.5 mag).
DRIVER16_BANDS = {
    "galex_fuv": ("GALEX", "FUV"),
    "galex_nuv": ("GALEX", "NUV"),
    "sdss_u": ("SDSS", "u"),
    "sdss_g": ("SDSS", "g"),
    "sdss_r": ("SDSS", "r"),
    "sdss_i": ("SDSS", "i"),
    "vista_y": ("VISTA", "Y"),
    "vista_j": ("VISTA", "J"),
    "vista_h": ("VISTA", "H"),
    "vista_k": ("VISTA", "K"),
    "irac_1": ("Spitzer", "IRAC1"),
    "irac_2": ("Spitzer", "IRAC2"),
}


def _driver16():
    rows = np.genfromtxt(
        DATA / "driver16_counts.data",
        dtype=None,
        encoding=None,
        delimiter="\t",
        usecols=(0, 1, 2, 3, 4),
    )
    return rows


@check("counts", "Number counts (Driver+16)", "cone", "Survey-selected cone")
def counts(run: Run):
    """Galaxies per deg^2 per mag in each band the cone has, against
    Driver et al. (2016).  A magnitude bin is left out of the numbers when
    more than 5% of its galaxies lie in the cone's last tenth in redshift:
    fainter than that, the cone's depth, not the model, sets the counts."""
    bands = [b for b in DRIVER16_BANDS if run.cone_has(f"mag_obs_{b}")]
    if not bands:
        run.skipped["counts"] = "the cone has no observed-frame magnitudes"
        return None
    table = _driver16()
    z = np.asarray(run.cone("redshift_observed"), float)
    deep = z > 0.9 * float(np.max(z))
    edges = np.arange(10.0, 30.01, 0.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = style.new_figure(False)
    colours = style.plasma(len(bands), False)
    numbers = {}
    for band, colour in zip(bands, colours, strict=True):
        inst, name = DRIVER16_BANDS[band]
        d = table[(table["f0"] == inst) & (table["f1"] == name)]
        mag = np.asarray(run.cone(f"mag_obs_{band}"), float)
        ok = np.isfinite(mag)
        n = np.histogram(mag[ok], edges)[0]
        n_deep = np.histogram(mag[ok & deep], edges)[0]
        model = n / 0.5 / run.cone_area_deg2
        complete = (n > 0) & (n_deep <= 0.05 * np.maximum(n, 1))
        ax.plot(centres[n > 0], model[n > 0], color=colour, lw=1, alpha=0.4)
        ax.plot(
            centres[complete],
            model[complete],
            color=colour,
            lw=2,
            label=f"{inst} {name}",
        )
        if len(d):
            style.observed(
                ax,
                d["f2"],
                d["f3"] / 0.5,
                f"Driver+16 {inst} {name}",
                yerr=d["f4"] / 0.5,
                colour=colour,
            )
            got = quantify(
                centres[complete],
                model[complete],
                d["f2"],
                d["f3"] / 0.5,
                d["f4"] / 0.5,
            )
            got["complete_to_mag"] = (
                float(centres[complete].max()) if complete.any() else None
            )
            numbers[band] = got
    ax.set(yscale="log", xlabel="Apparent magnitude (AB)")
    ax.set_ylabel(r"$N$ (mag$^{-1}$ deg$^{-2}$)")
    style.legends(ax, "upper left", "lower right")
    notes = [
        "Thin lines: magnitudes where the cone's redshift limit cuts the "
        "counts (left out of the numbers).",
    ]
    return Result(fig, numbers, notes + box_note(run))


# Driver et al. (2012) GAMA z < 0.1 luminosity functions (h = 1 units).
DRIVER12 = (
    ("galex_fuv", "lf1500_z0_driver12.data", "FUV"),
    ("galex_nuv", "lf2300_z0_driver12.data", "NUV"),
    ("sdss_u", "lfu_z0_driver12.data", "u"),
    ("sdss_g", "lfg_z0_driver12.data", "g"),
    ("sdss_r", "lfr_z0_driver12.data", "r"),
    ("2mass_ks", "lfk_z0_driver12.data", "K"),
)
DRIVER12_ZMAX = 0.1


@check(
    "lf_z0",
    "z < 0.1 luminosity functions (Driver+12)",
    "cone",
    "Survey-selected cone",
)
def lf_z0(run: Run):
    """Rest-frame luminosity functions of the cone's galaxies at z < 0.1,
    against GAMA (Driver et al. 2012).  The model's faint end is where its
    box stops resolving galaxies, not a prediction."""
    from visage.plots.catalogue import shell_volume

    have = [
        (b, f, lab)
        for b, f, lab in DRIVER12
        if run.cone_has(f"mag_rest_{b}") and (DATA / f).exists()
    ]
    if not have:
        run.skipped["lf_z0"] = "the cone has no rest-frame magnitudes"
        return None
    z = np.asarray(run.cone("redshift_cosmological"), float)
    near = z < DRIVER12_ZMAX
    area_sr = run.cone_area_deg2 * (np.pi / 180.0) ** 2
    volume = shell_volume(
        area_sr, 0.0, DRIVER12_ZMAX, run.h, run.omega_m, run.omega_l
    )
    edges = np.arange(-28.0, -10.0, 0.5)
    centres = 0.5 * (edges[1:] + edges[:-1])
    h = run.h
    fig, ax = style.new_figure(False)
    colours = style.plasma(len(have), False)
    numbers = {}
    for (band, name, label), colour in zip(have, colours, strict=True):
        m = np.asarray(run.cone(f"mag_rest_{band}"), float)
        ok = near & np.isfinite(m)
        model = np.histogram(m[ok], edges)[0] / 0.5 / volume
        keep = model > 0
        ax.plot(centres[keep], model[keep], color=colour, label=label)
        d = np.loadtxt(DATA / name)
        d = d[d[:, 1] > 0]
        # M - 5 log h and (Mpc/h)^-3 per 0.5 mag, to h-free per mag.
        ox = d[:, 0] + 5 * np.log10(h)
        oy = d[:, 1] * h**3 / 0.5
        oe = d[:, 2] * h**3 / 0.5
        style.observed(
            ax, ox, oy, f"Driver+12 {label}", yerr=oe, colour=colour
        )
        numbers[band] = quantify(centres[keep], model[keep], ox, oy, oe)
    ax.set(yscale="log", xlim=(-14, -27), ylim=(1e-7, 1e-1))
    ax.set_xlabel("Absolute magnitude (AB)")
    ax.set_ylabel(r"$\phi$ (Mpc$^{-3}$ mag$^{-1}$)")
    style.legends(ax, "upper left", "lower right")
    notes = [
        f"Model: cone galaxies at z < {DRIVER12_ZMAX} in "
        f"{volume:.3g} Mpc^3; its faint end is set by the box's resolution.",
    ]
    return Result(fig, numbers, notes + box_note(run))


@check(
    "smf_primus",
    "Stellar mass function at 0.2 < z < 0.5 (PRIMUS)",
    "box",
    "Box across redshift",
)
def smf_primus(run: Run):
    """The box's stellar mass function at the snapshot nearest each PRIMUS
    redshift bin's middle, against Moustakas et al. (2013, ApJ 767, 50):
    the galaxies a GAMA-depth cone sees at z ~ 0.2-0.5."""
    d = _ecsv("moustakas13_smf_primus.ecsv")
    zs = sorted(run.snapshots)
    if not zs:
        run.skipped["smf_primus"] = "no snapshots read"
        return None
    bins = (
        (0.2, 0.3, "020_030"),
        (0.3, 0.4, "030_040"),
        (0.4, 0.5, "040_050"),
    )
    edges = np.arange(8.95, 12.06, 0.1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = style.new_figure(False)
    colours = style.plasma(len(bins), False)
    numbers, notes = {}, []
    for (lo, hi, key), colour in zip(bins, colours, strict=True):
        z = min(zs, key=lambda x: abs(x - (lo + hi) / 2))
        if not lo - 0.05 <= z <= hi + 0.05:
            continue
        s = run.snapshots[z]
        lm = np.log10(np.asarray(s("StellarMass"), float) + 1e-30)  # Msun
        n = np.histogram(lm, edges)[0]
        phi = n / s.volume / 0.1
        keep = n >= 10  # bins of fewer galaxies left out
        label = f"{lo:g}<z<{hi:g}"
        ax.plot(centres[keep], phi[keep], color=colour, label=f"z = {z:.2f}")
        # h70 = 1 in the table: masses to this run's h (M ~ h^-2), and
        # densities (Phi ~ h^3).
        ok = np.isfinite(d[f"logphi_z{key}"])
        ox = d["logM"][ok] + 2 * np.log10(0.7 / s.h)
        oy = 10 ** d[f"logphi_z{key}"][ok] * (s.h / 0.7) ** 3
        oe = oy * np.log(10) * d[f"err_z{key}"][ok]
        style.observed(ax, ox, oy, f"PRIMUS {label}", yerr=oe, colour=colour)
        numbers[label] = quantify(centres[keep], phi[keep], ox, oy, oe)
        # The massive end alone: what a GAMA-depth cone sees at these z.
        big = ox >= 10.7
        numbers[f"{label}, log M > 10.7"] = quantify(
            centres[keep], phi[keep], ox[big], oy[big], oe[big]
        )
    if not numbers:
        run.skipped["smf_primus"] = "no snapshot at 0.2 < z < 0.5"
        return None
    ax.set(yscale="log", xlim=(9.4, 12), ylim=(1e-6, 1e-1))
    ax.set_xlabel(r"log$_{10}$ M$_*$ (M$_\odot$)")
    ax.set_ylabel(r"$\phi$ (Mpc$^{-3}$ dex$^{-1}$)")
    style.legends(ax, "upper right", "lower left")
    notes.append(
        "Bins with fewer than 10 model galaxies are left out.  Data: "
        "Moustakas et al. 2013, Table 4 (Chabrier IMF, as the photometry)."
    )
    return Result(fig, numbers, notes + box_note(run))


# ── Box across redshift: SAGE26's standard plots, as the Plotting tab
#    draws them, with their numbers read back from the figures ─────────

BOX_PLOTS = (
    # key, title, the model line unmatched observations compare with
    ("smf", "Stellar mass function at z ~ 0", None),
    ("smf_z", "Stellar mass function at four redshifts", None),
    ("smd", "Stellar mass density", None),
    ("sfrd", "SFR density", None),
    ("disc_sizes", "Size-mass (late types)", "Stellar disk"),
)


def _plot_check(key: str, model_label: str | None = None):
    def run_plot(run: Run):
        from visage.plots import history, local, observed  # noqa: F401
        from visage.plots.base import PLOTS, Options, Plot
        from visage.validate.compare import figure_numbers

        if key not in PLOTS:
            run.skipped[key] = "no such plot in this ViSAGE"
            return None
        views = [run.snapshots[z] for z in sorted(run.snapshots, reverse=True)]
        latest = run.snapshots[min(run.snapshots)]
        try:
            fig = PLOTS[key]["fn"](Plot(latest, views, Options()))
        except KeyError as exc:
            run.skipped[key] = f"the run has no {exc}"
            return None
        return Result(
            fig,
            figure_numbers(fig, model_label),
            ["As the Plotting tab draws it."] + box_note(run),
        )

    return run_plot


for _key, _title, _model in BOX_PLOTS:
    check(_key, _title, "box", "Box across redshift")(
        _plot_check(_key, _model)
    )
