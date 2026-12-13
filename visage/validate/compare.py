"""How far the model sits from the data: a few plain numbers per check."""

from __future__ import annotations

import numpy as np


def quantify(
    model_x, model_y, obs_x, obs_y, obs_err=None, log: bool = True
) -> dict:
    """The model, interpolated to the observed points where both exist,
    against the data: `median_ratio` (model/data), `median_dex` (log10 of
    it, when `log`), `chi2_dof` (with the data's errors) and `points`, the
    number compared.  Points outside the model's range are left out."""
    mx = np.asarray(model_x, float)
    my = np.asarray(model_y, float)
    ox = np.asarray(obs_x, float)
    oy = np.asarray(obs_y, float)
    good_m = np.isfinite(mx) & np.isfinite(my) & ((my > 0) if log else True)
    mx, my = mx[good_m], my[good_m]
    order = np.argsort(mx)
    mx, my = mx[order], my[order]
    keep = np.isfinite(ox) & np.isfinite(oy) & (oy > 0 if log else True)
    if len(mx) >= 2:
        keep &= (ox >= mx[0]) & (ox <= mx[-1])
    else:
        keep &= False
    out = dict(points=int(keep.sum()))
    if not keep.any():
        return out | dict(median_ratio=None, median_dex=None, chi2_dof=None)
    if log:
        model_at = 10.0 ** np.interp(ox[keep], mx, np.log10(my))
    else:
        model_at = np.interp(ox[keep], mx, my)
    ratio = model_at / oy[keep]
    out["median_ratio"] = float(np.median(ratio))
    out["median_dex"] = (
        float(np.median(np.log10(ratio)))
        if log and np.all(ratio > 0)
        else None
    )
    out["chi2_dof"] = None
    if obs_err is not None:
        err = np.asarray(obs_err, float)
        if err.ndim == 2:  # (lower, upper): the side the model lies on
            err = np.where(model_at > oy[keep], err[1][keep], err[0][keep])
        else:
            err = err[keep]
        ok = np.isfinite(err) & (err > 0)
        if ok.any():
            resid = (model_at[ok] - oy[keep][ok]) / err[ok]
            out["chi2_dof"] = float(np.sum(resid**2) / ok.sum())
    return out


def figure_numbers(fig, model_label: str | None = None) -> dict:
    """The numbers for a plot drawn by visage.plots: each set of observed
    points (an errorbar container, named by the observations legend)
    against the model line of the same colour on the same axes, or the
    only model line there, or else the line labelled `model_label` (e.g.
    "Stellar disk" for stellar sizes).  Log axes are compared in log."""
    from matplotlib.colors import to_rgba
    from matplotlib.container import ErrorbarContainer

    out = {}
    for ax in fig.axes:
        models = [
            ln
            for ln in ax.get_lines()
            if ln.get_linestyle() not in ("None", "", " ")
            and not ln.get_label().startswith("_")
            and len(ln.get_xdata()) >= 2
        ]
        names = [h.get_label() for h in getattr(ax, "_obs", [])]
        bars = [c for c in ax.containers if isinstance(c, ErrorbarContainer)]
        logx = ax.get_xscale() == "log"
        logy = ax.get_yscale() == "log"
        for i, bar in enumerate(bars):
            data = bar.lines[0]
            colour = to_rgba(data.get_markeredgecolor())
            same = [m for m in models if to_rgba(m.get_color()) == colour]
            model = same[0] if len(same) == 1 else None
            if model is None and len(models) == 1:
                model = models[0]
            if model is None and model_label is not None:
                named = [m for m in models if m.get_label() == model_label]
                model = named[0] if named else None
            if model is None:
                continue
            ox = np.asarray(data.get_xdata(), float)
            oy = np.asarray(data.get_ydata(), float)
            err = None
            if bar.has_yerr and bar.lines[2]:
                segs = bar.lines[2][-1].get_segments()
                if len(segs) == len(oy):
                    lo = np.array(
                        [
                            oy[k] - min(s[0][1], s[1][1])
                            for k, s in enumerate(segs)
                        ]
                    )
                    hi = np.array(
                        [
                            max(s[0][1], s[1][1]) - oy[k]
                            for k, s in enumerate(segs)
                        ]
                    )
                    err = np.vstack([lo, hi])
            mx = np.asarray(model.get_xdata(), float)
            my = np.asarray(model.get_ydata(), float)
            if logx:
                good = mx > 0
                mx, my = np.log10(mx[good]), my[good]
                ok = ox > 0
                ox = np.where(ok, np.log10(np.where(ok, ox, 1.0)), np.nan)
            name = names[i] if i < len(names) else f"observations {i + 1}"
            got = quantify(mx, my, ox, oy, err, log=logy)
            got["model"] = model.get_label()
            out[name] = got
    return out
