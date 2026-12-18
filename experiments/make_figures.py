"""Render every figure in ``figures/`` from the committed experiment results.

Figures are static, so they carry axis labels and direct series labels instead of
a legend wherever two series would otherwise be told apart by colour alone.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _common import (  # noqa: E402
    DICT_SETUP,
    FIGURES,
    MEAS_SETUP,
    RESULTS,
    Medium,
    effective_noise,
    get_dictionary,
    measure,
)
from isr import ReducedMedium, from_reduced, profile_axis_mm, render_profile, residual_grid  # noqa: E402

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e4e4e4"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _tidy(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _plain_log_axis(ax, ticks, axis: str = "x") -> None:
    """Log axis with plain decimal labels: the default minor labels collide."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_minor_locator(NullLocator())
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _blues(n: int) -> list:
    """Single-hue sequential ramp: magnitude, not identity."""
    cmap = plt.get_cmap("Blues")
    return [cmap(v) for v in np.linspace(0.35, 0.95, n)]


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def fig_forward() -> None:
    """How the edge profile responds to the reduced extinction."""
    sigmas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    x = profile_axis_mm(MEAS_SETUP)
    colors = _blues(len(sigmas))

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bare = render_profile(Medium(1e-6, 0.5, 0.0), MEAS_SETUP, seed=7000)
    ax.plot(x, bare, color=MUTED, lw=1.4, ls=(0, (4, 2)))
    ax.annotate(
        "no slab",
        (x[-1], bare[-1]),
        xytext=(-4, 4),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=8,
    )
    for color, st in zip(colors, sigmas, strict=False):
        p = render_profile(Medium(st, 0.85, 0.0), MEAS_SETUP, seed=7001)
        ax.plot(x, p, color=color, lw=2.0, label=f"$\\tau$ = {st:g}")
    ax.set_xlabel("position across the edge  [mm]")
    ax.set_ylabel("radiance  [arb.]")
    ax.set_title("A sharp reflectance step, seen through a scattering slab")
    ax.set_xlim(x[0], x[-1])
    # Two of the six curves end almost on top of each other, so identity goes in
    # a legend rather than in labels that would overlap.
    leg = ax.legend(loc="center left", frameon=False, fontsize=8, labelcolor="linecolor")
    leg.set_title("optical depth", prop={"size": 8})
    _tidy(ax)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_forward_model.png")
    plt.close(fig)


def fig_degeneracy() -> None:
    """Profiles within a similarity family, and the error of their inversion."""
    data = _load("e2_degeneracy.json")
    noise = data["effective_noise_per_pixel"]
    family = ReducedMedium(
        sigma_t=data["families"][0]["reduced_sigma_t"], albedo=data["families"][0]["reduced_albedo"]
    )
    x = profile_axis_mm(MEAS_SETUP)
    g_values = data["g_values"]
    colors = _blues(len(g_values))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Rendered at the dictionary's sample count: this panel is about the
    # systematic drift between family members, which measurement noise would
    # otherwise hide.
    reference = render_profile(from_reduced(family, 0.0), DICT_SETUP, seed=7100)
    ax1.fill_between(x, reference - noise, reference + noise, color=GRID, lw=0)
    ax1.annotate(
        "Monte-Carlo noise band",
        (x[6], reference[6] + noise),
        xytext=(2, 10),
        textcoords="offset points",
        color=MUTED,
        fontsize=8,
    )
    for color, g in zip(colors, g_values, strict=False):
        p = render_profile(from_reduced(family, g), DICT_SETUP, seed=7110 + int(10 * g))
        ax1.plot(x, p, color=color, lw=1.8, label=f"g = {g:g}")
    ax1.set_xlabel("position across the edge  [mm]")
    ax1.set_ylabel("radiance  [arb.]")
    ax1.set_title(
        f"One similarity family ($\\sigma_t'$={family.sigma_t:g}, $\\alpha'$={family.albedo:g})"
    )
    ax1.set_xlim(x[0], x[-1])
    ax1.legend(loc="upper left", frameon=False, fontsize=8, labelcolor="linecolor", ncol=2)
    _tidy(ax1)

    for color, fam in zip((S1, S2), data["families"], strict=False):
        gs = [m["g"] for m in fam["members"]]
        err = [100 * m["sigma_t_relerr"] for m in fam["members"]]
        ax2.plot(gs, err, color=color, lw=2.0, marker="o", ms=5)
        ax2.annotate(
            f"$\\sigma_t'$ = {fam['reduced_sigma_t']:g}",
            (gs[-1], err[-1]),
            xytext=(-6, 8),
            textcoords="offset points",
            ha="right",
            color=color,
            fontsize=8,
            fontweight="bold",
        )
    ax2.axhline(0, color=MUTED, lw=1.0)
    ax2.set_xlabel("anisotropy $g$ of the true medium")
    ax2.set_ylabel("error in recovered $\\sigma_t'$  [%]")
    ax2.set_title("Isotropic dictionary, anisotropic truth")
    _tidy(ax2)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_degeneracy.png")
    plt.close(fig)


def fig_envelope() -> None:
    """Contrast and inversion error against optical depth."""
    data = _load("e3_envelope.json")
    rows = data["rows"]
    tau = [r["optical_depth"] for r in rows]
    contrast = [r["michelson_contrast"] for r in rows]
    err = [100 * r["sigma_t_relerr_rms"] for r in rows]
    env = data.get("envelope") or {}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    for ax in (ax1, ax2):
        if env:
            ax.axvspan(env["tau_min"], env["tau_max"], color="#eef4fc", lw=0, zorder=0)
        ax.set_xscale("log")
        _plain_log_axis(ax, [0.25, 0.5, 1, 2, 4, 7.5])
        _tidy(ax)

    ax1.plot(tau, contrast, color=S1, lw=2.0, marker="o", ms=5)
    ax1.set_ylabel("edge contrast")
    ax1.set_title("Where the measurement carries information")
    if env:
        ax1.annotate(
            f"usable: $\\tau$ = {env['tau_min']:.2g} - {env['tau_max']:.2g}",
            (np.sqrt(env["tau_min"] * env["tau_max"]), max(contrast) * 0.92),
            ha="center",
            color=MUTED,
            fontsize=8,
        )

    ax2.plot(tau, err, color=S2, lw=2.0, marker="o", ms=5)
    ax2.axhline(10, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    ax2.annotate(
        "10 % criterion",
        (tau[0], 10),
        xytext=(2, 4),
        textcoords="offset points",
        color=MUTED,
        fontsize=8,
    )
    ax2.set_yscale("log")
    _plain_log_axis(ax2, [1, 2, 5, 10, 20, 40], axis="y")
    ax2.set_xlabel("optical depth  $\\tau = \\sigma_t' t$")
    ax2.set_ylabel("rms error in $\\sigma_t'$  [%]")

    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_envelope.png")
    plt.close(fig)


def fig_calibration() -> None:
    """What an unmodelled gain does to the albedo estimate."""
    data = _load("e4_calibration_bias.json")
    truths = sorted({(r["sigma_t_true"], r["albedo_true"]) for r in data["rows"]})

    fig, axes = plt.subplots(1, len(truths), figsize=(9.6, 3.8), sharey=True)
    for ax, truth in zip(np.atleast_1d(axes), truths, strict=False):
        rows = [r for r in data["rows"] if (r["sigma_t_true"], r["albedo_true"]) == truth]
        gammas = [r["gamma_applied"] for r in rows]
        for color, key, label in (
            (S1, "albedo_abserr_gain", "gain fitted"),
            (S2, "albedo_abserr_nogain", "gain held at 1"),
        ):
            y = [r[key] for r in rows]
            ax.plot(gammas, y, color=color, lw=2.0, marker="o", ms=5)
            ax.annotate(
                label,
                (gammas[-1], y[-1]),
                xytext=(-6, 6),
                textcoords="offset points",
                ha="right",
                color=color,
                fontsize=8,
                fontweight="bold",
            )
        ax.axhline(0, color=MUTED, lw=1.0)
        ax.set_xlabel("applied calibration gain $\\gamma$")
        ax.set_title(f"$\\sigma_t'$ = {truth[0]:g},  $\\alpha'$ = {truth[1]:g}")
        _tidy(ax)
    np.atleast_1d(axes)[0].set_ylabel("error in recovered $\\alpha'$")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_calibration.png")
    plt.close(fig)


def fig_landscape() -> None:
    """The residual surface, with and without the gain profiled out."""
    dictionary = get_dictionary()
    noise = effective_noise(dictionary)
    truth = Medium(1.5, 0.85, 0.0)
    m = measure(truth, seed=7200)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, fit_gain, title in (
        (axes[0], True, "gain profiled out"),
        (axes[1], False, "gain held at 1"),
    ):
        ssd, _ = residual_grid(m, dictionary, fit_gain=fit_gain)
        finite = np.where(np.isfinite(ssd), ssd, np.nan)
        threshold = np.nanmin(finite) + noise**2 * np.sqrt(2 * m.size)
        im = ax.pcolormesh(
            dictionary.sigma_t,
            dictionary.albedo,
            np.log10(finite).T,
            cmap="Blues_r",
            shading="nearest",
        )
        ax.contour(
            dictionary.sigma_t,
            dictionary.albedo,
            (finite <= threshold).T.astype(float),
            levels=[0.5],
            colors=[S2],
            linewidths=2.0,
        )
        ax.plot([truth.sigma_t], [truth.albedo], marker="*", ms=14, color=S2, mec="white", mew=1.0)
        ax.set_xscale("log")
        _plain_log_axis(ax, [0.2, 0.5, 1, 2, 4, 8])
        ax.set_xlabel("$\\sigma_t'$  [mm$^{-1}$]")
        ax.set_title(title)
        _tidy(ax)
        fig.colorbar(im, ax=ax, label="$\\log_{10}$ residual")
    axes[0].set_ylabel("$\\alpha'$")
    axes[0].annotate(
        "truth",
        (truth.sigma_t, truth.albedo),
        xytext=(8, -12),
        textcoords="offset points",
        color=S2,
        fontsize=8,
        fontweight="bold",
    )
    fig.suptitle(
        "Residual surface; the outline marks parameters the data cannot separate",
        fontsize=10,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_residual_landscape.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, fn in (
        ("fig1_forward_model", fig_forward),
        ("fig2_degeneracy", fig_degeneracy),
        ("fig3_envelope", fig_envelope),
        ("fig4_calibration", fig_calibration),
        ("fig5_residual_landscape", fig_landscape),
    ):
        fn()
        print(f"  figures/{name}.png")


if __name__ == "__main__":
    main()
