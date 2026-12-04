"""Figures shared by the first six chapters and their notebooks."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from examples import (
    MATERIAL_NOISE_VAR, MATERIAL_X, MATERIAL_Y, SEED,
    constant_material_mean, linear_material_mean, material_kernel, material_truth,
)
from gp_basics import log_marginal_and_grad, predict_gp

ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "manuscript" / "chapters" / "figures"
BLUE = "#185987"
ORANGE = "#A94A17"
INK = "#182b39"
GREEN = "#18745E"


def configure():
    available = set(font_manager.fontManager.get_font_names())
    font = next((f for f in ("Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans") if f in available), None)
    if font is None:
        raise RuntimeError("Install Noto Sans CJK JP for Japanese plot labels.")
    mpl.rcParams.update({
        "font.family": font, "font.size": 10, "axes.grid": True, "grid.alpha": 0.22,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "text.color": INK, "axes.labelcolor": INK, "figure.dpi": 140,
        "pdf.fonttype": 3, "svg.fonttype": "path",
    })


def decision_figure():
    strengths = np.linspace(64, 88, 400)
    fig, ax = plt.subplots(figsize=(6.4, 2.65), layout="constrained")
    for sd, color, style in ((1.0, BLUE, "-"), (5.0, ORANGE, "--")):
        density = norm.pdf(strengths, 76, sd)
        ax.plot(strengths, density, color=color, linestyle=style, label=f"標準偏差 {sd:.0f} MPa")
        mask = strengths <= 74
        ax.fill_between(strengths[mask], density[mask], alpha=0.16, color=color)
    ax.axvline(74, color=INK, linestyle=":", label="合格基準 74 MPa")
    ax.set(xlabel="将来の測定強度 [MPa]", ylabel="確率密度 [1/MPa]")
    ax.legend(frameon=False)
    return fig


def conditioning_figure():
    grid = np.linspace(-3.4, 3.4, 280)
    observed_a = 1.0
    fig, (ax, density) = plt.subplots(1, 2, figsize=(6.7, 2.85), layout="constrained")
    angle = np.linspace(0, 2 * np.pi, 300)
    circle = np.stack((np.cos(angle), np.sin(angle)))
    for correlation, color, line in ((0.0, INK, ":"), (0.8, BLUE, "-"), (-0.8, ORANGE, "--")):
        lower = np.linalg.cholesky([[1, correlation], [correlation, 1]])
        ellipse = lower @ (2 * circle)
        ax.plot(*ellipse, color=color, linestyle=line, label=f"相関 {correlation:g}")
        density.plot(grid, norm.pdf(grid, correlation * observed_a, np.sqrt(1 - correlation**2)),
                     color=color, linestyle=line)
    ax.axvline(observed_a, color=GREEN, linestyle="-.", label="A = 1")
    ax.set(xlabel="変数 A [無次元]", ylabel="変数 B [無次元]", xlim=(-2.6, 2.6), ylim=(-2.6, 2.6))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    density.set(xlabel="変数 B [無次元]", ylabel="条件付き確率密度")
    return fig


def bayes_figure(posterior_mean, posterior_var):
    grid = np.linspace(65, 86, 350)
    fig, ax = plt.subplots(figsize=(6.4, 2.65), layout="constrained")
    ax.plot(grid, norm.pdf(grid, 75, 4), ":", color=INK, label="平均強度の事前")
    ax.plot(grid, norm.pdf(grid, posterior_mean, np.sqrt(posterior_var)), color=BLUE,
            label="平均強度の事後")
    ax.plot(grid, norm.pdf(grid, posterior_mean, np.sqrt(posterior_var + 4)), "--",
            color=ORANGE, label="次の測定の事後予測")
    ax.set(xlabel="強度 [MPa]", ylabel="確率密度 [1/MPa]")
    ax.legend(frameon=False)
    return fig


def material_figure():
    query = np.linspace(-0.32, 1.32, 215)[:, None]
    temperature = 140 + 40 * query[:, 0]
    fig, (bands, extrapolation) = plt.subplots(
        2, 1, figsize=(6.6, 5.15), sharex=True, layout="constrained"
    )
    prediction = predict_gp(
        MATERIAL_X, MATERIAL_Y, query, material_kernel, constant_material_mean,
        MATERIAL_NOISE_VAR, MATERIAL_NOISE_VAR,
    )
    for cov, color, label in (
        (prediction.observation_cov, "#AECBDD", "将来測定の95%予測区間"),
        (prediction.latent_cov, "#67A1BC", "潜在強度の95%信用区間"),
    ):
        radius = norm.ppf(0.975) * np.sqrt(np.diag(cov))
        bands.fill_between(temperature, prediction.mean - radius, prediction.mean + radius,
                           color=color, label=label)
    bands.plot(temperature, prediction.mean, color=BLUE, label="事後平均")
    physical = (query[:, 0] >= 0) & (query[:, 0] <= 1)
    bands.plot(temperature[physical], material_truth(query)[physical], ":", color=INK,
               label="合成の潜在真値")
    for fn, color, linestyle, label in (
        (constant_material_mean, BLUE, "-", "定数平均"),
        (linear_material_mean, ORANGE, "--", "線形平均"),
    ):
        result = predict_gp(
            MATERIAL_X, MATERIAL_Y, query, material_kernel, fn, MATERIAL_NOISE_VAR
        )
        extrapolation.plot(temperature, result.mean, linestyle, color=color, label=label)
        extrapolation.plot(temperature, fn(query), ":", color=color, alpha=0.75)
    for ax in (bands, extrapolation):
        ax.scatter(140 + 40 * MATERIAL_X[:, 0], MATERIAL_Y, marker="o",
                   facecolor="white", edgecolor=INK, zorder=6, label="観測")
        for boundary in (140, 180):
            ax.axvline(boundary, color=INK, alpha=0.45, linestyle="-.")
        ax.set_ylabel("強度 [MPa]")
        ax.legend(frameon=False, ncol=2, fontsize=8)
    extrapolation.set_xlabel("処理温度 [°C]")
    return fig


def joint_figure(prediction):
    rng = np.random.default_rng(SEED)
    samples = rng.multivariate_normal(prediction.mean, prediction.latent_cov, size=1800)
    independent = rng.multivariate_normal(
        prediction.mean, np.diag(np.diag(prediction.latent_cov)), size=1800
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharex=True, sharey=True, layout="constrained")
    for ax, values, title in zip(axes, (samples, independent), ("同時事後", "独立に近似")):
        ax.scatter(*values.T, s=5, color=BLUE, alpha=0.22, linewidths=0)
        ax.set(title=title, xlabel="候補1の潜在値 [無次元]")
    axes[0].set_ylabel("候補2の潜在値 [無次元]")
    return fig


def likelihood_figure():
    lengthscales = np.geomspace(0.025, 3, 65)
    noise_sds = np.geomspace(0.12, 15, 60)
    values = np.empty((len(noise_sds), len(lengthscales)))
    for i, noise_sd in enumerate(noise_sds):
        for j, lengthscale in enumerate(lengthscales):
            params = np.array([np.log(lengthscale), np.log(10), np.log(noise_sd), 72.5])
            values[i, j], _ = log_marginal_and_grad(params, MATERIAL_X, MATERIAL_Y)
    fig, ax = plt.subplots(figsize=(6.4, 3.45), layout="constrained")
    levels = np.linspace(-60, -20, 21)
    contour = ax.contourf(lengthscales, noise_sds, values, levels=levels, cmap="viridis", extend="both")
    ax.contour(lengthscales, noise_sds, values, levels=[-45, -35, -28, -23],
               colors="white", linewidths=0.5, alpha=0.65)
    fig.colorbar(contour, ax=ax, label="対数周辺尤度")
    ax.set(xscale="log", yscale="log", xlabel="長さ尺度 [正規化温度]",
           ylabel="観測ノイズの標準偏差 [MPa]")
    return fig


def prior_prediction_figure():
    x = np.linspace(0, 1, 110)[:, None]
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True, layout="constrained")
    from gp_basics import rbf

    for ax, ell, signal_sd in zip(axes, (0.05, 0.22), (18, 10)):
        cov = rbf(x, x, ell, signal_sd)
        paths = rng.multivariate_normal(constant_material_mean(x), cov, size=5, method="eigh")
        ax.plot(140 + 40 * x[:, 0], paths.T, linewidth=0.8)
        ax.set(xlabel="処理温度 [°C]", title=f"長さ尺度 {ell:g}、信号標準偏差 {signal_sd:g} MPa")
    axes[0].set_ylabel("事前の潜在強度 [MPa]")
    return fig


def stability_figure(rows):
    fig, (bias, residual) = plt.subplots(1, 2, figsize=(6.7, 2.95), layout="constrained")
    for dtype, color, marker in (("float64", BLUE, "o"), ("float32", ORANGE, "^")):
        selected = [row for row in rows if row["dtype"] == dtype and row["jitter"] > 0]
        passed = [row for row in selected if row["relative_solution_error"] is not None]
        rejected = [row for row in selected if row["relative_solution_error"] is None]
        bias.plot([row["jitter"] for row in passed],
                  [row["relative_solution_error"] for row in passed],
                  marker=marker, color=color, label=dtype)
        residual.plot([row["jitter"] for row in passed],
                      [row["original_relative_residual"] for row in passed],
                      marker=marker, color=color, label=dtype)
        if rejected:
            bias.scatter([row["jitter"] for row in rejected], [1.35] * len(rejected),
                         color=color, marker="x", zorder=5, label=f"{dtype} 分解失敗")
    bias.set(yscale="log", ylabel="解の相対誤差", ylim=(1e-8, 2.2))
    residual.set(yscale="log", ylabel="元の方程式の相対残差")
    for ax in (bias, residual):
        ax.set(xlabel="jitter [共分散と同じ単位]", xscale="log")
        ax.legend(frameon=False, fontsize=8)
    return fig


def save_figure(fig, stem):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf"):
        fig.savefig(FIGURE_DIR / f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)
