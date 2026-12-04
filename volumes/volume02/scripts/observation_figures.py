"""Figures for the observation and uncertainty experiments."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

from figures import BLUE, GREEN, INK, ORANGE, configure, save_figure
from observation_uncertainty import extrapolation_example, heteroscedastic, robust, target


def band(ax, x, mean, variance, color, label):
    radius = norm.ppf(.95) * np.sqrt(variance)
    ax.fill_between(x, mean - radius, mean + radius, color=color, alpha=.17)
    ax.plot(x, mean, color=color, label=label)


def pair_axes():
    return plt.subplots(1, 2, figsize=(7, 2.9), layout="constrained")


def noise_figure():
    x, values, query, _, predictions = heteroscedastic(501, 5)
    p = predictions["known-variance"]
    fig, axes = pair_axes()
    for ax, cov, label in zip(axes, (p.latent_cov, p.observation_cov),
                              ("潜在関数の信用区間", "将来1回の観測区間")):
        band(ax, query, p.mean, cov.diagonal(), BLUE, "事後平均")
        ax.plot(query, target(query), ":", color=INK, label="潜在真値")
        ax.scatter(np.repeat(x, 5), values.ravel(), marker=".", color=ORANGE,
                   label="反復測定", s=13, alpha=.7)
        ax.set(xlabel="入力 [無次元]", title=label, ylim=(-1.9, 1.5))
    axes[0].set_ylabel("応答 [無次元]")
    axes[0].legend(frameon=False, fontsize=7)
    return fig


def robust_figure():
    x, y, dirty, query, norm_gp, mean, variance, _, _ = robust(501, .2)
    fig, axes = pair_axes()
    for ax, m, v, name, color in zip(axes, (norm_gp.mean, mean),
            (norm_gp.latent_cov.diagonal(), variance), ("正規尤度", "Student-t尤度"), (BLUE, GREEN)):
        band(ax, query, m, v, color, "潜在事後平均")
        ax.plot(query, target(query), ":", color=INK, label="潜在真値")
        ax.scatter(x[~dirty], y[~dirty], s=13, color=INK, label="通常観測")
        ax.scatter(x[dirty], y[dirty], color=ORANGE, marker="x", label="汚染成分")
        ax.set(xlabel="入力 [無次元]", title=name)
    bounds = [ax.get_ylim() for ax in axes]
    for ax in axes:
        ax.set_ylim(min(v[0] for v in bounds), max(v[1] for v in bounds))
    axes[0].set_ylabel("応答 [無次元]")
    axes[1].legend(frameon=False, fontsize=7)
    return fig


def input_figure(rows):
    fig, axes = pair_axes()
    correlations = sorted({r["corr"] for r in rows})
    fields = ("linear_exact_var", "linear_mc_var", "latent_var", "observation_var", "plugin_latent_var")
    summary = {k: [np.median([r[k] for r in rows if r["corr"] == rho])
                   for rho in correlations] for k in fields}
    a, b = axes
    a.plot(correlations, summary["linear_exact_var"], "--", color=INK, label="解析値")
    a.scatter(correlations, summary["linear_mc_var"], s=29, color=BLUE, label="MC")
    a.set(title="線形応答 $x_1-x_2$", ylabel="分散 [無次元²]")
    for label, key, fmt in (("入力固定の潜在分散", "plugin_latent_var", "s--"),
                            ("入力積分後の潜在分散", "latent_var", "o-"),
                            ("入力積分後の観測分散", "observation_var", "^:")):
        b.plot(correlations, summary[key], fmt, label=label, ms=4)
    b.set(title="非線形GP", ylabel="分散 [無次元²]")
    for ax in axes:
        ax.set(xlabel="入力の相関", xticks=correlations)
        ax.legend(frameon=False, fontsize=7)
    return fig


def extrapolation_figure():
    x, y, query, short, linear = extrapolation_example()
    fig, axes = pair_axes()
    for ax, p, name in zip(axes, (short, linear), ("RBF核", "線形核＋定数核")):
        band(ax, query, p.mean, p.latent_cov.diagonal(), BLUE, "潜在90%信用区間")
        ax.plot(query, target(query), ":", color=INK, label="潜在真値")
        ax.scatter(x, y, color=ORANGE, s=12, label="学習点")
        ax.axvline(x.max(), color=INK, ls="--", lw=.7)
        ax.set(xlabel="入力 [無次元]", title=name, ylim=(-6., 2.5))
    axes[0].set_ylabel("応答 [無次元]")
    axes[0].legend(frameon=False, fontsize=7)
    return fig


def calibration_figure(rows):
    fig, axes = pair_axes()
    methods = ("Gaussian", "split-absolute", "split-scaled")
    labels = ("正規区間", "絶対残差", "標準化残差")
    for ax, metric, label in zip(axes, ("coverage", "width"), ("被覆率", "観測区間幅 [無次元]")):
        for offset, domain, marker, color, legend in ((-.15, "same-domain", "o", BLUE, "同じ母集団"),
                                                      (.15, "shifted", "s", ORANGE, "分布シフト")):
            for j, method in enumerate(methods):
                values = [r[metric] for r in rows if r["domain"] == domain and r["method"] == method]
                lo, center, hi = np.quantile(values, [.25, .5, .75])
                ax.errorbar(j + offset, center, yerr=[[center-lo], [hi-center]],
                            fmt=marker, color=color, capsize=3, label=legend if not j else None)
        ax.set(ylabel=label, xticks=range(3), xticklabels=labels)
    axes[0].axhline(.9, color=INK, ls=":", label="名目90%")
    axes[0].set_ylim(0, 1.025)
    axes[0].legend(frameon=False, fontsize=7)
    return fig


def make_figures(input_rows, calibration_rows):
    configure()
    for stem, figure in (
        ("ch17_noise", noise_figure()), ("ch18_robust", robust_figure()),
        ("ch19_input", input_figure(input_rows)), ("ch20_extrapolation", extrapolation_figure()),
        ("ch21_calibration", calibration_figure(calibration_rows)),
    ):
        save_figure(figure, stem)
