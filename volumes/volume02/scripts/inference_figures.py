"""Figures illustrating learning and approximation in Part III."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from figures import BLUE, GREEN, INK, ORANGE
from inference_experiments import run_predictor, sparse_design


def optimization_figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), layout="constrained", sharey=True)
    for ax, start in zip(axes, (2, 4)):
        for row in rows:
            if row["start"] != start:
                continue
            adam = row["method"] == "Adam"
            values = np.minimum.accumulate(row["trajectory"])
            ax.plot(np.arange(1, len(values) + 1), values, "--" if adam else "-",
                    color=ORANGE if adam else BLUE, label=row["method"])
        ax.set(xscale="log", xlabel="目的・勾配の評価回数", title=f"初期値 {start}")
    axes[0].set_ylabel("最良の負対数周辺尤度")
    axes[0].legend(frameon=False)
    return fig


def mcmc_figure(grid, weights, chains):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.85), layout="constrained")
    shown = min(400, chains.shape[1])
    for chain, color, style in zip(chains, (BLUE, ORANGE, GREEN, INK), ("-", "--", ":", "-.")):
        axes[0].plot(np.arange(1, shown + 1), chain[:shown], color=color, linestyle=style, alpha=.75, lw=.8)
    axes[0].set(xlabel="保存した反復", ylabel="対数長さ尺度")
    axes[1].hist(chains.ravel(), bins=32, density=True, color=BLUE, alpha=.30, label="4チェーン")
    display = (grid >= -4.2) & (grid <= -.25)
    density = weights / (grid[1] - grid[0])
    axes[1].plot(grid[display], density[display], "--", color=INK, label="格子求積")
    axes[1].set(xlabel="対数長さ尺度", ylabel="密度", xlim=(-4.3, -.2))
    axes[1].legend(frameon=False)
    return fig


def vi_figure():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75), layout="constrained")
    angle = np.linspace(0, 2 * np.pi, 300)
    circle = np.stack((np.cos(angle), np.sin(angle)))
    true_covariance = np.array([[1., .9], [.9, 1.]])
    for label, covariance, color, style in (
        ("目標のガウス", true_covariance, BLUE, "-"),
        ("平均場ガウス", .19 * np.eye(2), ORANGE, "--"),
    ):
        x, y = (np.linalg.cholesky(covariance) @ (2 * circle))
        axes[0].plot(x, y, style, color=color, label=label)
        axes[1].plot(np.linspace(-3, 3, 200),
                    norm.pdf(np.linspace(-3, 3, 200), 0, np.sqrt(covariance[0, 0])),
                    style, color=color, label=label)
    axes[0].set(xlabel="潜在変数1 [無次元]", ylabel="潜在変数2 [無次元]", title="二次形式が等しい輪郭")
    axes[0].set_aspect("equal")
    axes[1].set(xlabel="潜在変数1 [無次元]", ylabel="周辺密度", title="同じ方向の周辺分布")
    axes[1].legend(frameon=False, fontsize=8)
    return fig


def sparse_figure():
    data = sparse_design(256, 2040)
    x, y, query, truth, _ = data
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.03), layout="constrained", sharey=True)
    exact = run_predictor(data, "exact")
    for ax, count in zip(axes, (12, 48)):
        sparse = run_predictor(data, "vfe", count)
        ax.scatter(x[:, 0], y, s=5, facecolors="white", edgecolors="#8296a0", lw=.4, label="観測")
        ax.plot(query[:, 0], truth, ":", color=INK, lw=.8, label="潜在真値")
        ax.plot(query[:, 0], exact[0], color=BLUE, lw=1.15, label="厳密GP")
        margin = norm.ppf(.975) * np.sqrt(sparse[1])
        ax.fill_between(query[:, 0], sparse[0] - margin, sparse[0] + margin,
                        alpha=.14, color=ORANGE, label="VFEの潜在95%区間")
        ax.plot(query[:, 0], sparse[0], "--", color=ORANGE, lw=1.15, label="VFE")
        ax.plot(np.linspace(0, 1, count), np.full(count, -1.16), "|", color=INK, label="誘導入力")
        ax.set(xlabel="入力 [無次元]", title=f"誘導点 {count}", ylim=(-1.24, 1.18))
    axes[0].set_ylabel("応答 [無次元]")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def svgp_figure(data, trace, collapsed):
    _, _, query, truth, _ = data
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.03), layout="constrained")
    axes[0].plot(*trace["elbo_per_observation"].T, marker="o", ms=2.8, color=BLUE, label="SVGPの軌跡")
    axes[0].axhline(collapsed["elbo_per_observation"], color=INK, ls=":", label="固定設定の解析解")
    axes[0].set(xlabel="エポック", ylabel="全データELBO / 件数")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(query[:, 0], truth, ":", color=INK, label="潜在真値")
    axes[1].plot(query[:, 0], collapsed["mean"], color=BLUE, label="解析解")
    margin = norm.ppf(.975) * np.sqrt(trace["latent_var"])
    axes[1].fill_between(query[:, 0], trace["mean"] - margin, trace["mean"] + margin,
                         alpha=.14, color=ORANGE, label="SVGPの潜在95%区間")
    axes[1].plot(query[:, 0], trace["mean"], "--", color=ORANGE, label="ミニバッチSVGP")
    axes[1].set(xlabel="入力 [無次元]", ylabel="応答 [無次元]")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    return fig


def scaling_figure(summary):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), layout="constrained")
    schemes = (("exact", 0, BLUE, "o", "厳密GP"), ("vfe", 12, ORANGE, "^", "VFE m=12"),
               ("vfe", 48, GREEN, "s", "VFE m=48"))
    for model, count, color, marker, label in schemes:
        rows = [r for r in summary if (r["method"], r["m"]) == (model, count) and r["success"]]
        size = np.array([r["n"] for r in rows])
        axes[0].plot(size, [r["wall_ms_median"] for r in rows], marker=marker, color=color, label=label)
        axes[0].fill_between(size, [r["wall_ms_q1"] for r in rows], [r["wall_ms_q3"] for r in rows],
                             color=color, alpha=.14)
        if model != "exact":
            axes[1].plot(size, [r["rmse_mean_vs_exact_median"] for r in rows],
                         marker=marker, color=color, label=label)
    axes[0].set(xlabel="学習件数", ylabel="構築・予測の時間 [ms]", yscale="log")
    axes[1].set(xlabel="学習件数", ylabel="厳密GPとの予測平均RMSE", yscale="log")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    return fig


def structured_figure(stats):
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.65), layout="constrained")
    cg, ski = stats["cg"], stats["ski"]
    for row, color, pattern in zip(cg, (BLUE, ORANGE), ("", "//")):
        ax[0].bar(row["method"], row["iterations"], color=color, edgecolor=INK, hatch=pattern, width=.5)
    ax[0].set(ylabel="同じ相対許容値に達する反復数")
    ax[1].plot([r["grid"] for r in ski], [r["relative_gram_error"] for r in ski],
               color=BLUE, marker="o", label="線形補間")
    ax[1].set(xscale="log", yscale="log", xlabel="SKIの格子点数", ylabel="共分散行列の相対誤差")
    ax[1].legend(frameon=False, fontsize=8)
    return fig


def lanczos_figure(stats):
    fig, ax = plt.subplots(figsize=(6.6, 2.65), layout="constrained")
    rows = stats["slq"]
    levels = [r["steps"] for r in rows]
    ax.plot(levels, [r["abs_quadrature_error"] for r in rows], marker="o", color=BLUE,
            label="同じ探査ベクトルに対する求積誤差")
    ax.plot(levels, [r["abs_total_error"] for r in rows], marker="^", ls="--", color=ORANGE,
            label="厳密な対数行列式との差")
    ax.set(yscale="log", xlabel="Lanczos反復の上限", ylabel="絶対誤差", xticks=levels)
    ax.legend(frameon=False, fontsize=8)
    return fig
