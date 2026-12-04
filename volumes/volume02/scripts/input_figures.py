"""Figures for Part V, generated directly from executed experiments."""
import matplotlib.pyplot as plt
import numpy as np

from figures import BLUE, GREEN, INK, ORANGE
from input_experiments import mixed_design, mixed_predictions, proxy_example
from structured_inputs import ilr


def mixed_plot():
    data = mixed_design(610)
    result = mixed_predictions(data)
    select = data[2][:, 2] == 1
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75), layout="constrained")
    for ax, name, other, title in zip(axes, ("mixed","integer-code"), ("mixed-relabel","integer-relabel"),
                                      ("Hammingカーネル", "連続値として扱うID")):
        ax.scatter(result[name].mean[select], result[other].mean[select], s=17, facecolors="none", edgecolors=BLUE)
        ax.plot([-1, 2], [-1, 2], ":", color=INK)
        ax.set(xlim=(-1,2), ylim=(-1,2), xlabel="変更前の予測平均 [無次元]", title=title)
    axes[0].set_ylabel("ラベル変更後の予測平均 [無次元]")
    return fig


def composition_plot():
    parts = np.array([[.50,.35,.15],[.12,.83,.05],[.20,.13,.67],[.01,.50,.49]])
    triangle = np.array([[0,0],[1,0],[.5,3**.5/2]])
    fig, (ax, plane) = plt.subplots(1, 2, figsize=(6.8,2.65), layout="constrained")
    ax.plot(*np.vstack([triangle,triangle[0]]).T, color=INK)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-.09,1.09)
    ax.set_ylim(-.12,1.01)
    for label, xy in zip(("A","B","C"), triangle):
        ax.annotate(label, xy, ha="center", va="top" if xy[1]==0 else "bottom")
    for axis, coordinates, color in ((ax,parts@triangle,BLUE),(plane,ilr(parts),ORANGE)):
        axis.scatter(*coordinates.T, color=color)
        for label, xy in enumerate(coordinates, 1):
            axis.annotate(str(label), xy, xytext=(5, 2), textcoords="offset points")
    plane.set(xlabel="ILR座標1 [無次元]", ylabel="ILR座標2 [無次元]", xlim=(-3.35,1.25))
    return fig


def distance_plot():
    rng = np.random.default_rng(116)
    dimensions = np.array([2,4,8,16,32,64,128,256])
    spread, correlation = [], []
    for d in dimensions:
        dist = ((rng.random((2500,d))-rng.random((2500,d)))**2).sum(axis=1)
        spread.append(dist.std()/dist.mean())
        correlation.append(np.median(np.exp(-dist/(2*.4**2))))
    fig, (a,b) = plt.subplots(1,2,figsize=(6.8,2.7),layout="constrained")
    a.plot(dimensions, spread, "o-", color=BLUE, label="シミュレーション")
    a.plot(dimensions, np.sqrt(7/(5*dimensions)), ":", color=INK, label="二乗距離の理論値")
    b.plot(dimensions, correlation, "s--", color=ORANGE)
    for ax in (a,b):
        ax.set(xscale="log", yscale="log", xlabel="次元")
    a.set_ylabel("二乗距離の変動係数")
    b.set_ylabel("RBF相関の中央値")
    a.legend(frameon=False,fontsize=8)
    return fig


def proxy_plot():
    x, q, _, pred = proxy_example()
    fig, (a,b) = plt.subplots(1,2,figsize=(6.8,2.7),layout="constrained")
    a.plot(*x.T, "o", ms=3,color=BLUE,label="学習域")
    a.plot(*q.T, "--",color=ORANGE,label="評価断面")
    a.set(xlabel="入力1 [無次元]",ylabel="入力2 [無次元]")
    for value, line, color, label in zip(pred,("-","--"),(BLUE,ORANGE),("第1軸を重視","第2軸を重視")):
        b.plot(q[:,0],value.mean,line,color=color,label=label)
    b.set(xlabel="評価断面の入力1 [無次元]", ylabel="予測平均 [無次元]")
    for ax in (a,b):
        ax.legend(frameon=False,fontsize=8)
    return fig


LABELS = {"full":"全入力","pca":"PCA","pls":"PLS","random":"ランダム","active":"勾配参照",
          "isotropic":"等方","ard":"ARD","additive":"加法","saas-map":"固定SAAS","ae":"AE","vae":"VAE"}


def performance_plot(rows, cases, methods, labels, unit):
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.75),layout="constrained")
    locations = np.arange(len(methods))
    for i,(case,label) in enumerate(zip(cases,labels)):
        groups = [[r for r in rows if r["case"]==case and r["method"]==m] for m in methods]
        for ax,key in zip(axes,("rmse","coverage")):
            lo, median, hi = np.array([np.quantile([r[key] for r in group],[.25,.5,.75]) for group in groups]).T
            scale = 100 if key=="coverage" else 1
            ax.errorbar(locations + (.16*(i-.5) if len(cases)>1 else 0), median*scale,
                        yerr=[(median-lo)*scale,(hi-median)*scale],fmt=("o","s")[i],
                        color=(BLUE,ORANGE)[i],capsize=3,label=label)
    axes[0].set_ylabel(f"予測RMSE [{unit}]")
    axes[1].set(ylim=(0,105),ylabel="観測の95%区間の被覆率 [%]")
    axes[1].axhline(95,color=INK,ls=":")
    for ax in axes:
        ax.set_xticks(locations,[LABELS[m] for m in methods],fontsize=8)
    if len(cases)>1:
        axes[0].legend(frameon=False,fontsize=8)
    return fig


def saas_plot(grid, rho):
    fig, axes = plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained")
    log_scale = np.log10(grid["rho"])
    for i,ax in enumerate(axes):
        ax.plot(log_scale,grid["weights"].sum(axis=1-i),"o-",ms=2,color=BLUE,label="格子積分の周辺")
        ax.axvline(np.log10(rho[i]),color=ORANGE,ls="--",label="大域尺度固定のMAP")
        ax.set(xlabel=f"軸{i+1}の逆二乗長さ尺度の常用対数",ylabel="格子上の事後確率")
    axes[0].legend(frameon=False,fontsize=8)
    return fig


def latent_plot(rows):
    fig, (a,b) = plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained")
    for i,(method, color) in enumerate(zip(("full","ae","vae"),(INK,BLUE,ORANGE))):
        subset = [r for r in rows if r["case"]=="latent" and r["method"]==method]
        if method!="full":
            a.scatter([r["reconstruction_rmse"] for r in subset],[r["rmse"] for r in subset],
                      color=color,facecolors="none",marker="o" if i==1 else "s",label=LABELS[method])
        b.plot([i]*len(subset),[100*r["coverage"] for r in subset],"o",mfc="none",color=color)
    a.set(xlabel="再構成RMSE [無次元]",ylabel="予測RMSE [無次元]")
    a.legend(frameon=False,fontsize=8)
    b.set(ylim=(0,105),ylabel="観測の95%区間の被覆率 [%]")
    b.set_xticks([0,1,2],["全入力","AE","VAE"])
    b.axhline(95,color=INK,ls=":")
    return fig
