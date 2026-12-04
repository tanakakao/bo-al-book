"""Part II figures. Legends use line styles as well as color."""
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from figures import BLUE, ORANGE, GREEN, INK
from gp_basics import predict_gp, rbf
from kernel_experiments import (
    NOISE_SD, SETTINGS, component_example, local_length, make_case,
    cp_gate, middle_gate, series_models, zero,
)
from kernels import brownian, linear, matern, periodic, rational_quadratic, spectral_mixture


def gram_figure():
    x = np.linspace(0, 1, 9)[:, None]
    valid = rbf(x, x, .35, 1.)
    invalid = np.exp(-(x-x.T)**4)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6), layout="constrained")
    for ax, matrix, title in zip(axes, (valid, invalid), ("RBF", "4乗距離を使った例")):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        ax.set(xlabel="入力の番号", ylabel="入力の番号", title=title)
        fig.colorbar(image, ax=ax, shrink=.73)
    for label, matrix, marker, color in (("RBF", valid, "o", BLUE), ("4乗距離", invalid, "x", ORANGE)):
        axes[2].plot(np.arange(1, len(x)+1), np.linalg.eigvalsh(matrix), marker=marker,
                     color=color, linewidth=.9, label=label)
    axes[2].axhline(0, color=INK, linestyle=":")
    axes[2].set(xlabel="固有値の順序", ylabel="固有値", yscale="symlog", title="固有値")
    axes[2].legend(frameon=False, fontsize=8)
    return fig


def base_figure():
    evaluation = np.linspace(-1., 1., 220)[:, None]
    time = np.linspace(0, 1., 130)[:, None]
    alternatives = [
        ("Matérn 1/2", partial(matern, lengthscale=.22, nu=.5), BLUE, "-."),
        ("Matérn 3/2", partial(matern, lengthscale=.22), ORANGE, "--"),
        ("Matérn 5/2", partial(matern, lengthscale=.22, nu=2.5), GREEN, ":"),
        ("RBF", partial(rbf, lengthscale=.22, signal_sd=1.), INK, "-"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.75), layout="constrained")
    rng = np.random.default_rng(2026)
    for index,(label,kernel,color,style) in enumerate(alternatives):
        axes[0,0].plot(evaluation[:,0], kernel(evaluation, np.array([[0.]]))[:,0], style,
                       color=color, label=label)
        values = rng.multivariate_normal(zero(time), kernel(time,time), method="eigh")
        axes[0,1].plot(time[:,0], values + 3 * index, style, color=color)
    axes[0,0].set(xlabel="ラグ [無次元]", ylabel="相関")
    axes[0,0].legend(frameon=False,fontsize=8)
    axes[0,1].set(xlabel="入力 [無次元]", ylabel="事前軌跡（縦に移動）",
                  yticks=[0,3,6,9], yticklabels=[item[0] for item in alternatives])
    for scale, color, style in ((.11, BLUE,"-"), (.33, ORANGE,"--")):
        axes[1,0].plot(evaluation[:,0], rbf(evaluation,np.array([[0.]]),scale,1.)[:,0],
                       style, label=f"RBF 長さ尺度 {scale}",color=color)
    axes[1,0].plot(evaluation[:,0], rational_quadratic(evaluation,np.array([[0.]]),.22,alpha=.55)[:,0],
                   ":",label="Rational Quadratic",color=GREEN)
    axes[1,0].set(xlabel="ラグ [無次元]",ylabel="相関")
    axes[1,0].legend(frameon=False,fontsize=7)
    for tag,kernel,color,style in (("Brownian",brownian,BLUE,"-"),("Linear",linear,ORANGE,"--")):
        axes[1,1].plot(time[:,0],np.diag(kernel(time,time)),style,color=color,label=tag)
    axes[1,1].set(xlabel="入力 [無次元]",ylabel="事前分散")
    axes[1,1].legend(frameon=False,fontsize=8)
    return fig


def structure_figure():
    _, _, query, means, blocks, total = component_example()
    position = query[:,0]
    fig, ax = plt.subplots(1,2,figsize=(6.8,2.8),layout="constrained")
    for i,(label,color,style) in enumerate((("成分1",BLUE,"-"),("成分2",ORANGE,"--"))):
        width = 1.96*np.sqrt(np.maximum(np.diag(blocks[i,i]),0))
        ax[0].plot(position,means[i],style,color=color,label=label)
        ax[0].fill_between(position,means[i]-width,means[i]+width,color=color,alpha=.17)
    ax[0].plot(position,total.mean,":",color=INK,label="和の事後平均")
    ax[0].set(xlabel="第1入力 [無次元]",ylabel="潜在値 [無次元]")
    ax[0].legend(frameon=False,fontsize=8)
    ax[1].plot(position,np.diag(total.latent_cov),color=BLUE,label="交差共分散を含む和")
    diagonal_only=blocks[0,0]+blocks[1,1]
    ax[1].plot(position,np.diag(diagonal_only),"--",color=ORANGE,label="成分分散の単純和")
    ax[1].set(xlabel="第1入力 [無次元]",ylabel="和の事後分散")
    ax[1].legend(frameon=False,fontsize=8)
    return fig


def spectrum_figure():
    frequencies=np.linspace(-9,9,500)
    lags=np.linspace(0,3.2,400)[:,None]
    weights=[.72,.28]
    peaks=[2.4,5.]
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.85),layout="constrained")
    for scale, label, color, style in ((1., "狭い周波数帯",BLUE,"-"),(2.6,"広い周波数帯",ORANGE,"--")):
        sds=scale*np.array([.22,.31])
        spectrum=sum(w/2*(norm.pdf(frequencies,p,s)+norm.pdf(frequencies,-p,s))
                     for w,p,s in zip(weights,peaks,sds))
        ax[0].plot(frequencies,spectrum,style,color=color,label=label)
        ax[1].plot(lags[:,0],spectral_mixture(lags,np.array([[0.]]),weights,peaks,sds)[:,0],
                   style,color=color,label=label)
    ax[0].set(xlabel="周波数 [cycles / 入力単位]",ylabel="スペクトル密度")
    ax[1].set(xlabel="ラグ [入力単位]",ylabel="共分散")
    for item in ax:
        item.legend(frameon=False,fontsize=8)
    return fig


def alias_rff_figure(rows):
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.85),layout="constrained")
    regular=np.arange(9)*SETTINGS["alias_interval"]
    fine=np.linspace(0,1.5,350)
    ax[0].plot(fine,np.cos(2*np.pi*fine),color=BLUE,label="1 cycle / 単位")
    ax[0].plot(fine,np.cos(6*np.pi*fine),"--",color=ORANGE,label="3 cycles / 単位")
    ax[0].scatter(regular[:7],np.cos(2*np.pi*regular[:7]),facecolors="white",
                  edgecolors=INK,zorder=3,label="観測位置")
    ax[0].set(xlabel="入力 [単位]",ylabel="信号 [無次元]")
    ax[0].legend(frameon=False,fontsize=7)
    counts=SETTINGS["rff_features_pairs"]
    grouped=np.array([[r["relative_frobenius_error"] for r in rows if r["frequencies"]==n]
                      for n in counts])
    quantiles=np.quantile(grouped,[.25,.50,.75],axis=1)
    ax[1].fill_between(counts,quantiles[0],quantiles[2],color=BLUE,alpha=.2,label="第1〜第3四分位")
    ax[1].plot(counts,quantiles[1],marker="o",color=BLUE,label="中央値")
    ax[1].set(xlabel="周波数の本数",ylabel="Gram行列の相対誤差",xscale="log",yscale="log")
    ax[1].legend(frameon=False,fontsize=8)
    return fig


def prediction_figure(case_names, model_names, labels, seed=2026):
    fig,axes=plt.subplots(1,len(case_names),figsize=(6.9,2.85),sharey=True,layout="constrained")
    for ax,case,title in zip(np.atleast_1d(axes),case_names,labels):
        train,y,_,truth,models=make_case(case,seed)
        query=np.linspace(0,1.66,160)[:,None]
        x=query[:,0]
        ax.plot(x,truth(query),":",color=INK,alpha=.85,label="潜在真値")
        ax.scatter(train[:,0],y,marker="o",s=9,facecolor="white",edgecolor=INK,linewidth=.55,label="学習観測")
        ax.axvline(.94,color=INK,linestyle=":",alpha=.45)
        for name,color,style,label in model_names:
            kernel=models[name]
            prediction=predict_gp(train,y,query,kernel,zero, NOISE_SD**2,NOISE_SD**2)
            ax.plot(x,prediction.mean,style,color=color,linewidth=1.12,label=label)
            if color == BLUE:
                radius=1.96*np.sqrt(np.diag(prediction.observation_cov))
                ax.fill_between(x,prediction.mean-radius,prediction.mean+radius,color=BLUE,alpha=.12)
        ax.set(title=title,xlabel="入力 [無次元]",xlim=(0,1.66))
    axes[0].set_ylabel("出力 [無次元]")
    axes[0].legend(frameon=False,fontsize=6.8,loc="upper left")
    return fig


def local_figure():
    x=np.linspace(0,1,200)[:,None]
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.85),layout="constrained")
    ax[0].plot(x,cp_gate(x),color=BLUE,label="変化点ゲート")
    ax[0].plot(x,middle_gate(x),"--",color=ORANGE,label="変化区間ゲート")
    ax[0].plot(x,local_length(x),":",color=GREEN,label="局所長さ尺度")
    ax[0].set(xlabel="入力 [無次元]",ylabel="重み／長さ尺度（無次元例）")
    for origin,color,style in ((.30, BLUE, "-"),(.72, ORANGE,"--")):
        kernel=series_models()["gibbs"]
        ax[1].plot(x,kernel(x,np.array([[origin]]))[:,0],style,color=color,label=f"基準点 {origin:.2f}")
    ax[1].set(xlabel="評価入力 [無次元]",ylabel="Gibbs共分散")
    for item in ax:
        item.legend(frameon=False,fontsize=8)
    return fig
