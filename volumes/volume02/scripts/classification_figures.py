"""Figures for the classification and non-Gaussian observation chapters."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import log_ndtr, ndtr, softmax
from scipy.stats import multivariate_normal

from figures import BLUE, GREEN, ORANGE, INK
from classification_experiments import (
    THRESHOLDS, class_design, count_design, count_predictions, reliability, temperature,
)
from non_gaussian import binary_probability, gp_marginals, noisy_binary_probability, ordinal_probability, softmax_gp
from non_gaussian_reference import GRAM

NAMES={"gp-probit":"GP Probit","gp-logit":"GP Logit","gp-ovr":"GP OvR","gp-softmax":"GP Softmax",
       "forest":"森林","logistic":"ロジスティック","gp-ordinal":"順序GP","ordinal-logit":"順序Logit",
       "poisson-gp":"Poisson GP","nb-gp":"負の二項GP"}
CASES={"binary":"二値","rare":"少数陽性","nominal":"多クラス","ordinal":"順序",
       "overdispersed":"過分散生成","poisson":"Poisson生成"}
COLORS=(BLUE,ORANGE,GREEN,INK)


def posterior_contours(approximations,log_evidence):
    f=np.linspace(-4.8,4.8,200)
    a,b=np.meshgrid(f,f)
    points=np.stack([a,b],axis=-1)
    real=np.exp(multivariate_normal.logpdf(points,cov=GRAM)+log_ndtr(a)+log_ndtr(-b)-log_evidence)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.75),layout="constrained",sharey=True)
    levels=[.012,.045,.1]
    for ax,name in zip(axes,("Laplace","EP")):
        fitted=approximations[name]
        density=multivariate_normal.pdf(points,mean=fitted.mean,cov=fitted.covariance)
        ax.contour(a,b,real,levels=levels,colors=BLUE)
        ax.contour(a,b,density,levels=levels,colors=ORANGE,linestyles="--")
        ax.plot([],[],color=BLUE,label="求積で正規化した事後")
        ax.plot([],[],"--",color=ORANGE,label=name)
        ax.set(xlabel="潜在 $f_1$",title=name)
        ax.legend(frameon=False,fontsize=7)
    axes[0].set_ylabel("潜在 $f_2$")
    return fig


def binary_curve():
    x,y,*_=class_design(802,"binary")
    s=np.linspace(0,1,175)
    q=np.column_stack((s,np.full(len(s),.52)))
    m,v,_=gp_marginals(x,y,q,"probit")
    f=1.8*np.sin(2*np.pi*s)+1.3*np.cos(2*np.pi*.52)+.7*(s-.52)
    spread=1.96*np.sqrt(v)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained")
    axes[0].fill_between(s,m-spread,m+spread,color=BLUE,alpha=.17,label="点別潜在95%区間")
    axes[0].plot(s,m,color=BLUE,label="潜在事後平均")
    axes[1].plot(s,binary_probability(m,v),color=BLUE,label="潜在を積分")
    axes[1].plot(s,ndtr(m),"--",color=ORANGE,label="平均を代入")
    axes[1].plot(s,ndtr(f),":",color=INK,label="生成確率")
    axes[0].set_ylabel("潜在値")
    axes[1].set(ylim=(-.025,1.025),ylabel="陽性確率")
    for ax in axes:
        ax.set_xlabel("入力1 [無次元]")
        ax.legend(frameon=False,fontsize=7)
    return fig


def nominal_curve():
    x,y,*_=class_design(802,"nominal")
    s=np.linspace(0,1,140)
    q=np.column_stack([s,np.full(len(s),.52)])
    p,m,_,_=softmax_gp(x,y,q)
    plug=softmax(np.column_stack((m,np.zeros(len(s)))),axis=1)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained",sharey=True)
    for j,c in enumerate(COLORS[:3]):
        axes[0].plot(s,p[:,j],color=c,ls=("-","--",":")[j],label=f"クラス{j}")
        axes[1].plot(s,plug[:,j],color=c,ls=("-","--",":")[j])
    for ax,title in zip(axes,("予測分布を積分","潜在平均を代入")):
        ax.set(xlabel="入力1 [無次元]",ylim=(0,1),title=title)
    axes[0].set_ylabel("クラス確率")
    axes[0].legend(frameon=False,fontsize=7)
    return fig


def ordinal_curve():
    x,y,*_=class_design(802,"ordinal")
    s=np.linspace(0,1,160)
    q=np.column_stack((s,np.full(len(s),.52)))
    m,v,_=gp_marginals(x,y,q,"ordinal",thresholds=THRESHOLDS)
    prob=ordinal_probability(m,v,THRESHOLDS)
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.7),layout="constrained")
    for j,(c,style) in enumerate(zip(COLORS,("-","--",":","-."))):
        axes[0].plot(s,prob[:,j],color=c,ls=style,label=f"等級{j}")
    choices={"最頻":prob.argmax(1),"中央値":(prob.cumsum(1)<.5).sum(1)}
    for j,(name,value) in enumerate(choices.items()):
        axes[1].step(s,value,where="mid",color=COLORS[j],label=name,ls=("-","--")[j])
    axes[1].plot(s,prob@np.arange(4),":",color=GREEN,label="期待スコア")
    axes[0].set(ylabel="等級確率",ylim=(0,1))
    axes[1].set(ylabel="判定・期待値",yticks=np.arange(4),ylim=(-.15,3.15))
    for ax in axes:
        ax.set_xlabel("入力1 [無次元]")
        ax.legend(frameon=False,fontsize=7)
    return fig


def count_plot():
    data=count_design(803,"overdispersed")
    po=count_predictions(data,None)
    nb=count_predictions(data,2.)
    x=data[3][:,0]
    choice=np.abs(data[5]-1.65)<.49
    i=np.argsort(x[choice])
    axis=x[choice][i]
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.7),layout="constrained")
    for label,fit,color,style in (("Poisson GP",po,BLUE,"-"),("負の二項GP",nb,ORANGE,"--")):
        for panel,key in zip(axes,(0,1)):
            panel.plot(axis,fit[key][choice][i],style,marker=".",ms=3,color=color,label=label)
    axes[0].set_ylabel("件数の予測平均 [件]")
    axes[1].set_ylabel("件数の予測分散 [件の二乗]")
    for ax in axes:
        ax.set_xlabel("入力1 [無次元]")
    axes[1].legend(frameon=False,fontsize=7)
    return fig


def calibration_plot(probability_rows):
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained",sharey=True)
    for ax,case in zip(axes,("rare","nominal")):
        name="gp-probit" if case=="rare" else "gp-softmax"
        for cal,color,style,label in (("raw",BLUE,"o-","元の予測"),("temperature",ORANGE,"s--","温度校正")):
            p,y=probability_rows[case,name,cal]
            category=p.argmax(1)
            values=reliability(p.max(1),category==y)
            ax.plot([v[2] for v in values],[v[3] for v in values],style,color=color,label=label,ms=3)
        ax.plot([0,1],[0,1],":",color=INK,label="理想線")
        ax.set(xlim=(.25,1.015),ylim=(0,1.015),xlabel="最大クラス確率の平均",title=CASES[case])
    axes[0].set_ylabel("選択クラスの正解率")
    axes[1].legend(frameon=False,fontsize=7)
    return fig


def noise_plot():
    p=np.linspace(0,1,150)
    fig,ax=plt.subplots(figsize=(6.3,2.5),layout="constrained")
    ax.plot(p,p,":",color=INK,label="誤ラベルなし")
    ax.plot(p,noisy_binary_probability(p,.08,.24),color=BLUE,label="偽陽性8%・偽陰性24%")
    ax.plot(p,noisy_binary_probability(p,.2,.2),"--",color=ORANGE,label="両方20%")
    ax.set(xlabel="潜在の陽性確率",ylabel="記録ラベルの陽性確率",xlim=(0,1),ylim=(0,1))
    ax.legend(frameon=False,fontsize=8)
    return fig
