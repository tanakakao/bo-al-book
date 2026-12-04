"""Plots for Part VI."""
import matplotlib.pyplot as plt
import numpy as np

from figures import BLUE, ORANGE, GREEN, INK
from multioutput import pathwise_spectra
from multioutput_experiments import (
    fidelity_design, fidelity_predictions, spectra, spectrum_fit, task_design, task_models
)

LABELS={"independent":"独立","separable":"分離","lmc":"LMC","grid":"波長相関あり",
        "high-only":"高のみ","ar-fixed":"固定係数","ar-learned":"推定係数","anchored-input":"忠実度入力"}
CASES={"icm":"分離可能","mismatch":"尺度で相関が変化","linked":"低と高が関連",
       "disconnected":"低と高が独立","spectra-full":"整列","spectra-random":"散在欠測","spectra-band":"帯域欠測"}
STYLES={"independent":(INK,":"),"separable":(ORANGE,"--"),"lmc":(GREEN,"-."),
        "high-only":(INK,":"),"ar-fixed":(ORANGE,"--"),"ar-learned":(BLUE,"-"),
        "anchored-input":(GREEN,"-.")}


def lmc_plot():
    dx=np.linspace(0, .55,160)
    k1=np.exp(-.5*(dx/.22)**2)
    k2=np.exp(-.5*(dx/.065)**2)
    fig, (a,b)=plt.subplots(1,2,figsize=(6.8,2.75),layout="constrained")
    a.plot(dx,.72*k1,color=BLUE,label="長い尺度の成分")
    a.plot(dx,-.13*k2,"--",color=ORANGE,label="短い尺度の成分")
    a.plot(dx,.72*k1-.13*k2,":",color=INK,label="交差共分散の和")
    b.plot(dx,.85*k1+.15*k2,color=BLUE,label="出力内")
    b.plot(dx,.72*k1-.13*k2,"--",color=ORANGE,label="出力間")
    for ax in (a,b):
        ax.set(xlabel="入力の距離 [無次元]",ylabel="共分散 [無次元]")
        ax.legend(frameon=False,fontsize=8)
    return fig


def task_plot(seed=624):
    fig, axes=plt.subplots(1,2,figsize=(6.8,2.73),layout="constrained",sharey=True)
    for ax,case in zip(axes,("icm","mismatch")):
        data,truth=task_design(seed,case)
        idx=data.target==1
        train=data.task==1
        ax.scatter(data.x[train,0],data.y[train],s=16,facecolors="none",edgecolors=INK,label="対象観測")
        for model,terms in task_models(case,truth).items():
            color,style=STYLES[model]
            ax.plot(data.z[idx,0],data.predict(terms).mean[idx],style,color=color,label=LABELS[model])
        ax.plot(data.z[idx,0],data.latent[idx],color=BLUE,alpha=.7,label="真値")
        ax.set(xlabel="工程条件 [無次元]",title=CASES[case])
    axes[0].set_ylabel("対象応答 [無次元]")
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=5,frameon=False,fontsize=8)
    return fig


def score_plot(rows,cases,models,scope):
    fig, axes=plt.subplots(1,2,figsize=(6.8,2.78),layout="constrained")
    for i,case in enumerate(cases):
        for j, model in enumerate(models):
            group=[r for r in rows if (r["case"],r["model"],r["scope"])==(case,model,scope)]
            if not group:
                continue
            for ax,key in zip(axes,("rmse","coverage")):
                scale=100 if key=="coverage" else 1
                a,b,c=scale*np.quantile([r[key] for r in group],[.25,.5,.75])
                ax.errorbar(j+(i-(len(cases)-1)/2)*.19,b,yerr=[[b-a],[c-b]],
                            fmt=("o","s","^")[i],color=(BLUE,ORANGE,GREEN)[i],capsize=3,
                            label=CASES[case] if model==models[0] else None)
    axes[0].set_ylabel("潜在真値に対するRMSE")
    axes[1].set(ylabel="点別95%観測区間の被覆率 [%]",ylim=(0,106))
    axes[1].axhline(95,color=INK,ls=":",lw=1.)
    for ax in axes:
        ax.set_xticks(np.arange(len(models)),[LABELS[m] for m in models],fontsize=8)
    axes[0].legend(frameon=False,fontsize=8)
    return fig


def spectra_plot(seed=624):
    data=spectra(seed)
    axis=data["wavelengths"]
    fig,(a,b)=plt.subplots(1,2,figsize=(6.8,2.8),layout="constrained")
    a.imshow(data["band"],aspect="auto",cmap="Blues",vmin=0,vmax=1,
             extent=(axis[0],axis[-1],data["x"][-1],data["x"][0]))
    a.axhline(data["query"],color="#FFB274",ls="--",lw=1.4)
    a.set(xlabel="波長 [nm]",ylabel="工程条件 [無次元]",title="観測されたセル（青）")
    fit=spectrum_fit(data,data["band"])
    draws=pathwise_spectra(data["k_x"],data["k_s"],data["band"],data["noise"],data["y"],
                          data["cross"],data["test_var"],5,10)
    radius=1.95996398454*np.sqrt(fit.latent_cov.diagonal())
    b.fill_between(axis,fit.mean-radius,fit.mean+radius,color=BLUE,alpha=.12,label="点別潜在95%区間")
    for i,draw in enumerate(draws):
        b.plot(axis,draw,color=BLUE,alpha=.30,lw=.8,label="同時事後標本" if not i else None)
    b.plot(axis,fit.mean,color=BLUE,label="事後平均")
    b.plot(axis,data["latent"],"--",color=ORANGE,label="潜在真値")
    b.set(xlabel="波長 [nm]",ylabel="合成強度 [無次元]")
    b.legend(frameon=False,fontsize=7)
    return fig


def fidelity_plot(seed=622):
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.85),layout="constrained",sharey=True)
    for ax,case in zip(axes,("linked","disconnected")):
        data=fidelity_design(seed,case)
        high=data.task==1
        ax.scatter(data.x[high,0],data.y[high],s=16,facecolors="none",edgecolors=INK,label="高の観測")
        ax.plot(data.z[:,0],data.latent,color=BLUE,lw=1.1,label="高の真値")
        for name, (fit,_,_) in fidelity_predictions(data).items():
            if name=="anchored-input":
                continue
            color,style=STYLES[name]
            if name=="ar-learned":
                color=GREEN
            ax.plot(data.z[:,0],fit.mean,style,color=color,label=LABELS[name])
        ax.set(xlabel="実験条件 [無次元]",title=CASES[case])
    axes[0].set_ylabel("高忠実度の応答 [無次元]")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=5,frameon=False,fontsize=7)
    return fig
