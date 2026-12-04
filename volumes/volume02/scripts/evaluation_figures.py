"""Diagnostic graphics for the validation chapters."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from evaluation_experiments import (DESIGNS,LABELS,interval_examples,lengthscale_examples,
                                    lot_data,outer_folds)
from evaluation_scores import regression_values,reliability
from figures import BLUE, GREEN, INK, ORANGE, configure, save_figure


def pit_plot():
    y,examples=interval_examples()
    fig,axes=plt.subplots(1,3,figsize=(6.9,2.65),sharey=True,layout="constrained")
    for ax,(scale,mean,sd) in zip(axes,examples):
        values=regression_values(y,mean,sd)
        ax.hist(values["pit"],bins=np.linspace(0,1,11),density=True,
                color=BLUE,alpha=.70,edgecolor="white")
        ax.axhline(1,color=INK,ls="--",lw=1)
        ax.set(title=f"予測SD {scale}、被覆 {values['covered'].mean():.1%}",
               xlabel="PIT",xlim=(0,1))
    axes[0].set_ylabel("密度")
    return fig


def ranking_plot(y,p):
    fig,(a,b)=plt.subplots(1,2,figsize=(6.8,2.65),layout="constrained")
    fpr,tpr,_=roc_curve(y,p)
    precision,recall,_=precision_recall_curve(y,p)
    a.plot(fpr,tpr,color=BLUE,label="二値probit GP")
    a.plot([0,1],[0,1],":",color=INK,label="無作為の基準")
    b.step(recall,precision,where="post",color=BLUE,label="二値probit GP")
    b.axhline(y.mean(),ls=":",color=INK,label=f"陽性率 {y.mean():.1%}")
    a.set(title="ROC",xlabel="偽陽性率",ylabel="真陽性率")
    b.set(title="PR",xlabel="再現率",ylabel="適合率")
    for ax in (a,b):
        ax.set(xlim=(0,1),ylim=(0,1.02))
        ax.legend(frameon=False,fontsize=8)
    return fig


def calibration_plot(outputs):
    fig,axes=plt.subplots(1,2,figsize=(6.8,2.7),sharey=True,layout="constrained")
    for ax,(key,title) in zip(axes,(("positive","陽性の確率"),("top","最大確率の校正"))):
        ax.plot([0,1],[0,1],":",color=INK,lw=1, label="理想線")
        for state,color,marker in (("raw",BLUE,"o"),("temperature",ORANGE,"s")):
            y,p=outputs[state]
            rows=(reliability(p[:,1],y==1) if key=="positive"
                  else reliability(p.max(1),p.argmax(1)==y))
            _,count,scores,frequency=map(np.asarray,zip(*rows))
            ax.scatter(scores,frequency,s=12+2.2*np.sqrt(count),color=color,marker=marker,
                       alpha=.86,label=LABELS[state])
        ax.set(title=title,xlabel="ビンの予測確率平均",xlim=(0,1.02),ylim=(0,1.02))
    axes[0].set_ylabel("ビンの実測割合")
    axes[1].legend(frameon=False,fontsize=7)
    return fig


def split_plot(seed=1101):
    data=lot_data(seed)
    fig,axes=plt.subplots(3,1,figsize=(6.7,3.3),layout="constrained",sharex=True)
    paint=ListedColormap(["#e9ebed",BLUE,"#86aa9d","#de9d70"])
    lots=len(np.unique(data.group))
    for ax,mode in zip(axes,DESIGNS):
        fold=next(outer_folds(data.group,mode,seed))
        roles=np.zeros(len(data.group))
        for i,index in enumerate((fold.fit,fold.calibration,fold.test),1):
            roles[index]=i
        ax.imshow(roles.reshape(lots,-1).T,cmap=paint,vmin=0,vmax=3,aspect="auto",
                  interpolation="none",origin="lower",extent=(-.5,lots-.5,.5,8.5))
        ax.set(title=LABELS[mode],ylabel="反復",yticks=[1,8])
        ax.grid(False)
    axes[-1].set(xlabel="ロット番号（0始まり）",xticks=np.arange(0,lots,4))
    handles=[Patch(facecolor=paint.colors[i],edgecolor="none",label=tag)
             for i,tag in enumerate(("未使用・ギャップ","学習・内部調整","校正","最終評価"))]
    axes[0].legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.39),
                   ncol=4,frameon=False,fontsize=7)
    return fig


def paired_plot(pairs):
    fig,ax=plt.subplots(figsize=(6.5,2.65),layout="constrained")
    rng=np.random.default_rng(1210)
    for i,mode in enumerate(DESIGNS):
        values=np.array([r["lot_minus_rbf_rmse"] for r in pairs if r["mode"]==mode])
        ax.scatter(values,i+rng.uniform(-.12,.12,len(values)),color=BLUE,s=14,alpha=.6)
        ax.scatter(np.median(values),i,marker="D",color=ORANGE,s=44,zorder=4)
    ax.axvline(0,ls=":",color=INK)
    ax.set(yticks=range(3),yticklabels=[LABELS[s] for s in DESIGNS],
           xlabel="ロットGPのRMSE − RBF GPのRMSE [応答の単位]")
    ax.invert_yaxis()
    return fig


def lengthscale_plot():
    x,y,q,truth,fits=lengthscale_examples()
    fig,axes=plt.subplots(1,3,figsize=(6.9,2.8),sharey=True,layout="constrained")
    for ax,(ell,mean,sd) in zip(axes,fits):
        ax.fill_between(q[:,0],mean-1.645*sd,mean+1.645*sd,color=BLUE,alpha=.18)
        ax.plot(q[:,0],truth,":",color=INK,label="潜在真値")
        ax.plot(q[:,0],mean,color=BLUE,label="予測平均")
        ax.scatter(x[:,0],y,color=ORANGE,s=13,zorder=4,label="学習観測")
        ax.set(title=f"長さ尺度 {ell:g}",xlabel="入力 [無次元]")
    axes[0].set_ylabel("応答 [無次元]")
    axes[0].legend(frameon=False,fontsize=7,loc="lower left")
    return fig


def flow_plot():
    fig,ax=plt.subplots(figsize=(6.2,3.4),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.set_axis_off()
    nodes=[(.50,.89,.70,"予測対象と運用範囲を定義"),
           (.50,.70,.70,"同じ分割で基準モデルを評価"),
           (.50,.51,.70,"誤差・校正・計算予算を確認"),
           (.25,.25,.39,"条件を満たす\n基準モデルを採用"),
           (.75,.25,.39,"条件を満たさない\n原因を1つずつ検証")]
    for x,y,w,label in nodes:
        box=FancyBboxPatch((x-w/2,y-.065),w,.13,boxstyle="round,pad=.012",
                           facecolor="#eef4f6",edgecolor=BLUE,linewidth=.9)
        ax.add_patch(box)
        ax.text(x,y,label,ha="center",va="center",color=INK)
    for x,y,x2,y2 in ((.5,.81,.5,.775),(.5,.62,.5,.585),(.43,.435,.26,.32),(.57,.435,.74,.32)):
        ax.annotate("",xy=(x2,y2),xytext=(x,y),arrowprops={"arrowstyle":"->","color":INK})
    ax.text(.5,.06,"新しい独立評価で採否を確定",ha="center",va="center")
    return fig


def make_figures(pairs,outputs):
    configure()
    y,p=outputs["raw"]
    for figure,name in ((pit_plot(),"ch41_pit"),(ranking_plot(y,p[:,1]),"ch42_ranking"),
                        (calibration_plot(outputs),"ch42_reliability"),(split_plot(),"ch43_splits"),
                        (paired_plot(pairs),"ch44_pair"),(lengthscale_plot(),"ch44_length"),
                        (flow_plot(),"ch45_flow")):
        save_figure(figure,name)
