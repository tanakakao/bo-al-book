"""Publishable diagnostics drawn from the matched Phase 11 experiments."""
import matplotlib.pyplot as plt
import numpy as np

from figures import BLUE,GREEN,INK,ORANGE,configure,save_figure
from phase11_data_cases import load_concrete
from phase11_decisions import E10,bo_design,bo_pick,gaussian_posterior

PALETTE=(BLUE,ORANGE,GREEN,"#74518b",INK)
LINES=("-","--","-.",":",(0,(3,1,1,1)))


def concrete_plot(data,preds):
    x,_,_=load_concrete(data)
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.85),layout="constrained")
    for ax,mode,title in zip(axes,("new-mix","late-age"),("未観測配合","材齢57日以上")):
        r=[r for r in preds if (r["case"],r["mode"],r["method"],r["calibration"],r["seed"])==
           ("concrete",mode,"matern","calibrated",1201)]
        y=np.array([p["y"] for p in r])
        mean=np.array([p["mean"] for p in r])
        late=x[[p["row"] for p in r],7]>56
        for target,color,marker,label in ((False,BLUE,"o","材齢56日以下"),(True,ORANGE,"s","材齢57日以上")):
            select=late==target
            if select.any():
                ax.scatter(y[select],mean[select],s=12,alpha=.70,c=color,marker=marker,label=label)
        ax.plot([0,90],[0,90],":",color=INK)
        ax.set(xlabel="測定強度 [MPa]",ylabel="予測平均 [MPa]",xlim=(0,90),ylim=(0,90),title=title)
    axes[0].legend(frameon=False,fontsize=7)
    return fig


def corn_plot(rows):
    fig,(a,b)=plt.subplots(1,2,figsize=(6.6,2.8),layout="constrained")
    methods={"ridge":"全波長Ridge","pca-ridge":"PCA＋Ridge","pls":"PLS"}
    for ax,field,ylabel in ((a,"rmse","RMSE [配布水分値の尺度]"),(b,"coverage90","90%観測区間の被覆率")):
        for i,(method,name) in enumerate(methods.items()):
            for off,domain,color,mark in ((-.16,"m5",BLUE,"o"),(.16,"mp6",ORANGE,"s")):
                r=next(r for r in rows if (r["case"],r["method"],r["domain"],r["calibration"])==
                       ("corn",method,domain,"calibrated"))
                low,mid,high=(r[f"{field}_{k}"] for k in ("q1","median","q3"))
                ax.errorbar(i+off,mid,[[mid-low],[high-mid]],color=color,fmt=mark,capsize=2,
                            label=domain.upper() if i==0 else None)
        ax.set(xticks=list(range(3)),xticklabels=list(methods.values()),ylabel=ylabel)
    b.axhline(.9,linestyle=":",color=INK,label="名目90%")
    b.set_ylim(0,1.035)
    a.legend(frameon=False,fontsize=8)
    return fig


def wine_plot(preds):
    fig,axes=plt.subplots(1,2,figsize=(6.55,2.95),layout="constrained")
    for ax,method,name in zip(axes,("ordinal-gp","softmax-gp"),("順序GP","Softmax GP")):
        selected=[r for r in preds if (r["case"],r["method"],r["calibration"],r["seed"])==
                  ("wine",method,"calibrated",1201)]
        y=np.array([r["y"]-3 for r in selected])
        p=np.array([[r[f"p{i}"] for i in range(3,9)] for r in selected])
        pred=p.argmax(1)
        matrix=np.zeros((6,6),dtype=int)
        np.add.at(matrix,(y,pred),1)
        mass=matrix.sum(axis=1)
        rate=matrix/np.maximum(mass[:,None],1)
        m=ax.imshow(rate,cmap="Blues",vmin=0,vmax=1)
        for i in range(6):
            for j in range(6):
                ax.text(j,i,str(matrix[i,j]),ha="center",va="center",fontsize=7,
                        color="white" if rate[i,j]>.58 else INK)
        ax.set(xticks=range(6),xticklabels=range(3,9),yticks=range(6),
               yticklabels=[f"{3+i} ({n})" for i,n in enumerate(mass)],
               title=name,xlabel="最大確率による予測等級",ylabel="実測等級（件数）")
        ax.grid(False)
    fig.colorbar(m,ax=axes,label="実測等級内の割合",shrink=.81)
    return fig


def bo_step_plot():
    x,y,truth,seen=bo_design(1701)
    choice,prior,_,_=bo_pick(x,y,seen,2,"rbf",601)
    updated=np.r_[seen,choice]
    after=gaussian_posterior(x[updated],y[updated],x,E10["bo_noise_sd"],length=.17)
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.72),sharey=True,layout="constrained")
    for ax,p,title,ids in zip(axes,(prior,after),("初期4点から候補を選ぶ","2点を観測して更新"),(seen,updated)):
        sd=np.sqrt(np.maximum(p.latent_cov.diagonal(),0.))
        ax.fill_between(x[:,0],p.mean-1.645*sd,p.mean+1.645*sd,color=BLUE,alpha=.18,label="潜在90%区間")
        ax.plot(x[:,0],truth,":",color=INK,label="合成真値")
        ax.plot(x[:,0],p.mean,color=BLUE,label="事後平均")
        ax.scatter(x[ids,0],y[ids],color=INK,s=14,label="既観測")
        for loc in x[choice,0]:
            ax.axvline(loc,color=ORANGE,ls="--",lw=1)
        ax.set(xlabel="条件 [無次元]",title=title)
    axes[0].set_ylabel("応答 [無次元]")
    axes[0].legend(frameon=False,fontsize=7)
    return fig


def bo_curves(rows):
    fig,ax=plt.subplots(figsize=(6.5,2.8),layout="constrained")
    options=(("rbf",1),("rbf",2),("matern",1),("matern",2),("random",2))
    for i,(name,q) in enumerate(options):
        group=[r for r in rows if (r["method"],r["q"])==(name,q)]
        x=[r["used"] for r in group]
        y=[r["best_sampled_regret_median"] for r in group]
        ax.plot(x,y,marker=("o" if q==1 else "s"),ls=LINES[i],color=PALETTE[i],
                lw=1.4,ms=4,label=f"{name}, q={q}")
    ax.set(xlabel="追加観測数 [件]",ylabel="単純リグレット [応答単位]",xticks=range(7))
    ax.legend(frameon=False,fontsize=8,ncol=2)
    return fig


def al_curves(rows,cases,spec):
    fig,axes=plt.subplots(1,len(cases),figsize=(6.75,2.8),layout="constrained")
    labels={"bald":"BALD","entropy":"エントロピー","random":"ランダム",
            "straddle":"Straddle","information":"情報量"}
    for ax,case,(title,field,unit) in zip(axes,cases,spec):
        methods=sorted({r["method"] for r in rows if r["case"]==case})
        for i,name in enumerate(methods):
            subset=[r for r in rows if (r["case"],r["method"])==(case,name)]
            x=[r["used"] for r in subset]
            middle=[r[field+"_median"] for r in subset]
            ax.plot(x,middle,color=PALETTE[i],ls=LINES[i],lw=1.6,label=labels[name])
        ax.set(title=title,xlabel="追加観測数 [件]",ylabel=unit,xticks=[0,2,4,6,8])
        ax.legend(frameon=False,fontsize=7)
    return fig


def make_figures(data,predictions,e09,bo,al):
    configure()
    figures=((concrete_plot(data,predictions),"ch46_concrete"),
             (corn_plot(e09),"ch46_corn"),(wine_plot(predictions),"ch46_wine"),
             (bo_step_plot(),"ch47_update"),(bo_curves(bo),"ch47_curves"),
             (al_curves(al,("binary","nominal","ordinal"),
                 (("二値","brier_sum","Brier"),("多クラス","brier_sum","Brier"),
                  ("順序","rps","RPS"))),"ch48_class"),
             (al_curves(al,("regression","level"),(("回帰","crps","CRPS"),
                 ("レベル集合","near_error","境界近傍の誤判定率"))),"ch48_continuous"))
    for fig,name in figures:
        save_figure(fig,name)
