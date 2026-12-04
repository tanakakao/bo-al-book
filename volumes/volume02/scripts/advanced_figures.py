"""Geometric and probabilistic diagnostics used by Part VIII."""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from deep_surrogates import as_tensor, fit_deep_gp, fit_feature_gp
from figures import BLUE, INK, ORANGE, configure, save_figure
from neural_priors import relu_prior_samples, relu_kernels
from surrogate_comparison import NAMES, design, experiment_model, mixture_quantile, signal


def section_points():
    coords = np.linspace(0,1.35,150)
    return np.column_stack((coords,np.full(len(coords),.5)))


def feature_comparison():
    data = design(901,"warp",24)
    query = section_points()
    fits = tuple(fit_feature_gp(data.train,data.y,query,.12,method,100,901)
                 for method in ("rbf-gp","dkl"))
    return query,fits


def geometry_plot(query,fits):
    x = query[:,0]
    fig,axes = plt.subplots(1,2,figsize=(6.6,3.),layout="constrained")
    for ax,fit,label in zip(axes,fits,("元の入力でのRBF","学習特徴上のRBF")):
        q = as_tensor(query)
        gram = fit[2].kernel(q,q).detach().numpy()
        corr = gram/np.sqrt(gram.diagonal()[:,None]*gram.diagonal()[None,:])
        mesh = ax.imshow(corr,cmap="cividis",origin="lower",
                         extent=[x[0],x[-1],x[0],x[-1]],vmin=0,vmax=1,interpolation="nearest")
        ax.set(xlabel="入力1 [無次元]",ylabel="比較先の入力1 [無次元]",title=label)
    fig.colorbar(mesh,ax=axes,label="固定パラメータでの事前相関",shrink=.85)
    return fig


def feature_plot(query,fits):
    x = query[:,0]
    fig,axes = plt.subplots(1,2,figsize=(6.7,2.6),layout="constrained",sharey=True)
    for ax,fit,label in zip(axes,fits,("RBF GP","DKL")):
        p = fit[0]
        ax.fill_between(x,mixture_quantile(p,.05),mixture_quantile(p,.95),
                        color=BLUE,alpha=.18,label="将来観測の90%区間")
        ax.plot(x,p.mean,color=BLUE,label="予測平均")
        ax.plot(x,signal(query,"warp"),":",color=INK,label="合成真値")
        ax.axvline(1,color=ORANGE,ls="--",lw=.9)
        ax.set(title=label,xlabel="入力1 [無次元]")
    axes[0].set_ylabel("応答 [無次元]")
    axes[0].legend(frameon=False,fontsize=7)
    return fig


def mixture_plot(pred,query):
    idx = int(pred.means.var(axis=0).argmax())
    m = pred.means[:,idx]
    sd = np.sqrt(pred.variances[:,idx])
    support = np.linspace((m-4*sd).min(),(m+4*sd).max(),320)
    components = norm.pdf(support[:,None],m,sd)
    matched = norm.pdf(support,pred.mean[idx],np.sqrt(pred.variance[idx]))
    fig,ax = plt.subplots(figsize=(6.35,2.62),layout="constrained")
    for i in range(0,len(m),max(1,len(m)//12)):
        ax.plot(support,components[:,i],color=BLUE,alpha=.14,lw=.8)
    ax.plot(support,components.mean(1),color=BLUE,lw=1.65,label="成分密度の平均")
    ax.plot(support,matched,"--",color=ORANGE,label="平均・分散を合わせた正規")
    ax.set(xlabel="将来観測 [無次元]",ylabel="確率密度",
           title=f"入力1 = {query[idx,0]:.2f}、入力2 = {query[idx,1]:.2f}")
    ax.legend(frameon=False,fontsize=8)
    return fig


def width_plot():
    x = np.array([[.60,-.75],[-.4,.8],[.5,.4],[-.5,-.3]])
    expected = relu_kernels(x,x,1)[0]
    fig,(a,b) = plt.subplots(1,2,figsize=(6.7,2.65),layout="constrained")
    for width,color,style in ((4,BLUE,"-"),(192,ORANGE,"--")):
        vals = relu_prior_samples(x,width,10000,530+width)[:,0]
        a.hist(vals,bins=56,density=True,histtype="step",color=color,ls=style,label=f"有限幅 {width}")
    xx = np.linspace(-3,3,200)*np.sqrt(expected[0,0])
    a.plot(xx,norm.pdf(xx,scale=np.sqrt(expected[0,0])),":",color=INK,label="NNGP")
    a.set(xlabel="関数値 [無次元]",ylabel="確率密度")
    a.legend(frameon=False,fontsize=7)
    widths = np.array([4,12,48,192])
    estimates = []
    for width in widths:
        s = relu_prior_samples(x,int(width),10000,667+width)[:,0]
        centered = s-s.mean()
        estimates.append(np.mean(centered**4)/np.mean(centered**2)**2-3)
    b.plot(widths,15/widths,":",color=INK,label="理論値 15 / 幅")
    b.plot(widths,estimates,"o-",color=BLUE,label="標本推定")
    b.set(xscale="log",xlabel="隠れ層の幅 [ユニット]",ylabel="超過尖度")
    b.legend(frameon=False,fontsize=7)
    return fig


def coverage_plot(rows):
    methods = ("rbf-gp","dkl","deep-gp","nngp","forest","boost-quantile")
    fig,axes = plt.subplots(1,2,figsize=(6.65,3.0),layout="constrained",sharey=True)
    for ax,zone,title in zip(axes,("in_range","outside"),("学習設計範囲内","入力1が学習設計範囲外")):
        for i,method in enumerate(methods):
            values = [r["coverage90"] for r in rows if
                      (r["case"],r["n"],r["method"],r["zone"])==("warp",24,method,zone)]
            ax.scatter(values,np.full(len(values),i),s=24,alpha=.37,c=BLUE)
            ax.scatter(np.median(values),i,s=33,marker="D",c=ORANGE)
        ax.axvline(.9,ls=":",color=INK,lw=1.)
        ax.set(xlim=(0,1.02),xlabel="将来観測90%区間の被覆率",title=title)
    axes[0].set_yticks(np.arange(len(methods)),[NAMES[k] for k in methods])
    axes[0].invert_yaxis()
    return fig


def interval_plot():
    data = design(902,"threshold",24)
    q = section_points()
    a = q[:,0]
    fig,axes = plt.subplots(1,2,figsize=(6.6,2.7),layout="constrained",sharey=True)
    for ax,method in zip(axes,("forest","boost-quantile")):
        _,center,lo,hi,extra = experiment_model(data,q,method,902)
        ax.fill_between(a,lo,hi,color=BLUE,alpha=.18,label="将来観測の90%区間")
        ax.plot(a,center,color=BLUE,label="中心予測")
        if "raw_lower" in extra:
            for endpoint in (extra["raw_lower"],extra["raw_upper"]):
                ax.plot(a,endpoint,color=ORANGE,ls="--",lw=.9)
        ax.plot(a,signal(q,"threshold"),":",color=INK,label="合成真値")
        ax.axvline(1,color=INK,ls="--",lw=.7)
        ax.set(xlabel="入力1 [無次元]",title=NAMES[method])
    axes[0].set_ylabel("応答 [無次元]")
    axes[0].legend(frameon=False,fontsize=7)
    return fig


def make_figures(rows):
    configure()
    q,fits = feature_comparison()
    data = design(901,"warp",24)
    deep = fit_deep_gp(data.train,data.y,q,.12,115,901,12,96)[0]
    products = ((geometry_plot(q,fits),"ch37_geometry"),(feature_plot(q,fits),"ch37_prediction"),
                (mixture_plot(deep,q),"ch38_mixture"),(width_plot(),"ch39_width"),
                (interval_plot(),"ch40_intervals"),(coverage_plot(rows),"ch40_coverage"))
    for figure,name in products:
        save_figure(figure,name)
