"""Point, distribution, reliability, and decision scores used in Part IX."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def gaussian_crps(y, mean, sd):
    sd = np.asarray(sd)
    if not np.all(sd > 0):
        raise ValueError("predictive standard deviations must be positive")
    z = (np.asarray(y)-mean)/sd
    return sd*(z*(2*ndtr(z)-1)+2*norm.pdf(z)-1/np.sqrt(np.pi))


def regression_values(y, mean, sd, level=.90):
    y,mean,sd = map(np.asarray,(y,mean,sd))
    if y.ndim != 1 or y.shape != mean.shape or y.shape != sd.shape or y.size == 0:
        raise ValueError("matching nonempty point vectors are required")
    if not all(np.isfinite(a).all() for a in (y,mean,sd)) or (sd <= 0).any():
        raise ValueError("finite observations, means and positive predictive SDs required")
    z = (y-mean)/sd
    radius = norm.ppf((1+level)/2)*sd
    return {"error":y-mean,
            "nlpd":.5*z*z+np.log(sd)+.5*np.log(2*np.pi),
            "crps":gaussian_crps(y,mean,sd),
            "pit":ndtr(z),"covered":abs(y-mean)<=radius,"width":2*radius}


def regression_summary(y, mean, sd):
    r = regression_values(y,mean,sd,.90)
    variance = float(np.var(y))
    mse = float(np.mean(r["error"]**2))
    return {"rmse":np.sqrt(mse),"mae":np.abs(r["error"]).mean(),
            "r2":1.-mse/variance if variance>0 else None,
            "nlpd":r["nlpd"].mean(),"crps":r["crps"].mean(),
            "coverage90":r["covered"].mean(),"width90":r["width"].mean()}


def reliability(probability, occurred, bins=10):
    p,event = np.asarray(probability),np.asarray(occurred)
    if p.shape != event.shape or p.ndim != 1 or len(p)==0 or bins<1:
        raise ValueError("a probability and outcome vector must have the same length")
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("invalid probability")
    index=np.minimum((p*bins).astype(int),bins-1)
    rows=[]
    for b in range(bins):
        select=index==b
        if select.any():
            rows.append((b,int(select.sum()),float(p[select].mean()),float(event[select].mean())))
    return rows


def ece(rows):
    return sum(n*abs(score-rate) for _,n,score,rate in rows)/sum(n for _,n,_,_ in rows)


def classification_summary(y, probability, ordered=False):
    y,p=np.asarray(y),np.asarray(probability)
    if y.ndim!=1 or p.ndim!=2 or p.shape[0]!=len(y) or not len(y) or p.shape[1]<2:
        raise ValueError("expected an N by C probability matrix and N targets")
    c=p.shape[1]
    if not np.issubdtype(y.dtype,np.integer) or ((y<0)|(y>=c)).any():
        raise ValueError("labels must be in probability column order")
    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1.,rtol=0.,atol=1e-10):
        raise ValueError("probability rows must sum to one")
    labels=np.arange(c)
    onehot=y[:,None]==labels
    prediction=p.argmax(1)
    chosen=p[np.arange(len(y)),y]
    # The logarithmic score is infinite for zero mass assigned to the observed class.
    with np.errstate(divide="ignore"):
        logloss=float(-np.log(chosen).mean())
    ranks=[]
    for k in range(c):
        truth=onehot[:,k]
        if truth.any() and not truth.all():
            ranks.append((roc_auc_score(truth,p[:,k]),average_precision_score(truth,p[:,k])))
    result={"accuracy":np.mean(prediction==y),
            "macro_f1":f1_score(y,prediction,labels=labels,average="macro",zero_division=0),
            "logloss":logloss,"brier_sum":np.mean(np.sum((p-onehot)**2,axis=1)),
            "top_ece":ece(reliability(p.max(1),prediction==y)),
            "ranking_classes":len(ranks),
            "roc_auc":float(np.mean([r[0] for r in ranks])) if ranks else None,
            "ap":float(np.mean([r[1] for r in ranks])) if ranks else None}
    if ordered:
        errors=p.cumsum(1)[:,:-1]-onehot.cumsum(1)[:,:-1]
        result["rps"]=float(np.mean(errors**2))
    if c==2 and ranks:
        positive=onehot[:,1]
        result.update(positive_rate=float(positive.mean()),
                      positive_ece=ece(reliability(p[:,1],positive)),
                      positive_ap=average_precision_score(positive,p[:,1]),
                      positive_auc=roc_auc_score(positive,p[:,1]))
    return result


def decision_cost(y, p, threshold, false_positive=1., false_negative=5.):
    y=np.asarray(y)
    action=np.asarray(p)>=threshold
    return np.mean(false_positive*(action&(y==0))+false_negative*(~action&(y==1)))


def choose_threshold(y,p,grid,false_positive=1.,false_negative=5.):
    grid=np.asarray(grid)
    risks=[decision_cost(y,p,t,false_positive,false_negative) for t in grid]
    return float(grid[np.argmin(risks)])
