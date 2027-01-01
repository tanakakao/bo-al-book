import numpy as np
import matplotlib.pyplot as plt
import torch
from robotorchan.models import SingleTaskGP

torch.set_default_dtype(torch.double)
torch.set_num_threads(1)
torch.manual_seed(61)
rng = np.random.default_rng(61)
teal, red, ink = "#007c80", "#d2592d", "#142e4a"
plt.rcParams.update({"axes.prop_cycle":plt.cycler(color=[teal,red,ink,"#8660ad"]),
                     "font.size":10, "axes.spines.top":False, "axes.spines.right":False})
from matplotlib import font_manager
for family in ("Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans"):
    if family in font_manager.fontManager.get_font_names():
        plt.rcParams["font.family"] = family
        break
fig, ax = plt.subplots(figsize=(7.4,2.65),layout="constrained")
ax.grid(alpha=.16)
ax.set_axisbelow(True)

def dist(a,b):
    return abs(a[:,None]-b[None,:])

def rbf(a,b,ell=.23):
    return np.exp(-.5*(dist(a,b)/ell)**2)

def posterior(x,y,g,kernel,noise_var):
    K = kernel(x,x)+noise_var*np.eye(len(x))
    L = kernel(g,x)
    return L@np.linalg.solve(K,y), kernel(g,g)-L@np.linalg.solve(K,L.T)

def fit(model):
    model.fit(optimizer_kwargs={"options":{"maxiter":35}})
    model.eval()
    return model
