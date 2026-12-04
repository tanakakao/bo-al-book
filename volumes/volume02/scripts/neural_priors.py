"""ReLU NNGP/NTK and Bayesian linear models for the accompanying text."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import softmax


def relu_kernels(x, z, depth=2, bias_var=.10, weight_var=2.):
    """Independent hidden layers and unit-variance linear readout without bias."""
    if depth < 0 or x.shape[1] != z.shape[1]:
        raise ValueError("matching feature sizes and nonnegative depth required")
    d = x.shape[1]
    cross = x @ z.T / d
    vx = (x*x).sum(1)/d
    vz = (z*z).sum(1)/d
    hidden_tangent = np.zeros_like(cross)
    for _ in range(depth):
        pre = bias_var + weight_var*cross
        vx = bias_var + weight_var*vx
        vz = bias_var + weight_var*vz
        scale = np.sqrt(vx[:, None]*vz[None, :])
        rho = np.divide(pre, scale, out=np.zeros_like(pre), where=scale > 0)
        angle = np.arccos(np.clip(rho, -1., 1.))
        cross = scale*(np.sin(angle)+(np.pi-angle)*np.cos(angle))/(2*np.pi)
        hidden_tangent = (np.pi-angle)/(2*np.pi)*(pre+weight_var*hidden_tangent)
        vx, vz = .5*vx, .5*vz
    return cross, cross + hidden_tangent


def random_features(x, weights, bias, bias_var, weight_var):
    return np.maximum(np.einsum("swd,nd->swn", weights, x)*np.sqrt(weight_var/x.shape[1])
                      + np.sqrt(bias_var)*bias, 0.)


def relu_prior_samples(x, width, draws, seed, bias_var=.10, weight_var=2.):
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(draws,width,x.shape[1]))
    bias = rng.normal(size=(draws,width,1))
    readout = rng.normal(size=(draws,width))
    hidden = random_features(x, weights, bias, bias_var, weight_var)
    return np.einsum("sw,swn->sn", readout, hidden)/np.sqrt(width)


def finite_ntk_samples(x, width, draws, seed, bias_var=.10, weight_var=2.):
    rng = np.random.default_rng(seed)
    factor = np.sqrt(weight_var/x.shape[1])
    weights = rng.standard_normal((draws,width,x.shape[1]))
    bias = rng.standard_normal((draws,width,1))
    readout = rng.standard_normal((draws,width))
    relu = random_features(x, weights, bias, bias_var, weight_var)
    output_gram = np.einsum("swi,swj->ij",relu,relu)/(draws*width)
    gates = readout[:,:,None]*(relu>0)
    gate_gram = np.einsum("swi,swj->ij",gates,gates)/(draws*width)
    return output_gram + gate_gram*(bias_var + factor**2*(x@x.T))


def gram_posterior(gram, cross, query_diagonal, y, noise_sd):
    matrix = gram + (noise_sd**2+1e-9)*np.eye(len(y))
    factor = cho_factor(matrix, lower=True)
    mean = cross.T @ cho_solve(factor, y)
    projected = solve_triangular(factor[0], cross, lower=True)
    variance = query_diagonal - (projected**2).sum(0)
    if variance.min() < -1e-8:
        raise FloatingPointError("negative latent variance")
    return mean, np.maximum(variance, 0.)+noise_sd**2


def linear_features(x):
    return np.column_stack((np.ones(len(x)), 2*x-1))


def bayesian_linear(x, y, query, noise_sd, weight_sd=1.):
    design, targets = linear_features(x), linear_features(query)
    eye = np.eye(design.shape[1])
    precision = design.T@design/noise_sd**2 + eye/weight_sd**2
    factor = cho_factor(precision, lower=True)
    mean = cho_solve(factor, design.T@y/noise_sd**2)
    covariance = cho_solve(factor, eye)
    variance = np.einsum("ij,jk,ik->i", targets, covariance, targets)+noise_sd**2
    return targets@mean, variance, mean, covariance


def finite_bnn_predict(x, y, query, width, draws, noise_sd, seed):
    """Prior importance sampling of hidden weights, integrating readout analytically."""
    rng = np.random.default_rng(seed)
    points = np.vstack((x, query))
    weights = rng.normal(size=(draws,width,x.shape[1]))
    bias = rng.normal(size=(draws,width,1))
    phi = random_features(points, weights, bias, .10, 2.).transpose(0,2,1)/np.sqrt(width)
    means = np.empty((draws,len(query)))
    variances = np.empty_like(means)
    evidence = np.empty(draws)
    for i, feature in enumerate(phi):
        train, test = feature[:len(x)], feature[len(x):]
        covariance = train @ train.T + noise_sd**2*np.eye(len(x))
        lower = np.linalg.cholesky(covariance)
        projected = solve_triangular(lower, train@test.T, lower=True)
        whitened = solve_triangular(lower, y, lower=True)
        evidence[i] = -.5*(whitened@whitened + len(x)*np.log(2*np.pi))-np.log(lower.diagonal()).sum()
        means[i] = projected.T @ whitened
        variances[i] = (test**2).sum(1)-(projected**2).sum(0)+noise_sd**2
    probability = softmax(evidence)
    mean = probability @ means
    return mean, probability @ (variances+(means-mean)**2), 1./(probability@probability)
