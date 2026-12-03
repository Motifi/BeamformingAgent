"""Causal calibration of a training posterior using eight within-window four-port errors."""
import numpy as np

from .predict_doppler import predict
from .v3_direction import aligned


CONFIG = ("multiscale", 2., 1e-5)
METHODS = {"scale25": (.25, False), "shape25": (.25, True), "shape50": (.50, True)}


def historical_errors(history, point):
    """Predict each of the last eight known snapshots strictly from its earlier prefix."""
    if history.shape[1:] != (24, 8, 8, 4) or point.shape != history[:, 0].shape:
        raise ValueError("Expected K24 complete complex rows and a predicted next-frame row")
    errors = []
    for j in range(16, 24):
        predicted = predict(history[:, :j], CONFIG)
        error = aligned(history[:, j], predicted) - predicted
        phase = np.angle((predicted.conj() * point).sum(-1))
        errors.append(error * np.exp(1j * phase)[..., None])
    return np.stack(errors, axis=1)


def matrix_root(a, inverse=False):
    val, vec = np.linalg.eigh(a)
    val = np.maximum(val, 1e-18)
    power = -0.5 if inverse else 0.5
    return (vec * val[..., None, :]**power) @ vec.conj().swapaxes(-1, -2)


def calibrated(innovations, local_errors):
    """Row-covariance recoloring preserves the joint scenario labels and sample mean."""
    mean = innovations.mean(1, keepdims=True)
    centered = innovations - mean
    prior = np.einsum("bsrti,bsrtj->brtij", centered.conj(), centered, optimize=True)/centered.shape[1]
    weights = 2.**(np.arange(-7, 1)/3.)
    weights /= weights.sum()
    # Second moment about the point predictor includes repeatable forecast errors in uncertainty.
    local = np.einsum("s,bsrti,bsrtj->brtij", weights, local_errors.conj(), local_errors, optimize=True)
    prior_trace = prior.trace(axis1=-2, axis2=-1).real
    local_trace = local.trace(axis1=-2, axis2=-1).real
    safe = np.maximum(prior_trace, 1e-18)
    ratio = (local_trace/safe).clip(.25, 4.)
    floor = .0001*np.eye(4)
    normalized = prior/safe[..., None, None]
    local_shape = local/np.maximum(local_trace, 1e-18)[..., None, None]
    # Work in trace-normalized coordinates so bright links cannot set the regularizer of dark links.
    inv = matrix_root(normalized + floor, inverse=True)
    proposals = {}
    for label, (alpha, reshape) in METHODS.items():
        if reshape:
            target = (1-alpha)*normalized + alpha*ratio[...,None,None]*local_shape
            valid = (prior_trace > 1e-18) & (local_trace > 1e-18)
            target = np.where(valid[...,None,None], target, normalized)
            transform = inv @ matrix_root(target + floor)
            resid = np.einsum("bsrti,brtij->bsrtj", centered, transform, optimize=True)
        else:
            multiplier = np.sqrt((1-alpha)+alpha*ratio)
            resid = centered*multiplier[:,None,...,None]
        proposals[label] = mean + resid
    return proposals, ratio
