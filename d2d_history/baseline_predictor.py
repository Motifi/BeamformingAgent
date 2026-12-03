"""One-step complex AR and train-calibrated spatial uncertainty per D2D link.

Input windows have axes [batch,time,Rx,Tx,port], oldest first. All posterior
arrays here use physical row channels; no frame identity is a predictor input.
"""
import numpy as np


def forecasts(history, order, ridge):
    """Fit a complex scalar recurrence shared by all four ports of one link."""
    x = np.asarray(history, dtype=np.complex128)
    n, k, rx, tx, ports = x.shape
    newest = x[:, -1]
    if order == 0:
        return newest.copy()
    if not 1 <= order < k:
        raise ValueError("AR order must be smaller than the history length")
    # At each past response time, the rows of X are the preceding port vectors.
    # Fit X c = y; the t=f response is never included in the design.
    taps = [x[:, order - j - 1:k - j - 1] for j in range(order)]
    design = np.stack(taps, axis=-1).transpose(0, 2, 3, 1, 4, 5)
    design = design.reshape(n, rx, tx, (k - order) * ports, order)
    response = x[:, order:].transpose(0, 2, 3, 1, 4).reshape(n, rx, tx, -1, 1)
    adjoint = design.swapaxes(-1, -2).conj()
    gram = adjoint @ design
    power = gram.diagonal(axis1=-2, axis2=-1).real.mean(-1)
    reg = np.maximum(power * ridge, 1e-40)
    coeff = np.linalg.solve(gram + reg[..., None, None] * np.eye(order), adjoint @ response)
    last = x[:, -order:][:, ::-1].transpose(0, 2, 3, 4, 1)
    pred = (last @ coeff)[..., 0]
    # Reject unbounded extrapolation at a newly entered/exited path.
    peak = np.sqrt(np.max(np.sum(abs(x) ** 2, axis=-1), axis=1))
    norm = np.linalg.norm(pred, axis=-1)
    return pred * np.minimum(1., 2. * peak / np.maximum(norm, 1e-35))[..., None]


def link_features(history):
    """Group LOS-like and rich-scattering rows and remove their port phase ramp."""
    h = history[:, -1].astype(np.complex128)
    left, right = h[..., :-1], h[..., 1:]
    inner = (left.conj() * right).sum(-1)
    coherence = abs(inner) ** 2 / np.maximum(
        (abs(left)**2).sum(-1) * (abs(right)**2).sum(-1), 1e-75)
    richness = np.maximum(0., 1. - coherence)
    scale = np.max((abs(history.astype(np.complex128))**2).sum(-1), axis=1)
    # The direct and cross populations have different mobility and gain ranges.
    group = np.searchsorted([1e-4, .01, .10, .45], richness)
    group = group + 5 * np.eye(8, dtype=int)[None]
    ramp = np.exp(1j * np.angle(inner)[..., None] * np.arange(4))
    return group, ramp, scale


def update_covariance(stats, history, pred, truth):
    """Accumulate equal-link, normalized residual Grams on training data."""
    group, ramp, scale = link_features(history)
    # Rates are invariant to each row's common phase. Fix it to the predicted
    # row before estimating the errors relevant to beam powers.
    overlap = (truth.conj() * pred).sum(-1)
    truth_aligned = truth * np.exp(1j * np.angle(overlap))[..., None]
    error = (truth_aligned - pred) * ramp.conj()
    nonzero = scale > 1e-35
    for i in range(10):
        take = (group == i) & nonzero
        residual = error[take] / np.sqrt(scale[take])[:, None]
        # Sudden births with near-zero past energy can otherwise dominate an
        # entire group's covariances. The ratio clip bounds one row's leverage.
        norm = np.linalg.norm(residual, axis=-1)
        residual *= np.minimum(1., 2. / np.maximum(norm, 1e-30))[:, None]
        stats["counts"][i] += len(residual)
        stats["sums"][i] += residual.conj().T @ residual


def conditional_covariance(history, cov_by_group):
    group, ramp, scale = link_features(history)
    return cov_by_group[group] * ramp[..., :, None].conj() * ramp[..., None, :] * scale[..., None, None]


def predictor_error(pred, truth):
    """Return per-frame complex and Gram-scale errors, normalized by truth."""
    p = (abs(pred)**2).sum(-1)
    t = (abs(truth)**2).sum(-1)
    product = abs((pred.conj() * truth).sum(-1))**2
    gram_error = np.maximum(0., t**2 + p**2 - 2 * product)
    both = (p * t > 1e-70) & (~np.eye(8, dtype=bool))
    chord = np.where(both, 1 - np.minimum(1., product / np.maximum(p*t, 1e-75)), 0.)
    return np.stack([
        (abs(pred - truth)**2).sum(axis=(1,2,3)) / np.maximum(t.sum(axis=(1,2)), 1e-40),
        gram_error.sum(axis=(1,2)) / np.maximum((t*t).sum(axis=(1,2)), 1e-60),
        chord.sum(axis=(1,2)) / np.maximum(both.sum(axis=(1,2)), 1),
    ], axis=-1)
