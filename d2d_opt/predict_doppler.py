"""One-step synchronous four-port forecasts using local temporal and spatial structure."""
import numpy as np

from d2d_history.baseline_predictor import forecasts


def bounded(row, history):
    peak = np.linalg.norm(history, axis=-1).max(axis=-1)
    norm = np.linalg.norm(row, axis=-1)
    return row * np.minimum(1., 2 * peak / np.maximum(norm, 1e-35))[..., None]


def fb_ar(history, order, ridge, half_life=None):
    """A shared autoregression on forward and conjugate time-reversed CSI."""
    h = np.asarray(history, np.complex128).transpose(0, 2, 3, 1, 4)
    k = h.shape[-2]
    if not 1 <= order < k or ridge <= 0 or (half_life is not None and half_life <= 0):
        raise ValueError('Expected a positive penalty and a recurrence shorter than the history')
    forward = np.lib.stride_tricks.sliding_window_view(h,order+1,axis=-2)
    if half_life is not None:
        # Weighted least squares on windows ending closer to decision time.
        age = np.arange(k-order-1, -1, -1)
        forward = forward * (2.**(-.5 * age / half_life))[:,None,None]
    backward = forward[...,::-1].conj()
    augmented = np.concatenate([forward,backward],axis=-2)
    matrix = augmented.reshape(*h.shape[:3],-1,order+1)
    x,y = matrix[...,:-1],matrix[...,-1:]
    normal = x.conj().swapaxes(-1,-2) @ x
    scale = normal.diagonal(axis1=-2,axis2=-1).real.mean(-1)
    c = np.linalg.solve(normal + np.maximum(scale*ridge,1e-40)[...,None,None]*np.eye(order),
                        x.conj().swapaxes(-1,-2) @ y)
    return bounded((h[...,k-order:,:].swapaxes(-1,-2) @ c)[...,0],h)


def esprit(history, depth, aperture, threshold, max_rank):
    """2D subarray smoothing followed by temporal ESPRIT and four-port amplitudes."""
    shape = history.shape
    k = shape[1]
    h = np.asarray(history, np.complex128).transpose(0,2,3,1,4).reshape(-1,k,4)
    tiles = np.lib.stride_tricks.sliding_window_view(h,(depth,aperture),axis=(-2,-1))
    y = tiles.reshape(len(h),-1,depth*aperture)
    cov = y.swapaxes(-1,-2) @ y.conj()
    cov = cov + cov[:,::-1,::-1].conj()
    vals,u = np.linalg.eigh(cov)
    rank = ((vals > np.maximum(vals[:,-1:]*threshold**2,1e-45)).sum(-1)
            .clip(min=1,max=min(max_rank,(depth-1)*aperture,k-1)))
    pred = np.zeros((len(h),4),complex)
    for p in np.unique(rank):
        active = rank==p
        basis = u[active,:,-p:]
        earlier,later = basis[:,:-aperture],basis[:,aperture:]
        shift = np.linalg.pinv(earlier,rcond=1e-6) @ later
        modes = np.linalg.eigvals(shift)
        modes /= np.maximum(abs(modes),1e-14)
        v = modes[:,None,:]**np.arange(k)[None,:,None]
        inv = v.conj().swapaxes(-1,-2)
        amps = np.linalg.solve(inv@v + np.eye(p)*1e-5,inv@h[active])
        pred[active] = ((modes**k)[:,None,:]@amps)[:,0]
    return bounded(pred,h).reshape(shape[0],8,8,4)


def multiscale(history, exponent, floor):
    """Combine four-port forecasts on causal local horizons using in-window error."""
    candidates = [(4, 3, 1e-6), (6, 3, 1e-5), (8, 4, 1e-5), (12, 6, 3e-5),
                  (16, 8, 1e-4), (24, 12, 1e-4)]
    k = history.shape[1]
    if k < 4:
        if k == 1:
            return history[:, -1].astype(np.complex128)
        return fb_ar(history, min(2,k-1), 1e-5)
    forecasts, risks = [], []
    for window, order, ridge in candidates:
        if window > k:
            continue
        forecasts.append(fb_ar(history[:, -window:], order, ridge))
        # Score each candidate using the two most recent known outcomes. Only
        # the longest candidates have shorter windows during this backtest.
        errors = []
        for age in (1, 2):
            end = k - age
            x = history[:, max(0, end-window):end]
            estimate = fb_ar(x, min(order, x.shape[1]-1), ridge)
            truth = history[:, end]
            overlap = (truth.conj() * estimate).sum(-1)
            err = truth * np.exp(1j * np.angle(overlap))[...,None] - estimate
            scale = np.maximum((abs(x)**2).sum(-1).max(1), 1e-35)
            errors.append((abs(err)**2).sum(-1) / scale)
        risks.append((2 * errors[0] + errors[1]) / 3)
    preds = np.stack(forecasts)
    risk = np.stack(risks)
    weights = (risk + floor)**(-exponent)
    weights /= weights.sum(axis=0)
    reference = np.take_along_axis(preds, weights.argmax(axis=0)[None,...,None], axis=0)[0]
    rotation = np.exp(1j * np.angle((preds.conj() * reference).sum(-1)))
    return (preds * (rotation * weights)[...,None]).sum(axis=0)


def predict(history, params):
    method, *kwargs = params
    if method == 'fb':
        return fb_ar(history,*kwargs)
    if method == 'ar':
        return forecasts(history,*kwargs)
    if method == 'esprit':
        return esprit(history,*kwargs)
    if method == 'multiscale':
        return multiscale(history,*kwargs)
    raise ValueError(params)
