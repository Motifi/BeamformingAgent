"""Fixed-power, multiple-start, sample-average WMMSE in complex128 on CPU."""
import math
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from d2d_beamforming.metrics import TX_POWER


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    fallback = np.zeros_like(x)
    fallback[..., 0] = 1
    return np.where(norm > 0, x / np.maximum(norm, 1e-100), fallback)


def draws(mean, covariance, count):
    if count == 1:
        if np.any(covariance):
            raise ValueError("Nonzero posterior needs multiple draws")
        return mean[:, None]
    if count < 2 or (count & (count - 1)):
        raise ValueError("Use a power of two for scrambled Sobol draws")
    # Common random numbers across frames/configurations. Draws do not encode
    # the map, route or send-frame identity. Prefixes are nested at larger N.
    points = qmc.Sobol(d=512, scramble=True, seed=48217).random_base2(int(math.log2(count)) - 1)
    z = ndtri(np.clip(points, 1e-12, 1 - 1e-12)).reshape(-1, 8, 8, 4, 2)
    z = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.)
    z = np.stack((z, -z), axis=1).reshape(count, 8, 8, 4)
    eig, vectors = np.linalg.eigh(covariance)
    root = (vectors * np.sqrt(np.maximum(eig, 0.))[..., None, :]) @ vectors.conj().swapaxes(-1, -2)
    perturb = np.einsum("brtij,srtj->bsrti", root, z).conj()
    return mean[:, None] + perturb


def sphere(matrix, rhs):
    """Exact fixed-norm quadratic update including an orthogonal hard case."""
    vals, vec = np.linalg.eigh(matrix)
    off = vals - vals[..., :1]
    b = (vec.conj().swapaxes(-1,-2) @ rhs[..., None])[..., 0]
    power = abs(b)**2
    hi = np.linalg.norm(b, axis=-1, keepdims=True)
    lo = np.zeros_like(hi)
    # Bisection for a secular equation. Each entry is a 4-port subproblem.
    for _ in range(32):
        mid = (lo + hi) * .5
        large = (power / np.maximum((off + mid)**2, 1e-280)).sum(-1, keepdims=True) > 1
        lo = np.where(large, mid, lo)
        hi = np.where(large, hi, mid)
    lowest = off <= 1e-12 * np.maximum(1., abs(vals).max(-1, keepdims=True))
    bndry = np.where(lowest, 0., b / np.where(lowest, 1., off))
    rest = 1. - (abs(bndry)**2).sum(-1, keepdims=True)
    hard = (rest >= 0.) & (abs(np.where(lowest, b, 0.)).max(-1, keepdims=True)
                           <= 1e-14 * np.sqrt(power.sum(-1, keepdims=True)))
    bndry[..., :1] = np.sqrt(np.maximum(rest, 0.))
    coords = np.where(hard, bndry, b / np.maximum(off + hi, 1e-140))
    return unit((vec @ coords[..., None])[..., 0])


def solve(mean, covariance, weights, *, count, steps, random_starts, tolerance=1e-5,
          extra_start=None, fixed_steps=False):
    """Posterior inputs normalized by sqrt(P/noise); output W in sqrt(watt)."""
    h = draws(mean, covariance, count)
    n = len(h)
    idx = np.arange(8)
    upper, col = np.triu_indices(4)
    pairs = h[..., upper].conj() * h[..., col]
    outer = np.ascontiguousarray(pairs).view(np.float64).reshape(n, count*8, -1)
    h_by_tx = h.transpose(0,3,1,2,4).reshape(n,8,count*8,4)
    matched = h[:,:,idx,idx].conj().transpose(0,2,1,3)
    direct = mean[:, idx, idx].conj()
    exclude = mean.copy()
    exclude[:,idx,idx] = 0.
    outgoing = exclude.transpose(0,2,1,3)
    leakage = outgoing.conj().swapaxes(-1,-2) @ outgoing
    reg = np.linalg.solve(leakage + np.eye(4), direct[..., None])[...,0]
    candidates = [unit(direct), unit(reg)]
    rng = np.random.default_rng(1719)
    for _ in range(random_starts):
        fixed = unit(rng.normal(size=(8,4)) + 1j * rng.normal(size=(8,4)))
        candidates.append(np.broadcast_to(fixed, direct.shape))
    if extra_start is not None:
        candidates.append(unit(extra_start))
    w = np.stack(candidates, axis=1)

    def objective(beam):
        d = beam.shape[1]
        rx = (h_by_tx @ beam.transpose(0,2,3,1)).reshape(n,8,count,8,d).transpose(0,4,2,3,1)
        powers = abs(rx)**2
        signal = powers.diagonal(axis1=-2,axis2=-1).copy()
        powers[...,idx,idx] = 0.
        interf = 1. + powers.sum(-1)
        weight = weights[:,None,None,:]
        value = (np.log1p(signal / interf) * weight).sum(-1).mean(-1) / np.log(2.)
        price = weight * signal / (interf * (interf + signal))
        drive = weight * rx.diagonal(axis1=-2,axis2=-1) / interf
        return value, price, drive

    value, price, drive = objective(w)
    stable = np.zeros((n,), dtype=int)
    counts = np.zeros_like(stable)
    last_gain = np.zeros_like(stable, dtype=float)
    for step in range(1, steps+1):
        packed = (price.reshape(n,w.shape[1],-1) @ outer / count)
        packed = packed.reshape(n,w.shape[1],8,len(upper),2)
        tri = np.ascontiguousarray(packed).view(np.complex128)[...,0]
        matrix = np.empty((n,w.shape[1],8,4,4), dtype=np.complex128)
        matrix[...,upper,col] = tri
        matrix[...,col,upper] = tri.conj()
        rhs = (drive.transpose(0,3,1,2) @ matched).transpose(0,2,1,3) / count
        base = sphere(matrix, rhs)
        base_value, base_price, base_drive = objective(base)
        # Select a monotone overrelaxed step independently per start. This
        # accelerates the same WMMSE fixed-point updates at high SNR.
        trial = unit(base + 2. * (base - w))
        trial_value, trial_price, trial_drive = objective(trial)
        pick_trial = (trial_value > base_value)[...,None,None]
        new_w = np.where(pick_trial, trial, base)
        accepted = np.maximum(base_value, trial_value) >= value
        w = np.where(accepted[...,None,None], new_w, w)
        new_value = np.maximum(value, np.maximum(base_value, trial_value))
        price = np.where(accepted[...,None,None], np.where(pick_trial,trial_price,base_price), price)
        drive = np.where(accepted[...,None,None], np.where(pick_trial,trial_drive,base_drive), drive)
        gain = new_value - value
        if np.min(gain) < -1e-8:
            raise ArithmeticError("Conditional objective decreased")
        last_gain = gain.max(1)
        stable = np.where(last_gain < tolerance, stable+1, 0)
        counts = np.where((counts == 0) & (stable >= 3), step, counts)
        value = new_value
        if not fixed_steps and np.all(stable >= 3):
            break
    best = value.argmax(axis=1)
    return (w[np.arange(n), best] * np.sqrt(TX_POWER), value[np.arange(n), best],
            np.where(counts > 0, counts, step), last_gain)
