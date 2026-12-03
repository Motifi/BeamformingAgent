"""Forecast temporal dynamics separately along the four observed spatial eigenvectors."""
import numpy as np


def _forecast_modes(series, order):
    """One FB autoregression for each complex scalar series, with a relative ridge."""
    windows = np.lib.stride_tricks.sliding_window_view(series, order + 1, axis=-1)
    design = np.concatenate((windows, windows[..., ::-1].conj()), axis=-2)
    past = design[..., :-1]
    target = design[..., -1:]
    transpose = past.conj().swapaxes(-1, -2)
    normal = transpose @ past
    energy = normal.diagonal(axis1=-2, axis2=-1).real.mean(-1)
    ridge = np.maximum(energy * 3e-5, 1e-32)
    coefficients = np.linalg.solve(normal + ridge[..., None, None] * np.eye(order), transpose @ target)
    estimate = (series[..., None, -order:] @ coefficients)[..., 0, 0]
    peak = np.max(np.abs(series), axis=-1)
    return estimate * np.minimum(1., 2. * peak / np.maximum(np.abs(estimate), 1e-30))


def predict_modes(history):
    """Return a causal complex row prediction. Input axes are batch, time, Rx, Tx, port."""
    if history.shape[1:] != (24, 8, 8, 4) or not np.iscomplexobj(history):
        raise ValueError('Expected 24 full complex snapshots in chronological order')
    rows = history.astype(np.complex128).transpose(0, 2, 3, 1, 4)
    cov = rows.conj().swapaxes(-1, -2) @ rows
    _, basis = np.linalg.eigh(cov)
    modes = (rows @ basis).swapaxes(-1, -2)
    estimates, errors = [], []
    power = np.maximum((abs(modes) ** 2).mean(axis=-1), 1e-30)
    for width, order in ((6, 2), (10, 3), (16, 5), (22, 7)):
        estimates.append(_forecast_modes(modes[..., -width:], order))
        previous = _forecast_modes(modes[..., -width-1:-1], order)
        earlier = _forecast_modes(modes[..., -width-2:-2], order)
        errors.append((2 * abs(modes[..., -1] - previous) ** 2
                       + abs(modes[..., -2] - earlier) ** 2) / (3 * power))
    weights = 1 / (1e-4 + np.stack(errors))
    forecast = np.sum(np.stack(estimates) * weights, axis=0) / weights.sum(axis=0)
    return (forecast[..., None, :] @ basis.conj().swapaxes(-1, -2))[..., 0, :]


def phase_align(estimate, reference):
    phase = np.angle((estimate.conj() * reference).sum(axis=-1))
    return estimate * np.exp(1j * phase)[..., None]
