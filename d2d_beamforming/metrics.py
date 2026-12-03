"""Physical WSR for joint complex beams at fixed power."""
import numpy as np

from .simulation import TX_POWER


def mean_wsr_by_map(route_means):
    """Average already time-averaged (map, route) scores with equal map weights."""
    by_map = {}
    for (map_id, _route), value in route_means.items():
        if not np.isfinite(value):
            raise ValueError("Non-finite route WSR")
        by_map.setdefault(map_id, []).append(value)
    if not by_map:
        raise ValueError("Cannot score an empty panel")
    return float(np.mean([np.mean(values) for values in by_map.values()]))


def score_physical(channel, beam, weights, noise_w):
    """Score physical H[time,Rx,Tx,port] and W[time,Tx,port] in complex128."""
    if (channel.shape != (len(beam), 8, 8, 4) or beam.shape[1:] != (8, 4)
            or not np.iscomplexobj(beam) or not np.iscomplexobj(channel)):
        raise ValueError("Invalid CSI or complex physical beam shape")
    weights = np.asarray(weights)
    if (weights.shape not in ((8,), (1, 8), (len(beam), 8)) or not np.isrealobj(weights)
            or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("Expected finite nonnegative receiver weights in raw receiver order")
    noise_w = np.asarray(noise_w)
    if noise_w.shape == (len(beam),):
        noise_w = noise_w[:, None]
    if (noise_w.shape not in ((), (1,), (len(beam), 1)) or not np.isrealobj(noise_w)
            or not np.isfinite(noise_w).all() or np.any(noise_w <= 0)):
        raise ValueError("Expected positive receiver noise in watts, scalar or per frame")
    power = (np.abs(beam.astype(np.complex128)) ** 2).sum(-1)
    np.testing.assert_allclose(power, TX_POWER, rtol=3e-5, atol=1e-10)
    received = np.abs(np.einsum("frtp,ftp->frt", channel.astype(np.complex128), beam.astype(np.complex128))) ** 2
    ids = np.arange(8)
    signal = received[:, ids, ids].copy()
    received[:, ids, ids] = 0
    rates = np.log2(1 + signal / (noise_w + received.sum(-1)))
    if not np.isfinite(rates).all():
        raise FloatingPointError("Non-finite rate from physical CSI or beams")
    return rates, (rates * weights).sum(-1), power
