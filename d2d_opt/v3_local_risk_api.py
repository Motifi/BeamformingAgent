"""Apply within-history local-risk calibration to physical or noise-normalized CSI."""
import numpy as np

from d2d_beamforming.metrics import TX_POWER
from .v3_local_risk import METHODS, calibrated, historical_errors


def recolor_innovations(history, point, innovations, *, noise_w=None, history_normalized=False,
                        posterior_normalized=False, method="shape50"):
    """Return innovations in the same units, scenario order and shape as the input innovations.

    history[B,24,Rx,Tx,4] is chronological CSI through f-1. point[B,Rx,Tx,4] and
    innovations[B,64,Rx,Tx,4] are the current, causal center and 64 additive joint
    error draws. Point and innovations share units. A normalized tensor equals
    physical CSI times sqrt(0.0001 W / receiver noise W). Flags specify units for
    history and posterior separately. Supply scalar or per-frame receiver noise
    when either input is physical. With both flags true, the scale is already applied.

    JointDirections.posterior always returns physical point and innovations, even
    with normalized=True for a final LFM hidden-state readout. In that case use
    history_normalized=True, posterior_normalized=False, and supply noise_w.
    """
    if not all(np.iscomplexobj(v) for v in (history,point,innovations)):
        raise ValueError("Each history, point and innovation tensor must be complex")
    h = np.asarray(history, dtype=np.complex128)
    p = np.asarray(point, dtype=np.complex128)
    e = np.asarray(innovations, dtype=np.complex128)
    b = len(h)
    if not b or h.shape != (b,24,8,8,4) or p.shape != (b,8,8,4) or e.shape != (b,64,8,8,4):
        raise ValueError("Expected complete K24 complex CSI, a four-port point, and 64 joint innovations")
    if method not in METHODS:
        raise ValueError(f"Unknown local risk calibration: {method}")
    if not all(np.isfinite(v).all() for v in (h,p,e)):
        raise ValueError("CSI, point and innovations must be finite")
    if not (history_normalized and posterior_normalized):
        if noise_w is None:
            raise ValueError("Supply receiver noise in watts to convert physical CSI")
        n = np.broadcast_to(np.asarray(noise_w, dtype=float), (b,))
        if not np.isfinite(n).all() or (n <= 0).any():
            raise ValueError("Receiver noise in watts must be positive and finite")
        gain = np.sqrt(TX_POWER / n)
        if not history_normalized:
            h = h * gain[:,None,None,None,None]
        if not posterior_normalized:
            p = p * gain[:,None,None,None]
            e = e * gain[:,None,None,None,None]
    local = historical_errors(h,p)
    result = calibrated(e,local)[0][method]
    if not posterior_normalized:
        result = result / gain[:,None,None,None,None]
    return result
