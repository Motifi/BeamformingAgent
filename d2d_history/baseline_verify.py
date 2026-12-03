"""Numerical checks of the causal forecast, row posterior and WMMSE updates."""
import json

from .baseline import TX_POWER
from .baseline_predictor import forecasts
from .baseline_solver import draws, solve
import numpy as np


def verify():
    rng = np.random.default_rng(489)
    poles = np.exp(1j*np.array([.38,-.77]))
    amplitudes = rng.standard_normal((2,8,8,4)) + 1j*rng.standard_normal((2,8,8,4))
    h = np.einsum("lt,lrjp->trjp",poles[:,None]**np.arange(9),amplitudes)
    pred = forecasts(h[None,:8],2,1e-12)
    np.testing.assert_allclose(pred[0],h[8],rtol=1e-8,atol=1e-8)
    one = forecasts(h[None,7:8],0,0.)[0]
    np.testing.assert_array_equal(one,h[7])
    # A complex off-diagonal is necessary to catch an unintended transpose
    # or conjugation in E[conj(e_i)e_j].
    vector = np.array([1.,-.3+1j,.2-.6j,-.8j])
    covariance = np.outer(vector.conj(),vector)
    population = np.broadcast_to(covariance,(1,8,8,4,4))
    sampling = draws(np.zeros_like(pred),population,1024)[0,:,1,2]
    estimate = sampling.conj().T @ sampling / len(sampling)
    np.testing.assert_allclose(estimate,covariance,rtol=.03,atol=1e-4)
    deterministic = np.zeros_like(population)
    args = dict(count=1,random_starts=2)
    weights = np.ones((1,8))
    small = solve(pred,deterministic,weights,steps=8,**args)
    larger = solve(pred,deterministic,weights,steps=16,**args)
    if min(larger[1]-small[1]) < -1e-8:
        raise ValueError("Extending identical conditional WMMSE iterations lowered the objective")
    w = larger[0]/np.sqrt(TX_POWER)
    np.testing.assert_allclose((abs(w)**2).sum(-1),1.,atol=1e-12)
    p = abs(np.einsum("brtp,btp->brt",pred,w))**2
    idx = np.arange(8)
    signal = p[:,idx,idx].copy()
    p[:,idx,idx] = 0.
    score = np.log2(1+signal/(1+p.sum(-1))).sum(-1)
    np.testing.assert_allclose(score,larger[1],rtol=1e-12)
    return dict(AR2_max_error=float(abs(pred[0]-h[8]).max()),
                covariance_max_error=float(abs(estimate-covariance).max()),
                objective_score_abs_error=float(abs(larger[1]-score).max()),
                objective_after_8=float(small[1][0]),objective_after_16=float(larger[1][0]))


if __name__ == "__main__":
    print(json.dumps(verify(),indent=2))
