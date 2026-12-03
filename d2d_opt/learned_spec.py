"""Predeclared history-dependent causal forecast dictionaries and train residual tables."""
from d2d_beamforming.simulation import ROOT


K8 = ((4,1e-5,True),(6,.001,False),(4,.001,False),(5,.0001,True),(6,.00002,True),(3,.0001,True))


def dictionary(k):
    if k == 1:
        return ((0,0.,False),)*6
    if k == 8:
        return K8
    base = {4:(3,1e-7),16:(8,.0001),24:(12,.0001)}[k]
    order,ridge = base
    return ((*base,True),(min(k-1,order+2),.001,False),(order,.001,False),
            (min(k-1,order+1),.0001,True),(min(k-1,order+2),.00002,True),(max(1,order-1),.0001,True))


def calibration_path(k,risk):
    if k == 1:
        return ROOT/"results/history-v1/baseline/k1/calibration.npz"
    order,ridge,_ = dictionary(k)[0]
    suffix = "-backtest-risk" if risk else ""
    return ROOT/f"results/optimization-v2/prediction/k{k}-fb-{order}-{ridge}{suffix}/calibration.npz"


def feature_count(k):
    return (k+len(dictionary(k)))*8+4
