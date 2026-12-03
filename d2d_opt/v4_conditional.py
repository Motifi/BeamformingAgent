"""Learn conditional complex leakage errors near a causal beam, in noise-normalized CSI units."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from d2d_beamforming.simulation import ROOT, file_digest
from d2d_history.baseline import save_npz, write_json

V3 = ROOT/"results/optimization-v3"
OUT = ROOT/"results/optimization-v4/conditional"
EPS = 1e-12
CROSS = ~np.eye(8, dtype=bool)
BINS = (.008, .04, .16)


def phase(z):
    return np.divide(z, abs(z), out=np.ones_like(z), where=abs(z)>EPS)


def align_last(x, point):
    return x*phase((x.conj()*point[:, None]).sum(-1))[..., None]


def clip_complex(z, limit):
    return z*np.minimum(1., limit/np.maximum(abs(z), EPS))


def condition(history, point, reference):
    """Input history [B,24,8,8,4], point [B,8,8,4], unit reference per link [B,8,8,4].

    All rows can have an arbitrary common phase. The canonical complex prediction
    error rotates with the observed projected velocity, preserving arbitrary beam phase.
    """
    x = align_last(history, point)
    z = (x*reference[:, None]).sum(-1)
    z0 = (point*reference).sum(-1)
    d1 = z[:, -1]-z[:, -2]
    d2 = z[:, -1]-2*z[:, -2]+z[:, -3]
    last = z[:, -1]
    norm = np.linalg.norm(point, axis=-1).clip(1e-9)
    variation = np.sqrt(np.mean(abs(np.diff(z[:, -8:], n=2, axis=1))**2, axis=1))
    scale = np.maximum.reduce([variation, .001*norm, np.full_like(norm, .002)])
    direction = phase(np.where(abs(d1)>1e-6*norm, d1, np.where(abs(last)>EPS, last, z0)))
    unit = scale*direction
    depth = abs(z0)/norm
    d6 = (last-z[:, -7])/6.
    # These extrapolation errors are available before transmission for the fixed anchor.
    projected = [last-z0, last+d1-z0, last+d1+d2-z0, last+d6-z0,
                 d2, d1-d6, z[:, -2]-2*z[:, -3]+z[:, -4], z[:, -4]-z[:, -7]]
    basis = np.stack([clip_complex(a/unit, 8.) for a in projected], axis=-1)
    ratio = lambda y: np.log10(np.maximum(y, 1e-6))
    descriptor = np.stack([ratio(depth), np.log1p(norm)/3., ratio(scale/norm), ratio(abs(d1)/norm),
                           np.arcsinh((z0/unit).real)/3., np.arcsinh((z0/unit).imag)/3.,
                           np.arcsinh(basis[..., 1].real), np.arcsinh(basis[..., 1].imag),
                           np.arcsinh(basis[..., 4].real), np.arcsinh(basis[..., 4].imag)], axis=-1)
    return basis, descriptor, np.searchsorted(BINS, depth), unit, z0, depth


def fit_group(basis, target, group):
    coef = []
    for bucket in range(len(BINS)+1):
        mask = group == bucket
        a = basis[mask]
        y = target[mask]
        weight = 1/np.maximum(1, abs(y))
        gram = a.conj().T@(weight[:, None]*a)
        rhs = a.conj().T@(weight*y)
        reg = .04*np.trace(gram).real/len(gram)+1.
        coef.append(np.linalg.solve(gram+reg*np.eye(len(gram)), rhs))
    return np.stack(coef)


def make_training():
    t = perf_counter()
    source = V3/"propagator/train.npz"
    beam = V3/"beam"
    with np.load(source) as train:
        ids, center, truth = (train[k] for k in ("ids","center","truth"))
    all_ids = np.load(beam/"joint40/seed-0/train/ids.npy")
    with np.load(beam/"source-history/seed-0/system.npz") as systems:
        np.testing.assert_array_equal(systems["ids"], all_ids)
    mapping = {tuple(key): i for i,key in enumerate(all_ids)}
    ix = np.array([mapping[tuple(key)] for key in ids])
    assert np.load(beam/"joint40/seed-0/train/valid.npy")[ix].all()
    history = np.load(beam/"source-history/seed-0/history.npy", mmap_mode="r")
    anchors = np.load(beam/"joint40/seed-0/train/anchor.npy", mmap_mode="r")
    assert len(ids)==960 and len(np.unique(ids[:, 0]))==160
    records = []
    for begin in range(0, len(ids), 16):
        rows = np.arange(begin, min(begin+16, len(ids)))
        p = center[rows]
        ref = np.broadcast_to(anchors[ix[rows], None], p.shape)
        true = truth[rows]*phase((truth[rows].conj()*p).sum(-1))[..., None]
        # Augment each strong reference with nearby partially and exactly nulled directions.
        correction = p.conj()*((p*ref).sum(-1)/np.maximum((abs(p)**2).sum(-1), EPS))[..., None]
        for amount in (0., .75, 1.):
            w = ref-amount*correction
            w = w/np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), EPS)
            basis, desc, g, unit, z0, depth = condition(history[ix[rows]], p, w)
            target = ((true*w).sum(-1)-z0)/unit
            valid = CROSS[None] & (np.linalg.norm(p, axis=-1)>.02)
            groupmap = np.broadcast_to(ids[rows,0,None,None], valid.shape)
            records.append(tuple(a[valid] for a in (basis,desc,g,target,groupmap,depth)))
    basis, desc, group, y, map_id, depth = (np.concatenate(arr) for arr in zip(*records, strict=True))
    distinct = np.unique(map_id)
    assert len(distinct)==160
    oof = np.empty_like(y)
    for fold in range(4):
        verify = np.isin(map_id, distinct[fold::4])
        coef = fit_group(basis[~verify], y[~verify], group[~verify])
        oof[verify]=(basis[verify]*coef[group[verify]]).sum(-1)
    coef = fit_group(basis, y, group)
    error = clip_complex(y-oof, 12.)
    select = depth<.05
    metrics = dict(train_normalized_error=float(abs(y).mean()), oof_ridge_error=float(abs(y-oof).mean()),
                   near_null_train_error=float(abs(y[select]).mean()), near_null_oof_error=float(abs(y[select]-oof[select]).mean()))
    OUT.mkdir(parents=True, exist_ok=True)
    save_npz(OUT/"fit.npz", coef=coef, descriptor=desc.astype(np.float32), error=error.astype(np.complex64),
             map_id=map_id, depth=depth.astype(np.float32))
    write_json(OUT/"fit.json", dict(training_frames=len(ids), training_maps=160, link_samples=len(y),
               near_null_link_samples=int(select.sum()), seed=0, seconds=perf_counter()-t, metrics=metrics,
               scale="Noise normalized H*sqrt(0.0001/noise_W), unit-norm beam.",
               training_setup="3 frames per route, 320 training routes. Full-map 4-fold ridge residuals for conditional empirical CDF.",
               source_sha256=file_digest(Path(__file__)), fitted_sha256=file_digest(OUT/"fit.npz"),
               train_centers_sha256=file_digest(source)))
    print("fit",len(y),metrics,flush=True)


class ConditionalNull:
    """Apply train-only conditionals around one physical full-power W to complete joint worlds."""
    def __init__(self):
        with np.load(OUT/"fit.npz") as z:
            self.coef = z["coef"]
            self.error = z["error"]
            d = z["descriptor"]
        self.location = np.median(d, axis=0)
        self.spread = (np.quantile(d, .75, axis=0)-np.quantile(d, .25, axis=0)).clip(.2)
        self.tree = cKDTree(((d-self.location)/self.spread).clip(-8,8))

    def adapt(self, history, worlds, beam):
        point = worlds.mean(1)
        b = beam/np.maximum(np.linalg.norm(beam,axis=-1,keepdims=True), EPS)
        b = np.broadcast_to(b[:, None], point.shape)
        basis,d,group,unit,z0,depth = condition(history, point, b)
        qerr = ((worlds-point[:, None])*b[:, None]).sum(-1)/unit[:, None]
        n = len(history)
        query = ((d-self.location)/self.spread).clip(-8,8).reshape(-1,d.shape[-1])
        indices = self.tree.query(query, k=128, workers=1)[1]
        residual = self.error[indices].reshape(n, 8, 8, 128)
        pred = clip_complex((basis*self.coef[group]).sum(-1)+
                            np.median(residual.real,-1)+1j*np.median(residual.imag,-1), 8.)
        # Marginal quantile transport leaves the complete original joint-world order
        # and its cross-link empirical copula intact in canonical complex coordinates.
        def transport(x, donors):
            edges = np.sort(donors, axis=-1)
            quantiles = .5*(edges[..., ::2]+edges[..., 1::2])
            order = np.argsort(np.argsort(x.transpose(0,2,3,1), axis=-1, kind="stable"), axis=-1)
            return np.take_along_axis(quantiles, order, axis=-1).transpose(0,3,1,2)
        shaped = transport(qerr.real,residual.real)+1j*transport(qerr.imag,residual.imag)
        shaped -= shaped.mean(1,keepdims=True)
        gate = (CROSS[None] & (np.linalg.norm(point,axis=-1)>.02))/(1.+(depth/.12)**2)
        displacement = (gate*unit)[...,None]*b.conj()
        mean_update = displacement*pred[...,None]
        shape_update = (shaped-qerr)[...,None]*displacement[:,None]
        return mean_update, shape_update, dict(pred=pred,unit=unit,depth=depth,z0=z0)


if __name__ == "__main__":
    make_training()
